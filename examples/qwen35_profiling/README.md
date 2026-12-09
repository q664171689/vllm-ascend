# Qwen3.5 MoE profiling on Ascend

The NPU worker changes in this branch pair with the [vLLM patch](vllm.patch). Apply it to vLLM commit `5df63a7203cdb9328d824a27b682e77c7b9928be` in the checkout used by the service. Use the Ascend plugin from this PR.

```bash
patch_file="$PWD/examples/qwen35_profiling/vllm.patch"  # run from the vllm-ascend checkout
git -C "$VLLM_SRC" apply --check "$patch_file"
git -C "$VLLM_SRC" apply "$patch_file"
```

## Service configuration

Set `VLLM_QWEN35_MAIN_LAYERS=4` before starting the server to load the first four backbone layers for profiling. The default is the full checkpoint depth. For the 60-layer checkpoint the accepted range is 1 through 60. Keep the usual MTP launch settings to use the checkpoint's MTP layer. Reduced-depth logits are suitable for execution profiling.

Add `--profiler-config '{"profiler":"torch","torch_profiler_dir":"/tmp/vllm-auto-profile"}'` to the normal serve command. Optionally set `VLLM_AUTO_PROFILE_MAX_CAPTURES=3` for a default capture budget per worker and enable cycle. Zero or an unset variable allows unlimited captures.

## Capture inference steps

```bash
curl -fsS http://127.0.0.1:8000/auto_profile \
  -H 'Content-Type: application/json' -d '{"enabled":true,"max_captures":3}'
```

`max_captures` overrides the environment default for this cycle. Each worker counts scheduled steps across prefill, decode and mixed batches. Idle steps consume no budget. New requests are classified using prompt length and computed tokens. Cached requests use the scheduler's context-phase classification. Trace names include the phase, timestamp and rank.

To capture the first pure decode step, enable this filter before sending inference requests:

```bash
curl -fsS http://127.0.0.1:8000/auto_profile \
  -H 'Content-Type: application/json' -d '{"enabled":true,"phase":"decode","max_captures":1}'
```

`phase` accepts `prefill`, `decode` or `mixed`. Omit it to capture any phase.
Only an exact match starts a profiler and consumes a capture. A batch containing both
prompt and generation tokens matches only `mixed`. If no step matches, no trace is written.
The first matching step can have any batch size or KV length.

### Match a step across two machines

On the reference machine, optionally add `"batch_size":128` to the enable request
to wait for 128 scheduled requests in the selected phase. Send the workload.
Find the worker log entry `Auto-profile matched <trace_name> replay_json=<JSON>`
for the trace/rank you want. Save the JSON after `replay_json=` as
`replay.json`. It contains the exact scheduler shape and a budget of one.

On the second machine, with a fresh enable cycle, send that JSON before
repeating the same workload:

```bash
curl -fsS http://127.0.0.1:8000/auto_profile \
  -H 'Content-Type: application/json' --data-binary @replay.json
```

For example, a shape of `[{"count":4,"q":4,"context":304,"draft":3}]`
matches four scheduled requests, each with four scheduled tokens, 304 tokens
already computed according to the scheduler, and three scheduled draft tokens.
Consecutive requests with identical dimensions form one group. Groups must
match in scheduler order; request IDs may differ. You can also send the same
explicit shape on both machines. Nonmatching steps keep the budget available.

Use the same model, parallelism, request tokens, cache policy and MTP settings.
This aligns the scheduler inputs. Actual attention lengths after speculative
correction, expert loads, graph padding and backend kernels can still differ.
Compare recorded kernel shapes and dtypes on corresponding ranks for strict
operator comparisons. If a machine never schedules the requested shape, it
produces no capture until you disable or a step matches.

After the last allowed capture, inference continues. To change the phase or rearm, disable and enable again. Repeating an enable request during the same cycle preserves the phase and remaining budget.

```bash
curl -fsS http://127.0.0.1:8000/auto_profile \
  -H 'Content-Type: application/json' -d '{"enabled":false}'
```

### Verify the attention actually executed on machines A and B

1. On A, arm a single trace with length verification. Use `prefill` in place
   of `decode` to check a prompt step.

   ```bash
   curl -fsS http://127.0.0.1:8000/auto_profile -H 'Content-Type: application/json' \
     -d '{"enabled":true,"phase":"decode","batch_size":4,"max_captures":1,"verify_attention":true}'
   ```

2. Send the workload with a unique, repeatable client `request_id` per request
   (e.g. `"request_id":"case-0001"` in a completions request). Repeat the
   same IDs and token inputs on B. Arm B first with A's logged `replay_json`,
   which carries the verification flag and scheduler shape.
3. Copy the two **matching-rank** `<trace_name>.attention.json` files from
   each server's configured profiler directory. Each file accompanies the
   trace with the same worker name. Run the comparison on either machine:

   ```bash
   python examples/qwen35_profiling/compare_attention.py A.attention.json B.attention.json --strip-vllm-suffix --all
   ```

   The pinned vLLM version can append eight random hex digits to each client
   ID. Use `--strip-vllm-suffix` for that configuration. Omit it when the
   complete IDs already match. For independently named requests, supply
   `--id-map map.json` containing a one-to-one JSON mapping from A's worker
   IDs to B's worker IDs, based on your workload. Duplicate or unmapped
   identities cannot establish a match. `--all` prints matching rows too.

Each row compares one request in one full-attention layer. `main` is the
target forward, including verification tokens. `mtp_1` is the first draft
forward and `mtp_2` onwards are subsequent draft forwards in that same
worker step. A prefill trace may include draft work when MTP executes.
Q is the number of query positions passed to FIA for that request. KV is
the key length supplied to FIA, including the current query positions for
causal self-attention. Values can include speculative verification
positions. Cache pool dimensions and trailing graph padding are excluded.

Exit status 0 (`MATCH`) requires identical Q/KV for every real request,
expected full-attention layer and round. Status 1 (`MISMATCH`) prints the
differing values. Status 2 (`INCONCLUSIVE`) explains missing evidence or
unpairable inputs. Repeat for each rank you intend to compare. Matching
lengths do not establish equal MoE routing, kernel implementation or timing.

Coverage is the Qwen Model Runner V2 TND FIA path with host length arrays in
eager dispatch or updatable ACL graph replay. Context-parallel shards,
split or unsupported attention calls, device-only lengths and incomplete
steps cannot yield a successful check. During a selected capture the
recorder snapshots small host arrays. Normalization and JSON export run
after the native profiler stops. Verification adds host work; it issues no
new NPU operations, device reads or stream synchronizations.
