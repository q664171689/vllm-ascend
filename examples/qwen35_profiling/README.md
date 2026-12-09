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
