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

After the last allowed capture, inference continues. To rearm, disable and enable again. Repeating an enable request during the same cycle preserves the count.

```bash
curl -fsS http://127.0.0.1:8000/auto_profile \
  -H 'Content-Type: application/json' -d '{"enabled":false}'
```
