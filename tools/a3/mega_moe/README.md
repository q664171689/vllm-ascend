# Packed W4A8 MegaMoE on A3

The opt-in kernel reads tiled INT4 weights directly into L1 and uses
contiguous L0B loads. Packing rearranges existing nibbles once before
the NZ conversion. It does not requantize the weights. The four W8A8
layers use their existing weights and integer scale representations.

## Build and enable

Source the CANN 9.3.0.P250 environment on Ascend910_9362. The build checks
the input source hashes, patches a private copy, and builds a process-local
OPP tree with the packed W4A8 binary. Choose a fresh output directory.

```bash
bash tools/a3/mega_moe/build.sh /tmp/packed-a3
export ASCEND_OPP_PATH=/tmp/packed-a3/opp
```

Set the existing CANN path in the serving process only. Run with TP2,
expert parallelism, dynamic EPLB and 16 redundant experts. Merge these
keys into the server's additional configuration.

```json
{
  "enable_fused_mc2": 0,
  "enable_packed_megamoe": true,
  "eplb_config": {"mode": "dynamic"}
}
```

Use this overlay only with the packed plugin option on every rank.
Restore the stock OPP when disabling the option. Loading conventional
NZ weights into a packed kernel or the reverse can produce incorrect
outputs. The plugin checks the kernel digest before packing the experts.
The private OPP build records the digest in `packed-megamoe-v1.sha256`.

The supported workload is Qwen3.5-397B W4A8 with 512 routed experts,
top-10 routing, hidden size 4096 and intermediate size 1024. EP16 uses
33 expert slots per rank and EP8 uses 66. The grouped receive and combine
path is specific to EP16 and 96 through 192 rows per rank. The remaining
shapes retain the regular communication schedule with packed weights.

## Validation

```bash
python3 -m pytest -q tests/ut/quantization/methods/w4a8/test_pack_mega.py \
    tests/ut/quantization/methods/w4a8/test_w4a8.py \
    tests/ut/quantization/methods/w8a8/test_w8a8_dynamic.py \
    tests/ut/core/test_ascend_forward_context.py tests/ut/ops/test_moe_comm_method.py
```

For a balanced EP16 replay, compare identical top-10 routes at 102 and 153
rows per rank. Check output tensors and expert counts before timing. Run
the stock and packed kernels in separate processes. Use a device trace to
verify `MegaMoe` dispatch and the W4A8 and W8A8 inputs.

The kernel changes apply to the CANN ops-transformer MegaMoE sources,
copyright 2026 Huawei Technologies Co., Ltd., under the accompanying
CANN Open Software License Agreement 2.0.
