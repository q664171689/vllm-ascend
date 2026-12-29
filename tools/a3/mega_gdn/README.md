# MegaGDN speculative decode on A3

This opt-in path fuses the QKVZ and B/A projections, short convolution,
RecoverSSM verification, gated normalization, and output projection.
The tensor-parallel reduction remains in the plugin. Prefill, mixed batches,
and incompatible layer geometries keep the native path.

## Build and enable

Use a clean [FlashInfer Ascend](https://gitcode.com/Ascend/flashinfer-ascend)
checkout with its submodules and build dependencies. Source the CANN
environment first. The script patches the checkout in place and builds the
Ascend910C operator package.

```bash
git clone https://gitcode.com/Ascend/flashinfer-ascend.git /tmp/fi-gdn
git -C /tmp/fi-gdn checkout cf681f67df14f0e0f09e5a4926929fac6075a921
git -C /tmp/fi-gdn submodule update --init --recursive
bash tools/a3/mega_gdn/build.sh /tmp/fi-gdn
```

Use the patched Python implementation with its matching AOT package and
generated registry. Include the package from
`build/mega_gdn/flashinfer/data` in the FlashInfer installation's
`flashinfer/data/op_packages`. Replace any older package for this kernel
in that private installation. Keep other registered kernels intact.
The worker checks for the A3 package before its first custom call.

Enable `enable_mega_gdn_decode` in `--additional-config` on both sides
of a disaggregated deployment. Use RecoverSSM, DFlash with five draft
tokens and TP2 for Qwen3.5-397B. Leave the flag off to use native GDN.
The FP32 checkpoint stride uses 512-byte alignment on this geometry.
Each KV group owns its page IDs even when groups share request metadata.
Graph replay refreshes those IDs in place before verify and commit.

## Validation

```bash
python3 -m pytest -q tests/ut/models/test_recover_decode.py \
    tests/ut/models/test_qwen_gdn_recoverssm_metadata.py \
    tests/ut/ops/test_mega_gdn_geometry.py tests/ut/ops/test_gdn_layerwise_kv.py \
    tests/ut/core/test_dflash_kv_cache.py
```

In the patched FlashInfer tree, run
`python3 -m pytest tests/operators/models/qwen/test_mega_gdn_decode.py`
on A3. Inspect a decode trace for `MegaGdnDecode` on each TP rank.
Check a fixed greedy prompt through both the PD proxy and a direct decoder
request. Wrong page IDs can leave the first local token correct while
corrupting subsequent tokens.

The external source changes in `kernel.patch` apply to FlashInfer Ascend
under the accompanying CANN Open Software License Agreement 2.0.
They add 397B TP2 geometry, grouped short-window verification, and tests.
