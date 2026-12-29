# Qwen3.5-397B A3 single-decode snapshot

This branch preserves the DP8 TP2 EP16 workload with five DFlash draft tokens,
RecoverSSM, dynamic EPLB, shared expert overlap and packed W4A8 MegaMoE.
MegaGDN runs with separate TP communication. The decoder uses the original
residual and normalization boundaries. The service set `enable_fused_mc2=0`,
`enable_packed_megamoe=true` and `enable_mega_gdn_decode=true`.
Use the matching FlashInfer Ascend MegaGDN package and a process-local CANN
OPP with the packed MegaMoE kernel. Those external dependencies and model
weights are separate from this source backup.

The plugin source was checked against the running configuration's archived
source tree. The following SHA-256 digests identify the two external A3
artifacts used for the run.

| Artifact | SHA-256 |
| --- | --- |
| MegaGDN op API library | `bcd0bdd6fbe983a7c8d7a21fde028407575e82f98f133519f3278c0ecb00d480` |
| Packed MegaMoE kernel object | `0e733fe017af33d2d223dbba061851fe1cca67e62e684bfa02bc9b3d5d67ef87` |

## RecoverSSM verification libraries

The fallback verification path loads two libraries next to
`vllm_ascend/ops/gdn_recoverssm_ascendc.py`. This directory contains the
two translation units from the measured build and its CMake targets.
The other experimental targets are omitted. In the matching A3 development
environment, load the CANN toolkit and activate the serving Python environment.
Run from the repository root in a clean checkout.

```bash
sites=$(python3 -c 'import sysconfig; print(sysconfig.get_path("platlib"))')
build=$(mktemp -d)
cmake -S tools/a3/recoverssm_combo -B "$build" \
    -DASCEND_HOME_PATH="$ASCEND_HOME_PATH" -DSITES="$sites" \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH="$sites/torch/share/cmake"
cmake --build "$build" --target flow_combo -j 4
cp "$build/lib/libk_combo.so" "$build/libflow_combo.so" vllm_ascend/ops/
```

This is a single-decode performance snapshot. It predates the later
per-group KV page fix for disaggregated serving. Synthetic acceptance
is suitable for timing only.
