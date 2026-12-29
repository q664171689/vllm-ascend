#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Build the AOT package in a clean, disposable flashinfer-ascend checkout.
set -eo pipefail
patch_dir=$(cd "$(dirname "$0")" && pwd)
cd "${1:?pass a clean flashinfer-ascend checkout with submodules}"
rev=cf681f67df14f0e0f09e5a4926929fac6075a921
if [[ "$(git rev-parse HEAD)" != "$rev" || -n "$(git status --porcelain)" ]]; then
    echo "Expected a clean checkout of $rev" >&2
    exit 1
fi
git apply --check "$patch_dir/kernel.patch"
git apply "$patch_dir/kernel.patch"
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
kernel=ascendc/qwen/mega_gdn_decode/catlass/op_package/Ascend910C
python3 -B -m flashinfer.operators generate --kernel-id "$kernel"
python3 -B -m flashinfer.operators build --kernel-id "$kernel" \
    --output-dir build/mega_gdn/flashinfer/data --cache-dir build/mega-cache
