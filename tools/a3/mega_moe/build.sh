#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Run after sourcing the CANN 9.3.0.P250 environment.
set -eo pipefail
work="${1:?pass a new absolute directory for the private OPP}"
[[ "$work" == /* ]] || { echo "Use an absolute output path" >&2; exit 1; }
here=$(cd "$(dirname "$0")" && pwd)
opp=/usr/local/Ascend/cann/opp
impl="$opp/built-in/op_impl/ai_core/tbe/impl/ops_transformer"
src="$impl/ascendc/mega_moe/op_kernel"
(cd "$src/arch22" && sha256sum -c "$here/sources.sha256")
mkdir "$work"
mkdir -p "$work"/{ascendc/mega_moe/op_kernel,dynamic,bin}
cp -R "$src/arch22" "$work/ascendc/mega_moe/op_kernel/"
cp "$impl/dynamic/mega_moe.py" "$work/dynamic/"
ln -s "$impl/ascendc/common" "$work/ascendc/common"
cd "$work/ascendc/mega_moe/op_kernel"
git apply --check "$here/kernel.patch"
git apply "$here/kernel.patch"
cd "$work"
opc "$work/dynamic/mega_moe.py" --main_func=mega_moe --input_param="$here/param.json" \
    --soc_version=Ascend910_9362 --output="$work/bin" --impl_mode=high_performance,optional \
    --simplified_key_mode=0 --op_mode=dynamic
python3 "$here/overlay.py" "$work"
