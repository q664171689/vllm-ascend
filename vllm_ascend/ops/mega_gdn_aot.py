# SPDX-License-Identifier: Apache-2.0
"""Register the A3 Mega GDN decode package before the first CANN custom call."""

import json

# Global hidden size, K heads, V heads and TP. The FlashInfer contract uses local heads.
_QWEN_35B = (2048, 16, 32)
_QWEN_397B = (4096, 16, 64)


def supports_mega_gdn_geometry(layer) -> bool:
    geometry = (layer.hidden_size, layer.num_k_heads, layer.num_v_heads)
    return (geometry == _QWEN_35B and layer.tp_size in (1, 2, 4)) or (geometry == _QWEN_397B and layer.tp_size == 2)


def preload_mega_gdn_packages():
    from flashinfer._resources import data_root
    from flashinfer.jit.op_package import load_op_packages

    packages = sorted(p.parent for p in (data_root() / "op_packages").glob("*/op-package.json"))
    required = "ascendc/qwen/mega_gdn_decode/catlass/op_package/Ascend910C"
    keys = {json.loads((p / "op-package.json").read_text())["recipe"]["kernel_id"] for p in packages}
    if required not in keys:
        raise RuntimeError(f"FlashInfer A3 wheel is missing {required}")
    # CANN snapshots the vendor set on first use. Register all installed packages together.
    load_op_packages(packages, target_soc="Ascend910C")
