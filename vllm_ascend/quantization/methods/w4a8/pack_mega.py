# SPDX-License-Identifier: Apache-2.0
"""Losslessly reorder two signed INT4 values per byte for 256-column L0B loads."""

import hashlib
from functools import lru_cache
from pathlib import Path

import numpy as np

BLOCK_N = 256
BLOCK_K = 64
NZ_BYTES = 32


def pack_expert(raw):
    if raw.dtype != np.int8 or raw.ndim != 2 or not raw.flags.c_contiguous:
        raise ValueError("expected a contiguous int8 [K,N/2] matrix")
    k, half_n = raw.shape
    if not k or not half_n or k % BLOCK_K or (2 * half_n) % BLOCK_N:
        raise ValueError("incomplete K or N tile")
    x = raw.view(np.uint8).reshape(k // BLOCK_K, BLOCK_K // 2, 2, half_n)
    # One output byte contains K-even in its low half and K-odd in its high half.
    even = x[:, :, 0, :]
    odd = x[:, :, 1, :]
    reordered = np.empty((k // BLOCK_K, BLOCK_K // 2, half_n, 2), dtype=np.uint8)
    reordered[..., 0] = (even & 15) | (odd << 4)
    reordered[..., 1] = (even >> 4) | (odd & 240)
    # Physical storage [N/256,K/64,256,32]. Invert the upcoming ND to NZ cast.
    phys = reordered.reshape(k // BLOCK_K, BLOCK_K // 2, 2 * half_n // BLOCK_N, BLOCK_N).transpose(2, 0, 3, 1)
    return (
        np.ascontiguousarray(phys.reshape(half_n // NZ_BYTES, k, NZ_BYTES).transpose(1, 0, 2))
        .view(np.int8)
        .reshape(k, half_n)
    )


_KERNEL_DIR = "built-in/op_impl/ai_core/tbe/kernel/ascend910_93/ops_transformer/mega_moe"
_KERNEL = "MegaMoe_0571806af2505f97714a1e388fa82aba.o"
_VALIDATED_BINARY = "0e733fe017af33d2d223dbba061851fe1cca67e62e684bfa02bc9b3d5d67ef87"
_EXPERT_SLOTS = 528


def local_expert_count(ep_size: int) -> int:
    if ep_size not in (8, 16):
        raise ValueError("Packed MegaMoE requires EP8 or EP16")
    return _EXPERT_SLOTS // ep_size


@lru_cache(maxsize=1)
def verify_packed_kernel(opp_path: str | None) -> None:
    """Fail before repacking if CANN would load an incompatible binary."""
    if not opp_path or not Path(opp_path).is_absolute():
        raise ValueError("Missing private CANN OPP for packed MegaMoE")
    root = Path(opp_path)
    artifact = root / _KERNEL_DIR / _KERNEL
    marker = root / "packed-megamoe-v1.sha256"
    if not artifact.is_file() or artifact.is_symlink():
        raise ValueError("Expected a private packed MegaMoE kernel")
    expected = marker.read_text().strip() if marker.is_file() else _VALIDATED_BINARY
    if hashlib.sha256(artifact.read_bytes()).hexdigest() != expected:
        raise ValueError("MegaMoE kernel does not match the packed W4A8 layout")
