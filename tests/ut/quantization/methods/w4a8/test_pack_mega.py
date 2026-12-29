# SPDX-License-Identifier: Apache-2.0
import hashlib

import numpy as np
import pytest
import torch

from vllm_ascend.quantization.methods.w4a8 import pack_mega
from vllm_ascend.quantization.methods.w4a8.w4a8 import _pack_routed_experts


@pytest.mark.parametrize("ep,slots", [(8, 66), (16, 33)])
def test_expert_counts(ep, slots):
    assert pack_mega.local_expert_count(ep) == slots
    with pytest.raises(ValueError):
        pack_mega.local_expert_count(4)


@pytest.mark.parametrize("k,n", [(64, 256), (1024, 4096), (4096, 2048)])
def test_pack_round_trip(k, n):
    raw = np.random.default_rng(145).integers(-128, 128, (2, k, n // 2), dtype=np.int8)
    original = raw.copy()
    _pack_routed_experts(torch.from_numpy(raw), raw.shape)
    for weight, expected in zip(raw, original):
        # Emulate the following NZ cast and decode low/high K nibbles independently.
        nz = weight.view(np.uint8).reshape(k, -1, 32).transpose(1, 0, 2).copy()
        tiles = nz.reshape(n // 256, k // 64, 256, 32)
        nibbles = np.stack((tiles & 15, tiles >> 4), axis=-1).reshape(n // 256, k // 64, 256, 64)
        logical = nibbles.transpose(1, 3, 0, 2).reshape(k, n)
        unpacked = logical[:, ::2] | (logical[:, 1::2] << 4)
        np.testing.assert_array_equal(unpacked.view(np.int8), expected)


def test_incomplete_tiles_and_wrong_dtype():
    for x in (np.empty((1, 128), np.int8), np.empty((64, 129), np.int8), np.empty((64, 128), np.float32)):
        with pytest.raises(ValueError):
            pack_mega.pack_expert(x)
    with pytest.raises(ValueError):
        _pack_routed_experts(torch.zeros(2, 64, 128, dtype=torch.int8), (1, 64, 128))


def test_require_matching_kernel(tmp_path):
    with pytest.raises(ValueError):
        pack_mega.verify_packed_kernel(None)
    kernel = tmp_path / pack_mega._KERNEL_DIR / pack_mega._KERNEL
    kernel.parent.mkdir(parents=True)
    kernel.write_bytes(b"stock")
    with pytest.raises(ValueError, match="does not match"):
        pack_mega.verify_packed_kernel(str(tmp_path))
    valid = b"packed"
    (tmp_path / "packed-megamoe-v1.sha256").write_text(hashlib.sha256(valid).hexdigest())
    with pytest.raises(ValueError, match="does not match"):
        pack_mega.verify_packed_kernel(str(tmp_path))
    kernel.write_bytes(valid)
    pack_mega.verify_packed_kernel(str(tmp_path))
