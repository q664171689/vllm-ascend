"""A6 BF16 DFlash scatter into Mooncake's head-major paged cache."""
import torch
from vllm.triton_utils import tl, triton


@triton.jit(do_not_specialize=["rows", "pages"])
def _store_hnd_kv(k, v, kc, vc, slots, rows, pages,
                  H: tl.constexpr, D: tl.constexpr, N: tl.constexpr,
                  S0: tl.constexpr, S1: tl.constexpr, S2: tl.constexpr,
                  BLOCK: tl.constexpr):
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    row = idx // (H * D)
    head = idx // D % H
    valid = row < rows
    slot = tl.load(slots + row, mask=valid, other=-1).to(tl.int64)
    valid = valid & (slot >= 0) & (slot < pages * N)
    safe = tl.where(valid, slot, 0)
    offset = (safe // N) * S0 + head.to(tl.int64) * S1 + (safe % N) * S2 + idx % D
    key = tl.load(k + idx, mask=valid, other=0.)
    val = tl.load(v + idx, mask=valid, other=0.)
    tl.store(kc + offset, key, mask=valid)
    tl.store(vc + offset, val, mask=valid)


def store_hnd_kv(k, v, kc, vc, slots):
    pages, heads, width, dim = kc.shape
    rows = slots.numel()
    if not rows:
        return
    if not (kc.shape == vc.shape and kc.stride() == vc.stride() and kc.stride(-1) == 1
            and k.shape == v.shape and k.numel() == rows * heads * dim
            and k.dtype == v.dtype == kc.dtype == vc.dtype == torch.bfloat16
            and slots.dtype in (torch.int32, torch.int64)):
        raise ValueError(f"Unsupported DFlash HND scatter: {k.shape} {kc.shape} {slots.shape}")
    block = 512
    _store_hnd_kv[(triton.cdiv(k.numel(), block),)](
        k.contiguous(), v.contiguous(), kc, vc, slots.contiguous(), rows, pages,
        heads, dim, width, kc.stride(0), kc.stride(1), kc.stride(2), block)

