"""Losslessly reorder two signed INT4 values per byte for 256-column L0B loads."""
import numpy as np

BLOCK_N = 256
BLOCK_K = 64
NZ_BYTES = 32


def pack_expert(raw):
    if raw.dtype != np.int8 or raw.ndim != 2 or not raw.flags.c_contiguous:
        raise ValueError("expected a contiguous int8 [K,N/2] matrix")
    k, half_n = raw.shape
    if not k or not half_n or k % BLOCK_K or (2*half_n) % BLOCK_N:
        raise ValueError("incomplete K or N tile")
    x = raw.view(np.uint8).reshape(k//BLOCK_K, BLOCK_K//2, 2, half_n)
    # One output byte contains K-even in its low half and K-odd in its high half.
    even = x[:, :, 0, :]
    odd = x[:, :, 1, :]
    reordered = np.empty((k//BLOCK_K, BLOCK_K//2, half_n, 2), dtype=np.uint8)
    reordered[..., 0] = (even & 15) | (odd << 4)
    reordered[..., 1] = (even >> 4) | (odd & 240)
    # Physical storage [N/256,K/64,256,32]. Invert the upcoming ND to NZ cast.
    phys = reordered.reshape(k//BLOCK_K, BLOCK_K//2, 2*half_n//BLOCK_N, BLOCK_N).transpose(2,0,3,1)
    return np.ascontiguousarray(phys.reshape(half_n//NZ_BYTES,k,NZ_BYTES).transpose(1,0,2)).view(np.int8).reshape(k,half_n)
