"""Vectorized bit packing along the last dimension (b in {2, 4, 8} fast paths, general fallback)."""
from __future__ import annotations

import math

import torch


def pack_last(q: torch.Tensor, b: int) -> torch.Tensor:
    """Pack integer codes (< 2^b) along the last dim into uint8; last dim * b must be a multiple of 8."""
    q = q.to(torch.uint8)
    if b == 8:
        return q.contiguous()
    if b in (2, 4):
        per = 8 // b
        assert q.shape[-1] % per == 0
        q = q.reshape(*q.shape[:-1], q.shape[-1] // per, per)
        out = torch.zeros(q.shape[:-1], dtype=torch.uint8, device=q.device)
        for i in range(per):
            out |= q[..., i] << (b * i)
        return out
    from task1_compress.quant import pack_bits  # general bit stream (e.g. b = 3)

    return pack_bits(q, b)


def unpack_last(p: torch.Tensor, b: int, n_last: int) -> torch.Tensor:
    if b == 8:
        return p
    if b in (2, 4):
        per = 8 // b
        mask = (1 << b) - 1
        parts = [(p >> (b * i)) & mask for i in range(per)]
        return torch.stack(parts, -1).reshape(*p.shape[:-1], p.shape[-1] * per)[..., :n_last]
    raise NotImplementedError(b)


def packed_len(n: int, b: int) -> int:
    return math.ceil(n * b / 8)
