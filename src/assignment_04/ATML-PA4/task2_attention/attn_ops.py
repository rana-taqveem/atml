"""Task 2A attention operators on [B, H, L, d] tensors.

* dense_attention:    explicit QK^T, causal (or boolean) mask, numerically stable softmax, PV.
                      Fully masked rows return 0 (not NaN).
* tiled_attention:    exact blockwise forward with an online softmax (running max m, normalizer l,
                      unnormalized accumulator o), skipping tiles above the causal diagonal; never
                      materializes the L x L score matrix. Backward = custom autograd.Function that
                      recomputes score tiles from the saved log-sum-exp (FlashAttention-2 style), so
                      only O, LSE (and inputs) are stored. Accumulation in FP32.
* tiled_attention_autograd: same forward loop, differentiated by autograd through every tile
                      (stores per-tile intermediates; this is the "naive" Python tiling path).
* sdpa:               torch.nn.functional.scaled_dot_product_attention, optionally forcing a backend.
These Python implementations are correctness references, not fused kernels.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def dense_attention(q, k, v, causal: bool = True, mask: torch.Tensor | None = None):
    d = q.shape[-1]
    s = (q @ k.transpose(-1, -2)) / math.sqrt(d)
    L, S = q.shape[-2], k.shape[-2]
    allowed = torch.ones(L, S, dtype=torch.bool, device=q.device)
    if causal:
        allowed = torch.tril(allowed, diagonal=S - L)
    if mask is not None:
        allowed = allowed & mask
    s = s.masked_fill(~allowed, float("-inf"))
    m = s.amax(-1, keepdim=True)
    m = torch.where(torch.isfinite(m), m, torch.zeros_like(m))       # all-masked rows
    p = torch.exp(s - m)
    den = p.sum(-1, keepdim=True)
    p = p / torch.where(den > 0, den, torch.ones_like(den))
    return p @ v


def _tiled_forward(q, k, v, bq: int, bk: int, track_grad: bool = False):
    """Returns (O in input dtype, LSE fp32 [B,H,L]). Causal, L == S."""
    B, H, L, d = q.shape
    acc = torch.promote_types(q.dtype, torch.float32)    # FP32 accumulation (FP64 stays FP64)
    scale = 1.0 / math.sqrt(d)
    out = [] if track_grad else torch.empty_like(q)
    lses = [] if track_grad else torch.empty(B, H, L, device=q.device, dtype=acc)
    for qs in range(0, L, bq):
        qe = min(qs + bq, L)
        qi = q[:, :, qs:qe].to(acc)
        m = torch.full((B, H, qe - qs, 1), float("-inf"), device=q.device, dtype=acc)
        l = torch.zeros(B, H, qe - qs, 1, device=q.device, dtype=acc)
        o = torch.zeros(B, H, qe - qs, d, device=q.device, dtype=acc)
        for ks in range(0, qe, bk):                       # tiles fully above the diagonal are skipped
            ke = min(ks + bk, L)
            s = (qi @ k[:, :, ks:ke].to(acc).transpose(-1, -2)) * scale
            if ke > qs:                                   # tile intersects the diagonal: causal mask
                qpos = torch.arange(qs, qe, device=q.device).unsqueeze(1)
                kpos = torch.arange(ks, ke, device=q.device).unsqueeze(0)
                s = s.masked_fill(kpos > qpos, float("-inf"))
            m_new = torch.maximum(m, s.amax(-1, keepdim=True))
            alpha = torch.exp(torch.where(torch.isfinite(m), m - m_new, torch.full_like(m, float("-inf"))))
            p = torch.exp(s - m_new)
            l = alpha * l + p.sum(-1, keepdim=True)
            o = alpha * o + p @ v[:, :, ks:ke].to(acc)
            m = m_new
        oi = o / l
        if track_grad:
            out.append(oi)
            lses.append((m + torch.log(l)).squeeze(-1))
        else:
            out[:, :, qs:qe] = oi.to(q.dtype)
            lses[:, :, qs:qe] = (m + torch.log(l)).squeeze(-1)
    if track_grad:
        return torch.cat(out, 2).to(q.dtype), torch.cat(lses, 2)
    return out, lses


class TiledAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, bq, bk):
        o, lse = _tiled_forward(q, k, v, bq, bk)
        ctx.save_for_backward(q, k, v, o, lse)
        ctx.bq, ctx.bk = bq, bk
        return o

    @staticmethod
    def backward(ctx, do):
        q, k, v, o, lse = ctx.saved_tensors
        bq, bk = ctx.bq, ctx.bk
        B, H, L, d = q.shape
        acc = torch.promote_types(q.dtype, torch.float32)
        scale = 1.0 / math.sqrt(d)
        dq = torch.zeros(B, H, L, d, device=q.device, dtype=acc)
        dk = torch.zeros_like(dq)
        dv = torch.zeros_like(dq)
        Dvec = (do.to(acc) * o.to(acc)).sum(-1, keepdim=True)            # rowsum(dO * O)
        for qs in range(0, L, bq):
            qe = min(qs + bq, L)
            qi, doi = q[:, :, qs:qe].to(acc), do[:, :, qs:qe].to(acc)
            li, Di = lse[:, :, qs:qe].unsqueeze(-1), Dvec[:, :, qs:qe]
            for ks in range(0, qe, bk):
                ke = min(ks + bk, L)
                kj, vj = k[:, :, ks:ke].to(acc), v[:, :, ks:ke].to(acc)
                s = (qi @ kj.transpose(-1, -2)) * scale
                if ke > qs:
                    qpos = torch.arange(qs, qe, device=q.device).unsqueeze(1)
                    kpos = torch.arange(ks, ke, device=q.device).unsqueeze(0)
                    s = s.masked_fill(kpos > qpos, float("-inf"))
                p = torch.exp(s - li)
                dv[:, :, ks:ke] += p.transpose(-1, -2) @ doi
                dp = doi @ vj.transpose(-1, -2)
                ds = p * (dp - Di)
                dq[:, :, qs:qe] += (ds @ kj) * scale
                dk[:, :, ks:ke] += (ds.transpose(-1, -2) @ qi) * scale
        return dq.to(q.dtype), dk.to(k.dtype), dv.to(v.dtype), None, None


def tiled_attention(q, k, v, bq: int = 128, bk: int = 128):
    return TiledAttention.apply(q, k, v, bq, bk)


def tiled_attention_autograd(q, k, v, bq: int = 128, bk: int = 128):
    return _tiled_forward(q, k, v, bq, bk, track_grad=True)[0]


SDPA_BACKENDS = ["math", "efficient", "flash", "cudnn"]


def sdpa(q, k, v, backend: str | None = None):
    if backend is None:
        return F.scaled_dot_product_attention(q, k, v, is_causal=True)
    from torch.nn.attention import SDPBackend, sdpa_kernel

    bk = {"math": SDPBackend.MATH, "efficient": SDPBackend.EFFICIENT_ATTENTION,
          "flash": SDPBackend.FLASH_ATTENTION, "cudnn": SDPBackend.CUDNN_ATTENTION}[backend]
    with sdpa_kernel([bk]):
        return F.scaled_dot_product_attention(q, k, v, is_causal=True)


def default_backend_kernels(q, k, v) -> list[str]:
    """Kernel names executed by the default SDPA dispatch (profiler)."""
    from torch.profiler import ProfilerActivity, profile

    acts = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if q.is_cuda else [])
    with profile(activities=acts) as prof:
        sdpa(q, k, v)
        if q.is_cuda:
            torch.cuda.synchronize()
    names = sorted({e.key for e in prof.key_averages()})
    keys = ("flash", "fmha", "efficient", "cudnn", "attention", "softmax", "bmm", "gemm", "_scaled_dot")
    return [n for n in names if any(x in n.lower() for x in keys)]
