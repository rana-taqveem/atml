"""Task 2B: tiny decoder-only Transformer for MQAR with interchangeable attention operators.

Fixed architecture: 2 pre-norm blocks, d_model 128, 4 heads x 32, 4x GELU MLP, learned token
embeddings (256-token vocabulary), sinusoidal positions, final LayerNorm, linear readout over the
64 value classes (IDs 128..191) at the supervised query positions. Only the attention operator
changes between variants, so all variants have identical parameter counts.

Operators (per head h, query position i, key position j <= i):
  dense          all j <= i
  window         i - W + 1 <= j <= i                      (W = 64)
  local_dilated  heads 0,1: window 64; heads 2,3: i - j in {0, 4, 8, ..., 252}
  linear         causal ELU+1 linear attention  a_i = phi(q_i)^T S_i / (phi(q_i)^T z_i + eps)
  hybrid (B3)    heads 0,1: window W_h softmax; heads 2,3: ELU+1 linear (Based-style local + global)
Masks are explicit boolean tensors (a correctness implementation, not an efficient sparse kernel);
linear attention uses the exactly equivalent masked quadratic form in training and a chunked
recurrent form (`linear_recurrent`) for the inference sweep.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

N_CLASSES, VALUE0, VOCAB = 64, 128, 256


def head_masks(kind: str, T: int, H: int = 4, W: int = 64, Wh: int = 32, device=None) -> torch.Tensor | None:
    """Boolean [H, T, T] (True = may attend) for softmax heads; None for dense causal."""
    i = torch.arange(T, device=device).unsqueeze(1)
    j = torch.arange(T, device=device).unsqueeze(0)
    causal = j <= i
    win = lambda w: causal & (i - j < w)
    if kind == "dense":
        return causal.expand(H, T, T)
    if kind == "window":
        return win(W).expand(H, T, T)
    if kind == "local_dilated":
        dil = causal & ((i - j) % 4 == 0) & (i - j <= 252)
        return torch.stack([win(64), win(64), dil, dil])
    if kind == "hybrid":
        return torch.stack([win(Wh), win(Wh), causal, causal])   # heads 2,3 unused (linear)
    raise ValueError(kind)


def phi(x):
    return F.elu(x) + 1


def linear_quadratic(q, k, v, eps: float = 1e-6):
    """Causal linear attention, masked quadratic form. q,k,v [B,h,T,d]."""
    fq, fk = phi(q), phi(k)
    T = q.shape[-2]
    A = (fq @ fk.transpose(-1, -2)) * torch.tril(torch.ones(T, T, device=q.device, dtype=q.dtype))
    return (A @ v) / (A.sum(-1, keepdim=True) + eps)


def linear_recurrent(q, k, v, chunk: int = 256, eps: float = 1e-6):
    """Chunked recurrent form: state S [d, d_v] and z [d] carried across chunks (O(T) memory in T)."""
    B, h, T, d = q.shape
    fq, fk = phi(q), phi(k)
    S = torch.zeros(B, h, d, v.shape[-1], device=q.device, dtype=q.dtype)
    z = torch.zeros(B, h, d, device=q.device, dtype=q.dtype)
    out = torch.empty_like(v)
    for s in range(0, T, chunk):
        e = min(s + chunk, T)
        qc, kc, vc = fq[:, :, s:e], fk[:, :, s:e], v[:, :, s:e]
        n = e - s
        tri = torch.tril(torch.ones(n, n, device=q.device, dtype=q.dtype))
        A = (qc @ kc.transpose(-1, -2)) * tri
        num = qc @ S + A @ vc
        den = (qc * z.unsqueeze(-2)).sum(-1, keepdim=True) + A.sum(-1, keepdim=True)
        out[:, :, s:e] = num / (den + eps)
        S = S + kc.transpose(-1, -2) @ vc
        z = z + kc.sum(-2)
    return out


class Attention(nn.Module):
    def __init__(self, kind: str, d_model=128, H=4, W=64, Wh=32):
        super().__init__()
        self.kind, self.H, self.dh, self.W, self.Wh = kind, H, d_model // H, W, Wh
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.o = nn.Linear(d_model, d_model)
        self.override: str | None = None          # test-time mask control (e.g. "window" on a dense model)
        self._mask_cache = {}

    def mask(self, kind, T, device):
        key = (kind, T, str(device))
        if key not in self._mask_cache:
            self._mask_cache[key] = head_masks(kind, T, self.H, self.W, self.Wh, device)
        return self._mask_cache[key]

    def forward(self, x):
        B, T, D = x.shape
        q, k, v = self.qkv(x).view(B, T, 3, self.H, self.dh).permute(2, 0, 3, 1, 4)
        kind = self.override or self.kind
        if kind == "linear":
            y = linear_quadratic(q, k, v)
        elif kind == "hybrid":
            m = self.mask("hybrid", T, x.device)[:2]
            ys = F.scaled_dot_product_attention(q[:, :2], k[:, :2], v[:, :2], attn_mask=m)
            yl = linear_quadratic(q[:, 2:], k[:, 2:], v[:, 2:])
            y = torch.cat([ys, yl], 1)
        else:
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=self.mask(kind, T, x.device))
        return self.o(y.transpose(1, 2).reshape(B, T, D))


class Block(nn.Module):
    def __init__(self, kind, d_model=128, H=4, **kw):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(d_model), nn.LayerNorm(d_model)
        self.attn = Attention(kind, d_model, H, **kw)
        self.mlp = nn.Sequential(nn.Linear(d_model, 4 * d_model), nn.GELU(), nn.Linear(4 * d_model, d_model))

    def forward(self, x):
        x = x + self.attn(self.n1(x))
        return x + self.mlp(self.n2(x))


def sinusoidal(T, d, device=None):
    pos = torch.arange(T, device=device).unsqueeze(1).float()
    i = torch.arange(0, d, 2, device=device).float()
    ang = pos / (10000 ** (i / d))
    pe = torch.zeros(T, d, device=device)
    pe[:, 0::2], pe[:, 1::2] = torch.sin(ang), torch.cos(ang)
    return pe


class MQARModel(nn.Module):
    def __init__(self, kind: str, d_model=128, H=4, n_layers=2, W=64, Wh=32):
        super().__init__()
        self.emb = nn.Embedding(VOCAB, d_model)
        self.blocks = nn.ModuleList([Block(kind, d_model, H, W=W, Wh=Wh) for _ in range(n_layers)])
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, N_CLASSES)
        self.d_model = d_model

    def set_override(self, kind: str | None):
        for b in self.blocks:
            b.attn.override = kind

    def forward(self, tokens, qpos=None):
        """tokens [B,T]; qpos [B,K] (padded with -1). Returns logits [B,K,64] (or [B,T,64])."""
        T = tokens.shape[1]
        x = self.emb(tokens) + sinusoidal(T, self.d_model, tokens.device)
        for b in self.blocks:
            x = b(x)
        x = self.norm(x)
        if qpos is None:
            return self.head(x)
        idx = qpos.clamp(min=0).unsqueeze(-1).expand(-1, -1, x.shape[-1])
        return self.head(x.gather(1, idx))


def n_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())


# ----------------------------------------------------------------------------- theory
def pair_counts(kind: str, T: int = 256, H: int = 4, W: int = 64, Wh: int = 32) -> dict:
    """Theoretical attended (query, key) pairs per layer (summed over heads) and per-query reach."""
    i = torch.arange(T).unsqueeze(1)
    j = torch.arange(T).unsqueeze(0)
    causal = (j <= i)
    if kind == "linear":
        return {"pairs_per_layer": 0, "positions_per_query_max": T, "note": "fixed-size state, no explicit pairs"}
    if kind == "hybrid":
        m = head_masks("hybrid", T, H, W, Wh)[:2]
        return {"pairs_per_layer": int(m.sum()), "positions_per_query_max": int(m[0, -1].sum()),
                "note": "2 window heads + 2 linear heads (state)"}
    m = head_masks(kind, T, H, W, Wh)
    return {"pairs_per_layer": int(m.sum()), "positions_per_query_max": int(m[:, -1].sum(-1).max()),
            "dense_pairs_per_layer": int(causal.sum()) * H}


def state_bytes(kind: str, T: int = 256, H: int = 4, dh: int = 32, W: int = 64, Wh: int = 32,
                n_layers: int = 2) -> dict:
    """Persistent decoding state per sequence (all layers): KV buffer and/or linear state."""
    f32 = 4
    if kind == "dense":
        b = n_layers * H * 2 * T * dh * f32
    elif kind == "window":
        b = n_layers * H * 2 * W * dh * f32
    elif kind == "local_dilated":
        b = n_layers * (2 * 2 * 64 * dh + 2 * 2 * 253 * dh) * f32     # dilated heads need the last 253 keys
    elif kind == "linear":
        b = n_layers * H * (dh * dh + dh) * f32
    elif kind == "hybrid":
        b = n_layers * (2 * 2 * Wh * dh * 2 + 2 * (dh * dh + dh) * f32)  # FP16 window buffer + FP32 states
    else:
        raise ValueError(kind)
    return {"state_bytes": b, "grows_with_T": kind == "dense"}
