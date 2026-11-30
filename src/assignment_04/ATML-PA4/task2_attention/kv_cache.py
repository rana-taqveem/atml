"""KV-cache compression for Task 2C (Qwen2.5-1.5B-Instruct, GQA: 28 layers x 2 KV heads x 128 dims).

Conventions (fixed before evaluation):
  * quantization groups of 64 elements, asymmetric, FP16 scale + FP16 offset per group (4 metadata
    bytes); code q = clip(round((x - offset) / scale), 0, 2^b - 1), x_hat = offset + scale * q, with
    offset = group min (no integer zero-point; scale floored at 1e-6);
  * token-wise layout: groups run along the feature dimension of each token (K and V);
    channel-wise-K / token-wise-V (KIVI): K groups run along 64 consecutive tokens of one channel;
  * only complete 64-token groups are quantized; the trailing L mod 64 tokens (and new tokens until
    they complete a group) stay FP16 for both K and V and for both layouts;
  * the matched budget is the serialized size of the channel-K/token-V INT4 context cache:
        M_b(L) = 2 n_l H d [ floor(L/64) (64 b/8 + 4) + 2 (L mod 64) ];
  * retained-position selections are shared across all layers and heads (one global index set);
    selective methods additionally pay 2 bytes (int16) per FP16-selected position for indices.
Values are dequantized to FP16 for ordinary SDPA; packed bytes are counted from real packed buffers.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import torch
import torch.nn.functional as F

from common.bitpack import pack_last

G = 64
SINK, RECENT = 8, 64
IDX_BYTES = 2


@dataclass
class Geo:
    n_layers: int
    n_kv: int
    d: int

    @property
    def channels(self) -> int:          # stored KV channels: 2 n_l H d
        return 2 * self.n_layers * self.n_kv * self.d

    @property
    def fp16_pos_bytes(self) -> int:    # one FP16 token position, K and V, all layers
        return 2 * self.channels


def geo_of(model) -> Geo:
    c = model.config
    return Geo(c.num_hidden_layers, c.num_key_value_heads, getattr(c, "head_dim", c.hidden_size // c.num_attention_heads))


def M_b(L: int, b: int, g: Geo) -> int:
    return g.channels * ((L // G) * (G * b // 8 + 4) + 2 * (L % G))


def M_16(L: int, g: Geo) -> int:
    return 2 * g.channels * L


# ----------------------------------------------------------------------------- quantizers
def _q(xg: torch.Tensor, b: int, dim: int):
    mn = xg.amin(dim, keepdim=True)
    mx = xg.amax(dim, keepdim=True)
    scale = ((mx - mn) / (2 ** b - 1)).clamp(min=1e-6).half()
    off = mn.half()
    q = torch.clamp(torch.round((xg - off.float()) / scale.float()), 0, 2 ** b - 1)
    deq = off.float() + scale.float() * q
    return q.to(torch.uint8), scale, off, deq


def quant_tokenwise(x: torch.Tensor, b: int, pack: bool = False):
    """x [B,H,L,D] -> groups along D. Returns dequantized FP16 and (optionally) packed buffers."""
    B, H, L, D = x.shape
    q, s, o, deq = _q(x.float().reshape(B, H, L, D // G, G), b, -1)
    out = {"deq": deq.reshape(B, H, L, D).to(x.dtype)}
    if pack:
        out["packed"] = {"codes": pack_last(q, b), "scale": s, "offset": o}
    return out


def quant_channelwise(x: torch.Tensor, b: int, pack: bool = False):
    """x [B,H,L,D] with L % 64 == 0 -> groups along L (64 consecutive tokens of one channel)."""
    B, H, L, D = x.shape
    assert L % G == 0
    xg = x.float().reshape(B, H, L // G, G, D)
    q, s, o, deq = _q(xg, b, 3)
    out = {"deq": deq.reshape(B, H, L, D).to(x.dtype)}
    if pack:
        out["packed"] = {"codes": pack_last(q.transpose(3, 4).contiguous(), b), "scale": s, "offset": o}
    return out


def packed_nbytes(p: dict) -> int:
    return sum(t.numel() * t.element_size() for t in p.values())


def quantize_kv(K, V, b: int, layout: str, pack: bool = False):
    """Quantize complete groups of K and V ([B,H,L,D], L % 64 == 0) in the given layout."""
    if layout == "token":
        k, v = quant_tokenwise(K, b, pack), quant_tokenwise(V, b, pack)
    elif layout == "channel_k":
        k, v = quant_channelwise(K, b, pack), quant_tokenwise(V, b, pack)
    else:
        raise ValueError(layout)
    nbytes = (packed_nbytes(k["packed"]) + packed_nbytes(v["packed"])) if pack else None
    return k["deq"], v["deq"], nbytes


# ----------------------------------------------------------------------------- policies
@dataclass
class Compressed:
    """Result of compressing the pre-question context cache of one prompt."""
    method: str
    keys: list = field(default_factory=list)     # per layer [B,H,n,D] FP16 (dequantized)
    values: list = field(default_factory=list)
    positions: torch.Tensor | None = None        # absolute positions kept, ascending (len n)
    fp16_positions: torch.Tensor | None = None   # positions stored in FP16 (selection/evidence metric)
    bytes: dict = field(default_factory=dict)
    quant_layout: str | None = None              # for re-quantizing appended tokens
    quant_bits: int | None = None
    quant_upto: int = 0                          # physical slots [0, quant_upto) are quantized


def _gather(Ks, Vs, pos):
    return [k[:, :, pos] for k in Ks], [v[:, :, pos] for v in Vs]


def evict_budget_positions(budget: int, g: Geo, idx_per_pos: int) -> int:
    return int(budget // (g.fp16_pos_bytes + idx_per_pos))


def sink_recent(Ks, Vs, Lc: int, budget: int, g: Geo) -> Compressed:
    n = min(Lc, evict_budget_positions(budget, g, 0))
    pos = torch.cat([torch.arange(min(SINK, n)), torch.arange(Lc - max(n - SINK, 0), Lc)]).unique()
    k, v = _gather(Ks, Vs, pos.to(Ks[0].device))
    return Compressed("evict_sink_recent", k, v, pos, pos,
                      {"fp16_payload": len(pos) * g.fp16_pos_bytes, "indices": 0, "total": len(pos) * g.fp16_pos_bytes,
                       "n_fp16_positions": len(pos)})


def protected(Lc: int) -> torch.Tensor:
    return torch.cat([torch.arange(min(SINK, Lc)), torch.arange(max(Lc - RECENT, 0), Lc)]).unique()


def top_positions(scores: torch.Tensor, Lc: int, n_extra: int) -> torch.Tensor:
    s = scores.clone().float()
    s[protected(Lc)] = -float("inf")
    n_extra = max(0, min(n_extra, Lc - len(protected(Lc))))
    top = torch.topk(s, n_extra).indices if n_extra else torch.empty(0, dtype=torch.long)
    return torch.cat([protected(Lc), top.cpu()]).unique()


def question_aware(Ks, Vs, Lc: int, budget: int, g: Geo, scores: torch.Tensor) -> Compressed:
    n = min(Lc, evict_budget_positions(budget, g, IDX_BYTES))
    pos = top_positions(scores, Lc, n - len(protected(Lc)))
    k, v = _gather(Ks, Vs, pos.to(Ks[0].device))
    pay = len(pos) * g.fp16_pos_bytes
    return Compressed("evict_question_aware", k, v, pos, pos,
                      {"fp16_payload": pay, "indices": IDX_BYTES * len(pos), "total": pay + IDX_BYTES * len(pos),
                       "n_fp16_positions": len(pos)})


def uniform_quant(Ks, Vs, Lc: int, b: int, layout: str, g: Geo) -> Compressed:
    nq = (Lc // G) * G
    keys, values, nbytes = [], [], 0
    for K, V in zip(Ks, Vs):
        kd, vd, nb = quantize_kv(K[:, :, :nq], V[:, :, :nq], b, layout, pack=True)
        keys.append(torch.cat([kd, K[:, :, nq:]], 2))
        values.append(torch.cat([vd, V[:, :, nq:]], 2))
        nbytes += nb
    resid = 2 * g.channels * (Lc - nq)
    pos = torch.arange(Lc)
    return Compressed(f"int{b}_{layout}", keys, values, pos, torch.arange(nq, Lc),
                      {"packed_groups": nbytes, "fp16_residual": resid, "indices": 0, "total": nbytes + resid,
                       "formula_M_b": M_b(Lc, b, g)}, layout, b, nq)


def hybrid_bytes(n_fp16: int, n_low: int, g: Geo, b_low: int = 2) -> dict:
    groups, resid = divmod(n_low, G)
    low = groups * g.channels * (G * b_low // 8 + 4)
    fp = (n_fp16 + resid) * g.fp16_pos_bytes
    idx = IDX_BYTES * n_fp16
    return {"fp16_payload": fp, "low_groups": low, "indices": idx, "total": fp + low + idx,
            "n_fp16_selected": n_fp16, "n_low_residual_fp16": resid, "n_low_quantized": groups * G}


def hybrid(Ks, Vs, Lc: int, budget: int, g: Geo, scores: torch.Tensor, b_low: int = 2) -> Compressed:
    base = len(protected(Lc))
    lo, hi = 0, Lc - base                        # largest extra FP16 count within budget
    fits = lambda h: hybrid_bytes(base + h, Lc - base - h, g, b_low)["total"] <= budget
    if not fits(0):
        raise ValueError("hybrid infeasible at h=0")
    while lo < hi:
        mid = (lo + hi + 1) // 2
        lo, hi = (mid, hi) if fits(mid) else (lo, mid - 1)
    sel = top_positions(scores, Lc, lo)
    mask = torch.zeros(Lc, dtype=torch.bool)
    mask[sel] = True
    rest = torch.arange(Lc)[~mask]
    ngr = (len(rest) // G) * G
    low_pos, resid_pos = rest[:ngr], rest[ngr:]          # oldest leftovers in INT2 groups, newest FP16
    fp_pos = torch.cat([sel, resid_pos]).sort().values
    dev = Ks[0].device
    keys, values, nbytes = [], [], 0
    order = torch.cat([fp_pos, low_pos]).sort()
    for K, V in zip(Ks, Vs):
        kf, vf = K[:, :, fp_pos.to(dev)], V[:, :, fp_pos.to(dev)]
        kd, vd, nb = (quantize_kv(K[:, :, low_pos.to(dev)], V[:, :, low_pos.to(dev)], b_low, "channel_k", pack=True)
                      if ngr else (K[:, :, :0], V[:, :, :0], 0))
        kk, vv = torch.cat([kf, kd], 2), torch.cat([vf, vd], 2)
        idx = order.indices.to(dev)
        keys.append(kk[:, :, idx])
        values.append(vv[:, :, idx])
        nbytes += nb
    by = hybrid_bytes(len(sel), Lc - len(sel), g, b_low)
    by["low_groups_measured"] = nbytes
    assert nbytes == by["low_groups"], (nbytes, by["low_groups"])
    return Compressed(f"hybrid_fp16_int{b_low}", keys, values, order.values, sel, by)


# ----------------------------------------------------------------------------- cache plumbing
def build_cache(model, comp: Compressed):
    from transformers import DynamicCache

    cache = DynamicCache(config=model.config)
    for li, (k, v) in enumerate(zip(comp.keys, comp.values)):
        cache.update(k.contiguous(), v.contiguous(), li)
    return cache


def cache_kv(cache, li):
    lay = cache.layers[li]
    return lay.keys, lay.values


@torch.no_grad()
def requantize_tail(cache, comp: Compressed):
    """INT layouts: quantize every newly completed 64-token group of appended tokens (in place)."""
    if comp.quant_layout is None:
        return 0
    n = cache.layers[0].keys.shape[2]
    done = 0
    while n - comp.quant_upto >= G:
        a, b = comp.quant_upto, comp.quant_upto + G
        for lay in cache.layers:
            kd, vd, _ = quantize_kv(lay.keys[:, :, a:b], lay.values[:, :, a:b], comp.quant_bits, comp.quant_layout)
            lay.keys[:, :, a:b] = kd
            lay.values[:, :, a:b] = vd
        comp.quant_upto = b
        done += 1
    return done


def decode_bytes(n_new: int, comp: Compressed, g: Geo) -> int:
    """Bytes of the question suffix + generated tokens appended after compression."""
    return n_new * g.fp16_pos_bytes


def reconstruction_error(Ks, Vs, comp: Compressed) -> dict:
    """Relative Frobenius error of K and V over retained positions (quantized layouts / hybrid)."""
    nk = dk = nv = dv = 0.0
    pos = comp.positions.to(Ks[0].device)
    for K, V, kh, vh in zip(Ks, Vs, comp.keys, comp.values):
        kr, vr = K[:, :, pos].float(), V[:, :, pos].float()
        nk += (kh.float() - kr).pow(2).sum().item()
        dk += kr.pow(2).sum().item()
        nv += (vh.float() - vr).pow(2).sum().item()
        dv += vr.pow(2).sum().item()
    return {"k_rel_err": (nk / dk) ** 0.5, "v_rel_err": (nv / dv) ** 0.5}


def maxpool_scores(s: torch.Tensor, k: int = 7) -> torch.Tensor:
    return F.max_pool1d(s.view(1, 1, -1), k, stride=1, padding=k // 2).view(-1)
