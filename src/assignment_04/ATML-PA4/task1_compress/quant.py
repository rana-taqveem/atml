"""Weight-only post-training quantization for Task 1 (Q1 uniform, Q2 AWQ-style, Q3 mixed).

Quantizer convention (identical for Q1/Q2/Q3, fixed before any evaluation):
  * asymmetric min/max per group of 128 consecutive *input* columns of each output row, no clipping;
  * scale s = (w_max - w_min) / (2^b - 1), stored in FP16 (quantization uses the stored FP16 value);
  * zero-point z = round(-w_min / s) clamped to [0, 2^b - 1], stored as a b-bit integer;
  * q = clip(round(w / s) + z, 0, 2^b - 1) with torch.round (round half to even); w_hat = s (q - z);
  * no padding needed (1536 and 8960 are multiples of 128; asserted);
  * packing: little-endian bit stream along the input dimension, row-major; codes, zero-points and
    scales are packed per matrix and padded to a whole byte.
Evaluation uses reconstructed FP16 weights (no low-bit kernel is available on the T4); packed
bytes are counted from actually packed buffers.

AWQ-style scaling (Lin et al., 2024), reproduced parts: per-input-channel scales
s = mean|x|^alpha / sqrt(max * min), grid alpha in {0, 0.1, ..., 1}, chosen per linear group by the MSE
of the group's linear outputs on the calibration activations; scales folded into the preceding
RMSNorm / linear where algebraically valid. Not reproduced: AutoAWQ's module-output objective
(we use linear outputs), weight-clipping search (it would change the shared quantizer) and the
packed INT4 GEMM kernels.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from .model_utils import block_linears

GROUP = 128
FP16_MIN_NORMAL = 6.104e-05


# ----------------------------------------------------------------------------- quantizer
def quantize_groups(W: torch.Tensor, b: int, group: int = GROUP):
    """Return (codes uint8 [out,in], zero uint8 [out,G], scale fp16 [out,G], dequantized fp32)."""
    out_f, in_f = W.shape
    assert in_f % group == 0, f"in_features {in_f} not a multiple of {group}"
    qmax = 2 ** b - 1
    Wg = W.float().reshape(out_f, in_f // group, group)
    wmin = Wg.amin(-1)
    wmax = Wg.amax(-1)
    scale = ((wmax - wmin) / qmax).clamp(min=FP16_MIN_NORMAL).half()
    s = scale.float()
    zero = torch.round(-wmin / s).clamp(0, qmax)
    q = torch.clamp(torch.round(Wg / s.unsqueeze(-1)) + zero.unsqueeze(-1), 0, qmax)
    deq = (s.unsqueeze(-1) * (q - zero.unsqueeze(-1))).reshape(out_f, in_f)
    return q.to(torch.uint8).reshape(out_f, in_f), zero.to(torch.uint8), scale, deq


def pack_bits(values: torch.Tensor, b: int) -> torch.Tensor:
    """Pack non-negative integers < 2^b into a little-endian bit stream of bytes (uint8)."""
    v = values.reshape(-1).to(torch.int32)
    n = v.numel()
    bits = ((v.unsqueeze(1) >> torch.arange(b, device=v.device, dtype=torch.int32)) & 1).to(torch.uint8)
    bits = bits.reshape(-1)
    pad = (-bits.numel()) % 8
    if pad:
        bits = torch.cat([bits, torch.zeros(pad, dtype=torch.uint8, device=bits.device)])
    weights = (2 ** torch.arange(8, device=v.device, dtype=torch.int32)).to(torch.uint8)
    packed = (bits.reshape(-1, 8).to(torch.int32) * weights.to(torch.int32)).sum(1).to(torch.uint8)
    assert packed.numel() == math.ceil(n * b / 8)
    return packed


def unpack_bits(packed: torch.Tensor, b: int, n: int) -> torch.Tensor:
    bits = ((packed.to(torch.int32).unsqueeze(1) >> torch.arange(8, device=packed.device,
                                                                   dtype=torch.int32)) & 1).reshape(-1)
    bits = bits[: n * b].reshape(n, b)
    return (bits * (2 ** torch.arange(b, device=packed.device, dtype=torch.int32))).sum(1)


def packed_bytes_formula(out_f: int, in_f: int, b: int, group: int = GROUP) -> dict:
    n = out_f * in_f
    G = n // group
    return {"codes": math.ceil(n * b / 8), "zeros": math.ceil(G * b / 8), "scales": 2 * G}


@torch.no_grad()
def quantize_linear_(m: torch.nn.Linear, b: int, group: int = GROUP, pack: bool = True) -> dict:
    """Replace m.weight by its b-bit reconstruction; return packed byte counts (measured)."""
    q, z, s, deq = quantize_groups(m.weight, b, group)
    m.weight.copy_(deq.to(m.weight.dtype))
    if pack:
        sizes = {"codes": pack_bits(q, b).numel(), "zeros": pack_bits(z, b).numel(),
                 "scales": s.numel() * s.element_size()}
        assert sizes == packed_bytes_formula(*m.weight.shape, b, group), "packed size != formula"
    else:
        sizes = packed_bytes_formula(*m.weight.shape, b, group)
    sizes["total"] = sizes["codes"] + sizes["zeros"] + sizes["scales"]
    return sizes


# ----------------------------------------------------------------------------- AWQ
AWQ_GROUPS = {"qkv": ["q_proj", "k_proj", "v_proj"], "gate_up": ["gate_proj", "up_proj"],
              "down": ["down_proj"], "o": ["o_proj"]}
ALPHAS = [round(0.1 * i, 1) for i in range(11)]


def o_foldable(layer) -> bool:
    """o_proj's input scale folds into v_proj only if every o_proj input channel maps 1:1 to a v channel."""
    return layer.self_attn.v_proj.weight.shape[0] == layer.self_attn.o_proj.weight.shape[1]


def awq_scale(mean_abs: torch.Tensor, alpha: float) -> torch.Tensor:
    s = mean_abs.float().pow(alpha).clamp(min=1e-4)
    return s / (s.max() * s.min()).sqrt()


@torch.no_grad()
def awq_search_group(X: torch.Tensor, weights: list[torch.Tensor], mean_abs: torch.Tensor, bits: list[int],
                     alphas=ALPHAS, chunk: int = 8192) -> dict:
    """Grid-search alpha for one linear group at every bit width in `bits` (one pass over X)."""
    Wcat = torch.cat([w for w in weights], 0)                 # [sum_out, in]
    ref_chunks = [X[i:i + chunk] for i in range(0, X.shape[0], chunk)]
    refs = [F.linear(x, Wcat) for x in ref_chunks]
    den = sum(r.float().pow(2).sum().item() for r in refs)
    import time

    from common.timing import sync

    res = {b: {"loss": [], "search_s": 0.0} for b in bits}
    for a in alphas:
        s = awq_scale(mean_abs, a)
        for b in bits:
            sync(); t0 = time.perf_counter()
            _, _, _, deq = quantize_groups(Wcat.float() * s.unsqueeze(0), b)
            Wq = (deq / s.unsqueeze(0)).to(X.dtype)
            num = 0.0
            for x, r in zip(ref_chunks, refs):
                num += (F.linear(x, Wq) - r).float().pow(2).sum().item()
            res[b]["loss"].append(num / max(den, 1e-30))
            sync(); res[b]["search_s"] += time.perf_counter() - t0
    for b in bits:
        k = min(range(len(alphas)), key=lambda i: res[b]["loss"][i])
        res[b]["alpha"] = alphas[k]
        res[b]["scale"] = awq_scale(mean_abs, alphas[k]).cpu()
        res[b]["rel_err_best"] = res[b]["loss"][k]
        res[b]["rel_err_alpha0"] = res[b]["loss"][0]        # alpha=0 == plain Q1 quantizer
    return res


def _apply_inv_scale(mod, args):
    return (args[0] * mod.awq_inv_scale.to(args[0].dtype),) + tuple(args[1:])


@torch.no_grad()
def apply_awq_scales_(layer, scales: dict[str, torch.Tensor]) -> dict:
    """Fold per-channel scales into the block (function-preserving before quantization).

    Returns {'explicit_scale_bytes': ...} for scales that could not be folded (o_proj under GQA),
    which are applied by a forward pre-hook and serialized in FP16.
    """
    at, mlp = layer.self_attn, layer.mlp
    dev = at.q_proj.weight.device

    def colmul(m, s):
        m.weight.copy_((m.weight.float() * s.to(dev).unsqueeze(0)).to(m.weight.dtype))

    s = scales["qkv"].to(dev)
    layer.input_layernorm.weight.copy_((layer.input_layernorm.weight.float() / s).to(layer.input_layernorm.weight.dtype))
    for p in ("q_proj", "k_proj", "v_proj"):
        colmul(getattr(at, p), s)
    s = scales["gate_up"].to(dev)
    ln = layer.post_attention_layernorm
    ln.weight.copy_((ln.weight.float() / s).to(ln.weight.dtype))
    colmul(mlp.gate_proj, s)
    colmul(mlp.up_proj, s)
    s = scales["down"].to(dev)
    up = mlp.up_proj
    up.weight.copy_((up.weight.float() / s.unsqueeze(1)).to(up.weight.dtype))
    if up.bias is not None:
        up.bias.copy_((up.bias.float() / s).to(up.bias.dtype))
    colmul(mlp.down_proj, s)
    s = scales["o"].to(dev)
    explicit = 0
    if o_foldable(layer):
        v = at.v_proj
        v.weight.copy_((v.weight.float() / s.unsqueeze(1)).to(v.weight.dtype))
        if v.bias is not None:
            v.bias.copy_((v.bias.float() / s).to(v.bias.dtype))
        colmul(at.o_proj, s)
    else:
        inv = (1.0 / s).half()                  # serialized FP16 compensation vector
        colmul(at.o_proj, 1.0 / inv.float())    # use the stored value so the pair is exactly inverse
        at.o_proj.register_buffer("awq_inv_scale", inv, persistent=False)
        at.o_proj.register_forward_pre_hook(_apply_inv_scale)
        explicit = inv.numel() * 2
    return {"explicit_scale_bytes": explicit}


@torch.no_grad()
def quantize_block_(layer, b: int | dict[str, int], pack: bool = True) -> dict:
    out = {}
    for p, m in block_linears(layer).items():
        bb = b[p] if isinstance(b, dict) else b
        out[p] = {"bits": bb, **quantize_linear_(m, bb, pack=pack)}
    return out


def block_packed_bytes(layer, b: int) -> int:
    return sum(packed_bytes_formula(*m.weight.shape, b)["codes"] + packed_bytes_formula(*m.weight.shape, b)["zeros"]
               + packed_bytes_formula(*m.weight.shape, b)["scales"] for m in block_linears(layer).values())
