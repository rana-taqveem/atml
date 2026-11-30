"""Eligible-projection enumeration and storage accounting for Task 1.

Eligible: q,k,v,o,gate,up,down_proj in every decoder block. Embeddings, norms, biases and the
LM head stay uncompressed; tied parameters (Qwen2.5-1.5B ties lm_head to embed_tokens) are
counted once.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn

PROJ = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
PARENT = {"q_proj": "self_attn", "k_proj": "self_attn", "v_proj": "self_attn", "o_proj": "self_attn",
          "gate_proj": "mlp", "up_proj": "mlp", "down_proj": "mlp"}


def blocks(model) -> nn.ModuleList:
    return model.model.layers


def block_linears(layer) -> dict[str, nn.Linear]:
    return {p: getattr(getattr(layer, PARENT[p]), p) for p in PROJ}


def eligible(model) -> list[tuple[int, str, nn.Linear]]:
    out = []
    for i, layer in enumerate(blocks(model)):
        for p, m in block_linears(layer).items():
            out.append((i, p, m))
    return out


def n_eligible(model) -> int:
    return sum(m.weight.numel() for _, _, m in eligible(model))


def unique_params(model) -> dict[str, torch.nn.Parameter]:
    """name -> parameter with tied parameters listed once (first name wins)."""
    seen, out = set(), {}
    for n, p in model.named_parameters(remove_duplicate=False):
        if id(p) in seen:
            continue
        seen.add(id(p))
        out[n] = p
    return out


def ties(model) -> dict:
    emb = model.get_input_embeddings().weight
    head = model.get_output_embeddings().weight
    return {"tie_word_embeddings": bool(getattr(model.config, "tie_word_embeddings", False)),
            "lm_head_shares_embedding_storage": emb.data_ptr() == head.data_ptr()}


def non_eligible_bytes(model) -> int:
    """FP16 bytes of every unique parameter that is not an eligible weight matrix."""
    elig = {id(m.weight) for _, _, m in eligible(model)}
    return sum(p.numel() * 2 for p in unique_params(model).values() if id(p) not in elig)


def nonzeros(model) -> dict:
    tot = nz = 0
    per = []
    for i, p, m in eligible(model):
        n = m.weight.numel()
        z = int((m.weight != 0).sum().item())
        tot += n
        nz += z
        per.append({"block": i, "proj": p, "numel": n, "nonzero": z, "sparsity": 1 - z / n})
    return {"eligible": tot, "nonzero": nz, "sparsity": 1 - nz / tot, "per_matrix": per}


def sparse_format_bytes(numel: int, nnz: int) -> int:
    """Specified unstructured 16-bit sparse format: 1 mask bit per weight + 16 bits per nonzero."""
    return math.ceil(numel / 8) + 2 * nnz


def storage_dense(model) -> dict:
    e = n_eligible(model) * 2
    ne = non_eligible_bytes(model)
    return {"format": "dense FP16", "eligible_bytes": e, "non_eligible_bytes": ne, "total_bytes": e + ne,
            "bits_per_eligible_weight": 16.0}


def storage_sparse(model) -> dict:
    nz = nonzeros(model)
    e = sum(sparse_format_bytes(r["numel"], r["nonzero"]) for r in nz["per_matrix"])
    ne = non_eligible_bytes(model)
    return {"format": "bitmask + FP16 nonzeros (1 mask bit/weight, 16 bits/nonzero, byte-padded per matrix)",
            "eligible_bytes": e, "non_eligible_bytes": ne, "total_bytes": e + ne,
            "bits_per_eligible_weight": 8 * e / nz["eligible"], "nonzero": nz["nonzero"],
            "eligible": nz["eligible"], "sparsity": nz["sparsity"]}
