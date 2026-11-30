"""Unstructured per-output-row pruning (magnitude, Wanda) and the 2:4 structured diagnostic."""
from __future__ import annotations

import math

import torch

from .calib import InputStats
from .model_utils import block_linears


def scores(weight: torch.Tensor, method: str, xnorm: torch.Tensor | None = None) -> torch.Tensor:
    w = weight.detach().float().abs()
    if method == "magnitude":
        return w
    if method == "wanda":
        return w * xnorm.float().unsqueeze(0)
    raise ValueError(method)


def row_counts(n_rows: int, n_cols: int, n_zero: int) -> torch.Tensor:
    """Spread `n_zero` removals over rows as evenly as possible (k or k+1 per row)."""
    k, extra = divmod(int(n_zero), n_rows)
    c = torch.full((n_rows,), k, dtype=torch.long)
    c[:extra] += 1
    assert int(c.max()) <= n_cols
    return c


def row_mask(score: torch.Tensor, counts: torch.Tensor) -> torch.Tensor:
    """Boolean mask (True = pruned) removing the `counts[r]` lowest scores of each row r."""
    order = torch.argsort(score, dim=1)                          # ascending
    ranks = torch.empty_like(order)
    ar = torch.arange(score.shape[1], device=score.device).expand_as(order)
    ranks.scatter_(1, order, ar)
    return ranks < counts.to(score.device).unsqueeze(1)


def nm_mask(score: torch.Tensor, n: int = 2, m: int = 4) -> torch.Tensor:
    """N:M mask over groups of m contiguous input channels: prune the (m - n) lowest scores."""
    rows, cols = score.shape
    assert cols % m == 0
    g = score.reshape(rows, cols // m, m)
    idx = torch.argsort(g, dim=-1)[..., : m - n]
    mask = torch.zeros_like(g, dtype=torch.bool)
    mask.scatter_(-1, idx, True)
    return mask.reshape(rows, cols)


@torch.no_grad()
def prune_block(layer, stats: InputStats | None, method: str, sparsity: dict[str, float] | float,
                zero_counts: dict[str, int] | None = None, structure: str = "unstructured",
                keep_scores: bool = False) -> dict:
    """Prune every eligible linear of one block in place.

    sparsity: a float (uniform) or per-projection dict; zero_counts (exact integers) overrides it.
    Returns per-projection info (zeros, magnitude/Wanda mask overlap, score summaries).
    """
    info = {}
    for p, m in block_linears(layer).items():
        W = m.weight
        xnorm = stats.norms(p) if stats is not None and method == "wanda" else None
        sc = scores(W, method, xnorm)
        rows, cols = W.shape
        if structure == "2:4":
            mask = nm_mask(sc, 2, 4)
        else:
            if zero_counts is not None:
                nz = int(zero_counts[p])
            else:
                s = sparsity[p] if isinstance(sparsity, dict) else sparsity
                nz = int(round(s * cols)) * rows      # uniform: same count in every row
            mask = row_mask(sc, row_counts(rows, cols, nz))
        rec = {"zeros": int(mask.sum().item()), "numel": W.numel()}
        if method == "wanda":
            # how different is the Wanda selection from magnitude selection on the same weights?
            mag = row_mask(W.detach().float().abs(), mask.sum(1)) if structure != "2:4" else \
                nm_mask(W.detach().float().abs(), 2, 4)
            inter = (mag & mask).sum().item()
            rec["mag_wanda_overlap"] = inter / max(rec["zeros"], 1)
            if keep_scores:
                q = torch.tensor([0.01, 0.1, 0.5, 0.9, 0.99, 0.999], device=sc.device)
                flat = sc.flatten()
                samp = flat[torch.randint(0, flat.numel(), (min(flat.numel(), 2_000_000),),
                                          generator=torch.Generator(device="cpu").manual_seed(6304)).to(sc.device)]
                rec["score_quantiles"] = torch.quantile(samp, q).tolist()
                wa = W.detach().float().abs().flatten()[torch.randint(0, W.numel(), (min(W.numel(), 2_000_000),),
                                                                       generator=torch.Generator(device="cpu").manual_seed(6304)).to(sc.device)]
                rec["absw_quantiles"] = torch.quantile(wa, q).tolist()
                rec["xnorm_quantiles"] = torch.quantile(xnorm.float(), q).tolist()
                rec["pruned_score_max"] = float(sc[mask].max().item()) if rec["zeros"] else 0.0
                rec["kept_score_min"] = float(sc[~mask].min().item()) if rec["zeros"] < W.numel() else 0.0
        W.masked_fill_(mask, 0)
        info[p] = rec
    return info


def outlier_ratio(layer, stats: InputStats, M: float = 5.0) -> float:
    """OWL layerwise outlier distribution: share of Wanda scores larger than M x the layer mean."""
    tot = big = 0
    s_all = []
    for p, m in block_linears(layer).items():
        sc = scores(m.weight, "wanda", stats.norms(p))
        s_all.append((sc.sum().item(), sc.numel()))
    mean = sum(a for a, _ in s_all) / sum(b for _, b in s_all)
    for p, m in block_linears(layer).items():
        sc = scores(m.weight, "wanda", stats.norms(p))
        big += (sc > M * mean).sum().item()
        tot += sc.numel()
    return big / tot


def uniform_zero_counts(layer, sparsity: float) -> dict[str, int]:
    return {p: int(round(sparsity * m.weight.shape[1])) * m.weight.shape[0]
            for p, m in block_linears(layer).items()}


def check_exact(zeros: int, eligible: int, target: float) -> dict:
    want = round(target * eligible)
    return {"target_sparsity": target, "target_zeros": want, "achieved_zeros": zeros,
            "achieved_sparsity": zeros / eligible, "abs_diff_weights": abs(zeros - want),
            "ok": abs(zeros - want) <= 1 or math.isclose(zeros / eligible, target, abs_tol=1e-9)}
