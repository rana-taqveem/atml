"""Paired bootstrap confidence intervals (resampling units are examples, windows or prompts)."""
from __future__ import annotations

import numpy as np

from .utils import SEED


def paired_bootstrap_mean(a, b, n: int = 10000, seed: int = SEED, alpha: float = 0.05) -> dict:
    """CI for mean(a - b) with paired resampling of units (e.g. HellaSwag examples, prompts)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    assert a.shape == b.shape
    d = a - b
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n, len(d)))
    boots = d[idx].mean(1)
    lo, hi = np.quantile(boots, [alpha / 2, 1 - alpha / 2])
    return {"diff": float(d.mean()), "lo": float(lo), "hi": float(hi), "n_units": len(d),
            "n_resamples": n, "p_le_0": float((boots <= 0).mean())}


def bootstrap_mean(a, n: int = 10000, seed: int = SEED, alpha: float = 0.05) -> dict:
    a = np.asarray(a, float)
    rng = np.random.default_rng(seed)
    boots = a[rng.integers(0, len(a), size=(n, len(a)))].mean(1)
    lo, hi = np.quantile(boots, [alpha / 2, 1 - alpha / 2])
    return {"mean": float(a.mean()), "lo": float(lo), "hi": float(hi), "n_units": len(a), "n_resamples": n}


def paired_bootstrap_ppl(nll_a, ntok_a, nll_b, ntok_b, n: int = 10000, seed: int = SEED,
                         alpha: float = 0.05) -> dict:
    """CI for PPL(a) - PPL(b): resample whole evaluation windows, pool token NLL, then exp.

    nll_* are per-window *summed* NLLs, ntok_* per-window scored-token counts (identical windows).
    """
    nll_a, nll_b = np.asarray(nll_a, float), np.asarray(nll_b, float)
    ntok_a, ntok_b = np.asarray(ntok_a, float), np.asarray(ntok_b, float)
    assert np.array_equal(ntok_a, ntok_b), "both models must be scored on the same windows"
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(nll_a), size=(n, len(nll_a)))
    tok = ntok_a[idx].sum(1)
    ppl_a = np.exp(nll_a[idx].sum(1) / tok)
    ppl_b = np.exp(nll_b[idx].sum(1) / tok)
    d = ppl_a - ppl_b
    lo, hi = np.quantile(d, [alpha / 2, 1 - alpha / 2])
    point = float(np.exp(nll_a.sum() / ntok_a.sum()) - np.exp(nll_b.sum() / ntok_b.sum()))
    dn = (nll_a[idx].sum(1) - nll_b[idx].sum(1)) / tok
    nlo, nhi = np.quantile(dn, [alpha / 2, 1 - alpha / 2])
    return {"diff_ppl": point, "lo": float(lo), "hi": float(hi),
            "diff_mean_nll": float((nll_a.sum() - nll_b.sum()) / ntok_a.sum()),
            "nll_lo": float(nlo), "nll_hi": float(nhi), "n_windows": len(nll_a), "n_resamples": n}
