"""Allocation rules turning per-block sensitivities into constrained resource assignments.

P3 (sparsity): s_l = clip(s_bar - lam * z_l + c, s_min, s_max), z = standardized sensitivity (more
sensitive -> less pruning), c found by bisection so that sum_l n_l s_l = s_bar * N; then
largest-remainder integerization at projection level so the eligible zero count is exactly
round(s_bar * N); each projection spreads its zeros evenly over output rows (k or k+1 per row).

Q3 (bits): exact multiple-choice knapsack over blocks: minimize sum_l D_l(b_l) subject to
sum_l bytes_l(b_l) <= budget, b_l in {2,3,4,8}. The dynamic program runs in units of the greatest
common divisor of all byte costs, so it is exact in bytes: an allocation is feasible in the DP if and
only if it fits the budget in exact bytes. (The first version rounded every cost up to whole KiB;
block costs are not KiB multiples, so the uniform allocation that meets the budget exactly was
wrongly treated as infeasible and one block was always forced down a bit width.)
"""
from __future__ import annotations

import math

import numpy as np


# ----------------------------------------------------------------------------- P3
def standardize(x) -> np.ndarray:
    x = np.asarray(x, float)
    sd = x.std()
    return (x - x.mean()) / sd if sd > 0 else np.zeros_like(x)


def block_sparsities(sens, n_per_block, target: float, lam: float, s_min=0.10, s_max=0.85) -> np.ndarray:
    """Continuous per-block sparsities meeting the global target (before integer rounding)."""
    z = standardize(sens)
    n = np.asarray(n_per_block, float)
    N = n.sum()

    def total(c):
        return (np.clip(target - lam * z + c, s_min, s_max) * n).sum() / N

    lo, hi = -2.0, 2.0
    assert total(lo) <= target <= total(hi), "target unreachable within [s_min, s_max]"
    for _ in range(200):
        mid = (lo + hi) / 2
        if total(mid) < target:
            lo = mid
        else:
            hi = mid
    return np.clip(target - lam * z + (lo + hi) / 2, s_min, s_max)


def integer_zero_counts(s_block, proj_shapes: list[dict[str, tuple[int, int]]], target: float,
                        s_min=0.10, s_max=0.85) -> list[dict[str, int]]:
    """Largest-remainder rounding of s_l * numel_p to integers whose sum is round(target * N)."""
    items = []
    for i, shapes in enumerate(proj_shapes):
        for p, (o, k) in shapes.items():
            items.append((i, p, o * k, s_block[i] * o * k))
    N = sum(it[2] for it in items)
    Z = round(target * N)
    floors = [math.floor(it[3]) for it in items]
    rem = Z - sum(floors)
    order = sorted(range(len(items)), key=lambda j: -(items[j][3] - floors[j]))
    for j in order[:rem]:
        floors[j] += 1
    out = [dict() for _ in proj_shapes]
    for (i, p, n, _), f in zip(items, floors):
        out[i][p] = int(f)
    assert sum(floors) == Z
    return out


# ----------------------------------------------------------------------------- Q3
def knapsack(costs: np.ndarray, values: np.ndarray, budget: int, unit: int | None = None):
    """costs/values: [n_units, n_choices]. Returns choice index per unit (min total value).

    unit=None (default) uses the gcd of the integer byte costs, which makes the DP exact. An explicit
    unit rounds costs up (always feasible, but may exclude allocations that fit exactly).
    """
    n, m = costs.shape
    ic = np.asarray(costs).astype(np.int64)
    if unit is None:
        assert np.array_equal(ic, np.asarray(costs)), "exact knapsack needs integer byte costs"
        unit = math.gcd(*ic.flatten().tolist())
    c = -(-ic // unit)                      # ceil; exact when unit divides every cost
    cap = int(budget // unit)
    assert cap <= 50_000_000, f"knapsack table too large (cap={cap}); pass a coarser unit"
    INF = np.inf
    dp = np.full(cap + 1, INF)
    dp[0] = 0.0
    choice = np.zeros((n, cap + 1), dtype=np.int8)
    for u in range(n):
        new = np.full(cap + 1, INF)
        for j in range(m):
            cj = c[u, j]
            if cj > cap:
                continue
            cand = np.full(cap + 1, INF)
            cand[cj:] = dp[: cap + 1 - cj] + values[u, j]
            better = cand < new
            new[better] = cand[better]
            choice[u, better] = j
        dp = new
    best = int(np.argmin(dp))
    if not np.isfinite(dp[best]):
        raise ValueError("no feasible allocation")
    sel = np.zeros(n, dtype=int)
    w = best
    for u in range(n - 1, -1, -1):
        j = int(choice[u, w])
        sel[u] = j
        w -= c[u, j]
    assert w == 0
    exact = int(costs[np.arange(n), sel].sum())
    assert exact <= budget, (exact, budget)
    return sel, {"objective": float(values[np.arange(n), sel].sum()), "bytes": exact, "budget": int(budget),
                 "dp_unit_bytes": int(unit)}
