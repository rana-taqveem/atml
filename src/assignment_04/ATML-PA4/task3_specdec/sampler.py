"""Exact speculative sampling (Leviathan et al., 2023), batch 1.

All probability logic is in `speculative_round`; `spec_generate` handles proposals, the single
target verification pass, cache rollback/advancement, variable proposal length near the cap, EOS
and the bonus token. Both run unchanged on the toy Markov LM (chi-square test) and on HF models.

Cache invariant: each LM's cache holds every committed token except the "pending" ones, which are
fed at the start of the next round (target: [y]; draft: [y] or [x_gamma, y]), so no extra forward
pass is spent on the bonus/residual token.
Per round with proposal length g = min(gamma, remaining - 1):
  draft:  g forward passes (pending + x_1..x_{g-1}) giving q_1..q_g;
  target: one forward pass on pending + x_1..x_g giving p_1..p_{g+1};
  accept x_i while u_i < p_i(x_i)/q_i(x_i); on the first rejection sample y ~ norm(max(0, p_i - q_i));
  if all g are accepted, sample the bonus y ~ p_{g+1}; an accepted EOS ends the sequence.
"""
from __future__ import annotations

import torch

from common.timing import Stopwatch

from .common3 import probs_of, sample


def speculative_round(prows: torch.Tensor, qrows: list[torch.Tensor], xs: list[int], gen: torch.Generator,
                      eos: set[int], broken: bool = False) -> dict:
    """prows [g+1, V] target probs, qrows g draft prob rows, xs g proposals.

    Returns k accepted proposals, the extra token y (residual or bonus; None if an accepted EOS ended
    the sequence), examined proposals and whether the sequence ended. `broken=True` is the negative
    control that samples rejections from p instead of the positive residual.
    """
    g = len(xs)
    for i, x in enumerate(xs):
        u = torch.rand((), generator=gen, device=prows.device)
        if u * qrows[i][x] < prows[i, x]:              # u < p/q without division
            if x in eos:
                return {"k": i + 1, "y": None, "examined": i + 1, "end": True, "bonus": False}
            continue
        res = prows[i] if broken else torch.clamp(prows[i] - qrows[i], min=0)
        if float(res.sum()) <= 0:                     # p == q exactly (measure zero)
            res = prows[i]
        y = sample(res / res.sum(), gen)
        return {"k": i, "y": y, "examined": i + 1, "end": y in eos, "bonus": False}
    y = sample(prows[g], gen)
    return {"k": g, "y": y, "examined": g, "end": y in eos, "bonus": True}


@torch.no_grad()
def spec_generate(target, draft, prompt: list[int], gamma: int, max_new: int, eos: set[int],
                  gen: torch.Generator, sw: Stopwatch | None = None, broken: bool = False,
                  record_p: bool = False, temperature: float = 1.0) -> dict:
    sw = sw or Stopwatch(enabled=False)
    with sw.phase("prefill"):
        target.reset()
        draft.reset()
        if len(prompt) > 1:
            target.feed(prompt[:-1])
            draft.feed(prompt[:-1])
    pend_t, pend_d = [prompt[-1]], [prompt[-1]]
    out: list[int] = []
    st = {"rounds": 0, "proposed": 0, "examined": 0, "accepted": 0, "target_passes": 0, "draft_passes": 0,
          "bonus": 0, "short_rounds": 0, "accepted_per_round": [], "eos": False, "truncated": False}
    used_p = []
    while len(out) < max_new:
        r = max_new - len(out)
        g = min(gamma, r - 1)
        st["short_rounds"] += int(g < gamma)
        xs, qs = [], []
        with sw.phase("draft"):
            if g > 0:
                ql = draft.feed(pend_d)[-1]
                st["draft_passes"] += 1
                for i in range(g):
                    q = probs_of(ql, temperature)
                    x = sample(q, gen)
                    xs.append(x)
                    qs.append(q)
                    if i < g - 1:
                        ql = draft.feed([x])[-1]
                        st["draft_passes"] += 1
        with sw.phase("verify"):
            pl = target.feed(pend_t + xs)
            st["target_passes"] += 1
            prows = probs_of(pl[len(pend_t) - 1:], temperature)
        with sw.phase("sample"):
            res = speculative_round(prows, qs, xs, gen, eos, broken)
        k, y = res["k"], res["y"]
        commit = xs[:k] + ([y] if y is not None else [])
        if record_p:
            used_p.extend(prows[: len(commit)].cpu())
        st["rounds"] += 1
        st["proposed"] += g
        st["examined"] += res["examined"]
        st["accepted"] += k
        st["bonus"] += int(res["bonus"])
        st["accepted_per_round"].append(k)
        out.extend(commit)
        if res["end"]:
            st["eos"] = True
            break
        with sw.phase("rollback"):
            target.crop(target.n - (g - k))           # keep pending + accepted proposals
            if g > 0:
                if k <= g - 1:
                    draft.crop(draft.n - (g - 1 - k))
                    pend_d = [y]
                else:
                    pend_d = [xs[-1], y]
            else:
                pend_d = pend_d + [y]
            pend_t = [y]
    st["truncated"] = (not st["eos"]) and len(out) >= max_new
    st["tokens"] = out
    st["n_tokens"] = len(out)
    st["mean_accepted_prefix"] = st["accepted"] / max(st["rounds"], 1)
    st["target_passes_per_token"] = st["target_passes"] / max(len(out), 1)
    if record_p:
        st["p_rows"] = used_p
    return st


@torch.no_grad()
def target_generate(target, prompt: list[int], max_new: int, eos: set[int], gen: torch.Generator,
                    sw: Stopwatch | None = None, temperature: float = 1.0) -> dict:
    """Target-only ancestral sampling with the same cache wrapper (the matched baseline)."""
    sw = sw or Stopwatch(enabled=False)
    with sw.phase("prefill"):
        target.reset()
        logits = target.feed(prompt)[-1]
    out = []
    with sw.phase("decode"):
        while True:
            t = sample(probs_of(logits, temperature), gen)
            out.append(t)
            if t in eos or len(out) >= max_new:
                break
            logits = target.feed([t])[-1]
    return {"tokens": out, "n_tokens": len(out), "eos": out[-1] in eos, "target_passes": len(out),
            "truncated": out[-1] not in eos and len(out) >= max_new}


# ----------------------------------------------------------------------------- toy Markov LM
class MarkovLM:
    """Order-1 Markov 'language model' with the HFLM feed/crop interface (CPU, for exactness tests).

    Token `start` (= V-1) is a context-only start symbol with zero generation probability.
    """

    def __init__(self, init: torch.Tensor, trans: torch.Tensor):
        V = init.numel() + 1
        self.start = V - 1
        self.rows = torch.zeros(V, V, dtype=torch.float64)
        self.rows[self.start, :-1] = init
        self.rows[:-1, :-1] = trans
        self.logits = torch.log(self.rows.clamp(min=1e-300))
        self.reset()

    def reset(self):
        self.seq: list[int] = []
        self.n = 0

    def feed(self, toks: list[int]) -> torch.Tensor:
        self.seq.extend(toks)
        self.n = len(self.seq)
        return self.logits[torch.tensor(toks)]

    def crop(self, n: int):
        self.seq = self.seq[:n]
        self.n = n


def markov_joint(init, trans, length: int = 3) -> dict[tuple, float]:
    import itertools

    V = init.numel()
    out = {}
    for s in itertools.product(range(V), repeat=length):
        p = init[s[0]].item()
        for a, b in zip(s[:-1], s[1:]):
            p *= trans[a, b].item()
        out[s] = p
    return out
