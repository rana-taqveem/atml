"""Task 3 Step 1: sampler validation job.

* chi-square: 100,000 fixed-seed length-3 sequences from a 3-symbol Markov target/draft pair, for the
  exact sampler (gamma 4 and 2) and the broken negative control (rejection -> sample from p);
* EOS-aware chi-square (symbol 2 = EOS, sequences end at EOS or length 3);
* unit tests: bonus path (draft == target), variable proposal lengths, final-token truncation, EOS;
* real models (GPU): split-prefill equivalence and cache-position consistency (every probability row
  used by the sampler equals the full-forward row at that position).
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import torch
from scipy.stats import chisquare

from common.jobs import Job
from common.utils import load_config, write_json

from .sampler import MarkovLM, markov_joint, spec_generate

INIT_T = torch.tensor([0.5, 0.3, 0.2], dtype=torch.float64)
TRANS_T = torch.tensor([[0.6, 0.3, 0.1], [0.2, 0.5, 0.3], [0.25, 0.25, 0.5]], dtype=torch.float64)
INIT_D = torch.tensor([0.2, 0.3, 0.5], dtype=torch.float64)
TRANS_D = torch.tensor([[0.2, 0.3, 0.5], [0.6, 0.2, 0.2], [0.1, 0.7, 0.2]], dtype=torch.float64)


def run_chi2(gamma: int, n: int, broken: bool, seed: int, eos: set[int] | None = None, length: int = 3) -> dict:
    tgt, drf = MarkovLM(INIT_T, TRANS_T), MarkovLM(INIT_D, TRANS_D)
    gen = torch.Generator().manual_seed(seed)
    counts: dict[tuple, int] = {}
    t0 = time.time()
    for _ in range(n):
        s = tuple(spec_generate(tgt, drf, [tgt.start], gamma, length, eos or set(), gen, broken=broken)["tokens"])
        counts[s] = counts.get(s, 0) + 1
    if eos:
        joint = eos_joint(INIT_T, TRANS_T, eos, length)
    else:
        joint = markov_joint(INIT_T, TRANS_T, length)
    keys = sorted(joint)
    obs = np.array([counts.get(k, 0) for k in keys], float)
    exp = np.array([joint[k] * n for k in keys])
    assert sum(counts.values()) == n and set(counts) <= set(keys), "sampler produced an impossible sequence"
    stat, p = chisquare(obs, exp)
    return {"gamma": gamma, "n": n, "broken": broken, "seed": seed, "chi2": float(stat), "dof": len(keys) - 1,
            "p_value": float(p), "min_expected": float(exp.min()), "seconds": time.time() - t0,
            "table": [{"seq": list(k), "target_prob": joint[k], "empirical": counts.get(k, 0) / n} for k in keys]}


def eos_joint(init, trans, eos: set[int], length: int) -> dict[tuple, float]:
    out = {}

    def rec(seq, p):
        if seq and (seq[-1] in eos or len(seq) == length):
            out[tuple(seq)] = out.get(tuple(seq), 0) + p
            return
        row = init if not seq else trans[seq[-1]]
        for t in range(len(row)):
            rec(seq + [t], p * row[t].item())

    rec([], 1.0)
    return out


def unit_tests() -> dict:
    res = {}
    gen = torch.Generator().manual_seed(1)
    same_t, same_d = MarkovLM(INIT_T, TRANS_T), MarkovLM(INIT_T, TRANS_T)
    st = spec_generate(same_t, same_d, [same_t.start], 4, 23, set(), gen)
    res["bonus_all_accepted"] = st["accepted"] == st["proposed"]
    res["bonus_every_round"] = st["bonus"] == st["rounds"]
    res["truncation_exact_length"] = st["n_tokens"] == 23
    res["short_rounds_used"] = st["short_rounds"] > 0
    for g in (1, 2, 3, 5, 8):
        t, d = MarkovLM(INIT_T, TRANS_T), MarkovLM(INIT_D, TRANS_D)
        s = spec_generate(t, d, [t.start], g, 17, set(), gen)
        res[f"gamma{g}_length"] = s["n_tokens"] == 17
        full = [t.start] + s["tokens"]
        # rollback/advancement: target cache = committed sequence minus the pending token;
        # draft cache = committed prefix missing 1 or 2 pending tokens
        res[f"gamma{g}_target_cache_content"] = t.seq == full[:-1]
        res[f"gamma{g}_draft_cache_content"] = d.seq == full[:len(d.seq)] and len(full) - len(d.seq) in (1, 2)
    t, d = MarkovLM(INIT_T, TRANS_T), MarkovLM(INIT_D, TRANS_D)
    ok = True
    for _ in range(300):
        s = spec_generate(t, d, [t.start], 4, 12, {2}, gen)
        toks = s["tokens"]
        if 2 in toks:
            ok &= toks.index(2) == len(toks) - 1 and s["eos"]
        else:
            ok &= len(toks) == 12 and s["truncated"]
    res["eos_stops_and_truncates"] = ok
    res["all_pass"] = all(v for v in res.values() if isinstance(v, bool))
    return res


@torch.no_grad()
def real_model_checks(cfg, n_prompts: int = 3) -> dict:
    from common.models import load_model, load_tokenizer

    from .common3 import DRAFT, TARGET, HFLM, chat_ids, eos_ids, test_prompts

    tok = load_tokenizer(TARGET)
    dtok = load_tokenizer(DRAFT)
    tgt_m, drf_m = load_model(TARGET), load_model(DRAFT)
    dev = next(tgt_m.parameters()).device
    out = {"vocab_target": tgt_m.config.vocab_size, "vocab_draft": drf_m.config.vocab_size}
    prompts = test_prompts()[:n_prompts] + test_prompts()[60:60 + n_prompts]
    out["tokenizer_agree"] = all(tok.encode(p["text"]) == dtok.encode(p["text"]) for p in prompts)
    out["chat_template_agree"] = all(chat_ids(tok, p["text"]) == chat_ids(dtok, p["text"]) for p in prompts)
    T, D = HFLM(tgt_m), HFLM(drf_m)
    eos = eos_ids(tok)
    rows = []
    for j, p in enumerate(prompts):
        ids = chat_ids(tok, p["text"])
        full = tgt_m(input_ids=torch.tensor(ids, device=dev).unsqueeze(0)).logits[0].float()
        T.reset()
        a = T.feed(ids[:-1])
        b = T.feed(ids[-1:])
        split = torch.cat([a, b], 0)
        rec = {"id": p["id"], "split_prefill_max_abs": (split - full).abs().max().item()}
        for g in (2, 4):
            gen = torch.Generator(device=dev).manual_seed(6304 + j)
            st = spec_generate(T, D, ids, g, 48, eos, gen, record_p=True)
            seq = ids + st["tokens"]
            ref = torch.softmax(tgt_m(input_ids=torch.tensor(seq, device=dev).unsqueeze(0)).logits[0].float(), -1)
            ref_rows = ref[len(ids) - 1: len(ids) - 1 + len(st["tokens"])].cpu()
            used = torch.stack(st["p_rows"])
            tv = 0.5 * (used - ref_rows).abs().sum(-1)
            rec[f"gamma{g}_cache_rows_max_tv"] = tv.max().item()
            rec[f"gamma{g}_cache_rows_mean_tv"] = tv.mean().item()
            rec[f"gamma{g}_n_tokens"] = st["n_tokens"]
        rows.append(rec)
        print(rec, flush=True)
    out["rows"] = rows
    out["max_split_prefill_abs"] = max(r["split_prefill_max_abs"] for r in rows)
    out["max_cache_rows_tv"] = max(max(r["gamma2_cache_rows_max_tv"], r["gamma4_cache_rows_max_tv"]) for r in rows)
    return out


def job(cfg):
    R = cfg["results_root"]
    c = cfg["sampler"]
    with Job(f"{R}/sampler") as jb:
        res = {"chi2": []}
        for g, broken in ((4, False), (2, False), (4, True)):
            r = run_chi2(g, c["n_sequences"], broken, cfg["seed"])
            r["rejected_at_0.01"] = r["p_value"] < 0.01
            res["chi2"].append(r)
            print({k: v for k, v in r.items() if k != "table"}, flush=True)
        r = run_chi2(4, c["n_sequences"], False, cfg["seed"] + 1, eos={2})
        r["rejected_at_0.01"] = r["p_value"] < 0.01
        res["chi2_eos"] = r
        res["unit_tests"] = unit_tests()
        res["pass"] = (not res["chi2"][0]["rejected_at_0.01"] and not res["chi2"][1]["rejected_at_0.01"]
                       and res["chi2"][2]["rejected_at_0.01"] and res["unit_tests"]["all_pass"])
        if torch.cuda.is_available() or c.get("real_models_on_cpu"):
            res["real_models"] = real_model_checks(cfg, c.get("n_real_prompts", 3))
        write_json(res, jb.dir / "sampler_tests.json")
        print("PASS" if res["pass"] else "FAIL", flush=True)
        if not res["pass"]:
            raise SystemExit("sampler validation failed")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    job(load_config(ap.parse_args().config))


if __name__ == "__main__":
    main()
