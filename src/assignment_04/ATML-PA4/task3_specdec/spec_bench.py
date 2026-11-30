"""Task 3 Steps 2 and 6: timed exact speculative decoding vs. target-only generation for one draft.

For each of the 120 held-out prompts, gamma in {2, 4} and repetitions {0, 1}: a speculative run and an
adjacent target-only run with the same seed, order counterbalanced by (prompt index + repetition)
parity; EOS-aware, 64 new tokens. Each speculative round is timed with synchronized timers split into
draft proposal / target verification / accept-residual sampling / cache rollback-advance; prefill is
timed separately and host overhead = wall - sum of phases. Also:
  * isolated per-step costs on several prompt lengths: target decode step, draft decode step and a
    (gamma+1)-token target verification pass -> c and v_gamma for the cost model;
  * fixed-64-token throughput diagnostic (24 math prompts, EOS ignored, timing only);
  * optional unmerged-adapter timing (PEFT wrapper overhead; not the primary comparison).
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import torch

from common.jobs import Job
from common.models import load_model, load_tokenizer
from common.timing import Stopwatch, peak_mb, reset_peak, sync, time_fn
from common.utils import load_config, write_json, write_jsonl

from .common3 import TARGET, HFLM, chat_ids, eos_ids, load_draft, test_prompts
from .sampler import spec_generate, target_generate


def run_seed(j: int, rep: int, gamma: int) -> int:
    return 6304 + 1000 * j + 100 * rep + gamma


def timed(fn):
    sync()
    t0 = time.perf_counter()
    r = fn()
    sync()
    return r, time.perf_counter() - t0


@torch.no_grad()
def isolated_costs(T: HFLM, D: HFLM, tok, lengths, gammas, reps: int) -> list[dict]:
    """Single decode-step costs after a prompt of each length (cache-resident), synchronized."""
    out = []
    base = chat_ids(tok, test_prompts()[0]["text"])
    for L in lengths:
        ids = (base * (L // len(base) + 1))[:L]
        rec = {"prompt_len": L}
        for name, lm in (("target_step_ms", T), ("draft_step_ms", D)):
            lm.reset()
            lm.feed(ids)

            def one():
                lm.feed([220])
                lm.crop(L)
            rec[name] = time_fn(one, 3, reps)["median"]
        for g in gammas:
            T.reset()
            T.feed(ids)

            def ver():
                T.feed([220] * (g + 1))
                T.crop(L)
            rec[f"verify_g{g}_ms"] = time_fn(ver, 3, reps)["median"]
            rec[f"c"] = rec["draft_step_ms"] / rec["target_step_ms"]
            rec[f"v_g{g}"] = rec[f"verify_g{g}_ms"] / rec["target_step_ms"]
        out.append(rec)
        print(rec, flush=True)
    return out


def job(cfg, draft_name: str):
    R = cfg["results_root"]
    c = cfg["spec"]
    out = f"{R}/spec/{draft_name}"
    with Job(out, pull=[f"{R}/train"] if draft_name != "original" else []) as jb:
        tok = load_tokenizer(TARGET)
        eos = eos_ids(tok)
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        T = HFLM(load_model(TARGET))
        D = HFLM(load_draft(draft_name, R, merged=True))
        prompts = test_prompts()[: c.get("n_prompts", 120)]
        # warm-up (kernels, allocator)
        for p in prompts[:2]:
            ids = chat_ids(tok, p["text"])
            spec_generate(T, D, ids, 4, 16, eos, torch.Generator(device=dev).manual_seed(0))
            target_generate(T, ids, 16, eos, torch.Generator(device=dev).manual_seed(0))
        rows = []
        for j, p in enumerate(prompts):
            ids = chat_ids(tok, p["text"])
            for gamma in c["gammas"]:
                for rep in range(c["reps"]):
                    seed = run_seed(j, rep, gamma)
                    order = ["spec", "target"] if (j + rep) % 2 == 0 else ["target", "spec"]
                    rec = {"draft": draft_name, "prompt_id": p["id"], "domain": p["domain"], "workload": p["workload"],
                           "gamma": gamma, "rep": rep, "seed": seed, "order": order[0] + "_first",
                           "prompt_len": len(ids)}
                    for mode in order:
                        g = torch.Generator(device=dev).manual_seed(seed)
                        reset_peak()
                        if mode == "spec":
                            sw = Stopwatch()
                            st, wall = timed(lambda: spec_generate(T, D, ids, gamma, c["max_new"], eos, g, sw))
                            ph = sw.ms()
                            rec.update({"spec_wall_ms": 1e3 * wall, "spec_tokens": st["n_tokens"],
                                        "spec_eos": st["eos"], "spec_truncated": st["truncated"],
                                        "rounds": st["rounds"], "proposed": st["proposed"],
                                        "examined": st["examined"], "accepted": st["accepted"],
                                        "bonus": st["bonus"], "short_rounds": st["short_rounds"],
                                        "target_passes": st["target_passes"], "draft_passes": st["draft_passes"],
                                        "accepted_per_round": st["accepted_per_round"],
                                        **{f"t_{k}_ms": v for k, v in ph.items()},
                                        "t_host_ms": 1e3 * wall - sum(ph.values()),
                                        "spec_peak_alloc_mb": peak_mb()["peak_allocated_mb"],
                                        "spec_text": tok.decode(st["tokens"], skip_special_tokens=True)})
                        else:
                            sw = Stopwatch()
                            st, wall = timed(lambda: target_generate(T, ids, c["max_new"], eos, g, sw))
                            rec.update({"target_wall_ms": 1e3 * wall, "target_tokens": st["n_tokens"],
                                        "target_eos": st["eos"], "target_truncated": st["truncated"],
                                        "target_prefill_ms": sw.ms().get("prefill"),
                                        "target_decode_ms": sw.ms().get("decode"),
                                        "target_peak_alloc_mb": peak_mb()["peak_allocated_mb"],
                                        "target_text": tok.decode(st["tokens"], skip_special_tokens=True)})
                    rec["spec_tok_per_s"] = rec["spec_tokens"] / (rec["spec_wall_ms"] / 1e3)
                    rec["target_tok_per_s"] = rec["target_tokens"] / (rec["target_wall_ms"] / 1e3)
                    rows.append(rec)
            if j % 10 == 0:
                print(draft_name, j, {k: rows[-1][k] for k in ("gamma", "accepted", "examined", "spec_tok_per_s",
                                                                  "target_tok_per_s")}, flush=True)
        write_jsonl(rows, jb.dir / "per_run.jsonl")
        # fixed-64 throughput diagnostic (EOS ignored for timing only)
        fixed = []
        math = [p for p in prompts if p["domain"] == "math"][: c["fixed64_prompts"]]
        for j, p in enumerate(math):
            ids = chat_ids(tok, p["text"])
            for gamma in c["gammas"]:
                g1 = torch.Generator(device=dev).manual_seed(77 + j)
                st, ws = timed(lambda: spec_generate(T, D, ids, gamma, 64, set(), g1))
                g2 = torch.Generator(device=dev).manual_seed(77 + j)
                tt, wt = timed(lambda: target_generate(T, ids, 64, set(), g2))
                fixed.append({"prompt_id": p["id"], "gamma": gamma, "spec_ms": 1e3 * ws, "target_ms": 1e3 * wt,
                              "spec_tokens": st["n_tokens"], "target_tokens": tt["n_tokens"],
                              "accepted": st["accepted"], "examined": st["examined"], "rounds": st["rounds"]})
        write_jsonl(fixed, jb.dir / "fixed64.jsonl")
        costs = isolated_costs(T, D, tok, c["cost_prompt_lengths"], c["gammas"], c["cost_reps"])
        extra = {"isolated_costs": costs}
        if draft_name == c.get("unmerged_draft"):
            Du = HFLM(load_draft(draft_name, R, merged=False))
            um = []
            for j, p in enumerate(prompts[: c["unmerged_prompts"]]):
                ids = chat_ids(tok, p["text"])
                for mode, lm in (("merged", D), ("unmerged", Du)):
                    g = torch.Generator(device=dev).manual_seed(run_seed(j, 0, 4))
                    st, wall = timed(lambda: spec_generate(T, lm, ids, 4, c["max_new"], eos, g))
                    um.append({"prompt_id": p["id"], "mode": mode, "wall_ms": 1e3 * wall, "tokens": st["n_tokens"],
                               "accepted": st["accepted"], "examined": st["examined"]})
            extra["unmerged_vs_merged"] = um
            extra["isolated_costs_unmerged"] = isolated_costs(T, Du, tok, c["cost_prompt_lengths"][:1], [4],
                                                              c["cost_reps"])
        write_json(extra, jb.dir / "costs.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("draft")
    a = ap.parse_args()
    job(load_config(a.config), a.draft)


if __name__ == "__main__":
    main()
