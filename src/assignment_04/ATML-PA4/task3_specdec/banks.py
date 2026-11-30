"""Prefix banks for the Task 3 distribution analysis.

The course script `setup_data.py --prefix-banks` passes `generator=` to `model.generate`, which
transformers 4.57.1 rejects ("model_kwargs are not used: ['generator']"). We therefore re-implement the
same procedure with an explicit sampling loop: same 120 prompts and IDs, same chat template, 192-token
cap, temperature 1, top-p 1, no top-k, per-prompt CUDA generator seeded 6304 + 10007 j (+123 for the
original draft), and the same position RNG `random.Random(f'PA4-banks-v1:6304:{pid}:{bank}')` with bins
[1,16]x8, [17,32]x8, [33,64]x16, [65,192]x16. The same code generates

  teacher                     target policy (consistency control)
  original_draft              original 0.5B student
  exact_spec_original_gamma4  our exact speculative sampler, original draft, gamma 4 (consistency control)
  student_<method>_s<seed>    each trained student's own policy (merged checkpoint named in the record)
"""
from __future__ import annotations

import argparse
import random
import time

import torch

from common.jobs import Job
from common.models import load_model, load_tokenizer
from common.utils import load_config, write_json, write_jsonl

from .common3 import DRAFT, TARGET, HFLM, chat_ids, eos_ids, load_draft, sample_sequence, test_prompts
from .sampler import spec_generate

BINS = [(1, 16, 8), (17, 32, 8), (33, 64, 16), (65, 192, 16)]
OFFSETS = {"teacher": 0, "original_draft": 123, "exact_spec_original_gamma4": 456}


def bank_seed(j: int, bank: str) -> int:
    off = OFFSETS.get(bank)
    if off is None:  # student banks: stable offset derived from the bank name
        off = 1000 + sum(ord(c) for c in bank)
    return 6304 + 10007 * j + off


def positions(pid: str, bank: str, length: int) -> list[int]:
    rng = random.Random(f"PA4-banks-v1:6304:{pid}:{bank}")
    out = []
    for lo, hi, n in BINS:
        cand = list(range(lo, min(hi, length) + 1))
        out.extend(sorted(rng.sample(cand, min(n, len(cand)))))
    return out


@torch.no_grad()
def make_bank(bank: str, prompts, tok, sampler_fn, producer: str, max_new: int = 192) -> list[dict]:
    rows = []
    for j, p in enumerate(prompts):
        ids = chat_ids(tok, p["text"])
        seed = bank_seed(j, bank)
        seq = sampler_fn(ids, seed)
        for pos in positions(p["id"], bank, len(seq)):
            rows.append({"prompt_id": p["id"], "domain": p["domain"], "workload": p["workload"], "bank": bank,
                         "position": pos, "prompt": p["text"], "response_prefix_token_ids": seq[: pos - 1],
                         "source_length": len(seq), "source_generation_seed": seed, "producer": producer,
                         "source_response_token_ids": seq if pos == 1 else None})
        if (j + 1) % 20 == 0:
            print(bank, j + 1, "/", len(prompts), flush=True)
    return rows


def job(cfg, which: str):
    R = cfg["results_root"]
    c = cfg["banks"]
    prompts = test_prompts()[: c.get("n_prompts", 120)]
    pulls = [f"{R}/train/{which.replace('student_', '')}"] if which.startswith("student_") else []
    with Job(f"{R}/banks/{which}", pull=pulls) as jb:
        tok = load_tokenizer(TARGET)
        eos = eos_ids(tok)
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        gen_of = lambda seed: torch.Generator(device=dev).manual_seed(seed)
        t0 = time.time()
        if which == "teacher":
            lm = HFLM(load_model(TARGET))
            rows = make_bank("teacher", prompts, tok, lambda ids, s: sample_sequence(lm, ids, 192, eos, gen_of(s)),
                             TARGET)
        elif which == "original_draft":
            lm = HFLM(load_model(DRAFT))
            rows = make_bank("original_draft", prompts, tok,
                             lambda ids, s: sample_sequence(lm, ids, 192, eos, gen_of(s)), DRAFT)
        elif which == "exact_spec_original_gamma4":
            T, D = HFLM(load_model(TARGET)), HFLM(load_model(DRAFT))
            rows = make_bank(which, prompts, tok,
                             lambda ids, s: spec_generate(T, D, ids, 4, 192, eos, gen_of(s))["tokens"],
                             f"spec(target={TARGET}, draft={DRAFT}, gamma=4)")
        else:  # student_<method>_s<seed>
            name = which.replace("student_", "")
            lm = HFLM(load_draft(name, R, merged=True))
            rows = make_bank(which, prompts, tok, lambda ids, s: sample_sequence(lm, ids, 192, eos, gen_of(s)),
                             f"merged LoRA checkpoint {name} ({R}/train/{name}/adapter)")
        write_jsonl(rows, jb.dir / "bank.jsonl.gz")
        write_json({"bank": which, "n_records": len(rows), "n_prompts": len(prompts), "seconds": time.time() - t0,
                    "procedure": __doc__}, jb.dir / "summary.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("bank")
    a = ap.parse_args()
    job(load_config(a.config), a.bank)


if __name__ == "__main__":
    main()
