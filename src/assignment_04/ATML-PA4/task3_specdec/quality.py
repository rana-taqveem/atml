"""Task 3 Step 7: answer quality with answer-appropriate caps (512 math / 32 short-form).

Models: the target (whose distribution exact speculative decoding reproduces) and the five drafts as
standalone models (merged checkpoints). Temperature-1 sampling, two repetitions with fixed batch seeds.
Records extracted answers, correctness, EOS/truncation and short-form format compliance.
"""
from __future__ import annotations

import argparse
import time

import torch

from common.jobs import Job
from common.models import load_model, load_tokenizer
from common.utils import load_config, write_jsonl

from .common3 import (DRAFT_NAMES, TARGET, batched_sample, chat_ids, eos_ids, load_draft, math_correct, extract_math,
                      short_eval, test_prompts)


def job(cfg, model_name: str):
    R = cfg["results_root"]
    c = cfg["quality"]
    with Job(f"{R}/quality/{model_name}", pull=[f"{R}/train"] if model_name not in ("target", "original") else []) as jb:
        tok = load_tokenizer(TARGET)
        eos = eos_ids(tok)
        model = load_model(TARGET) if model_name == "target" else load_draft(model_name, R, merged=True)
        dev = next(model.parameters()).device
        prompts = test_prompts()[: c.get("n_prompts", 120)]
        rows = []
        t0 = time.time()
        for rep in range(c["reps"]):
            for dom, cap in (("math", c["cap_math"]), ("short", c["cap_short"])):
                items = [p for p in prompts if p["domain"] == dom]
                for b in range(0, len(items), c["batch"]):
                    chunk = items[b:b + c["batch"]]
                    g = torch.Generator(device=dev).manual_seed(5000 + 97 * rep + b + (0 if dom == "math" else 50000))
                    outs = batched_sample(model, [chat_ids(tok, p["text"]) for p in chunk], cap, eos, g, tok.pad_token_id)
                    for p, o in zip(chunk, outs):
                        text = tok.decode([t for t in o if t not in eos], skip_special_tokens=True)
                        r = {"model": model_name, "prompt_id": p["id"], "domain": dom, "workload": p["workload"],
                             "rep": rep, "n_tokens": len(o), "eos": bool(o and o[-1] in eos),
                             "truncated": not (o and o[-1] in eos), "text": text, "gold": p["answer"]}
                        if dom == "math":
                            r["extracted"] = extract_math(text)
                            r["correct"] = math_correct(text, p["answer"])
                        else:
                            r.update(short_eval(text, p["answer"]))
                        rows.append(r)
        write_jsonl(rows, jb.dir / "answers.jsonl")
        print(model_name, "acc", sum(r["correct"] for r in rows) / len(rows), "s", time.time() - t0, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("model")
    a = ap.parse_args()
    job(load_config(a.config), a.model)


if __name__ == "__main__":
    main()
