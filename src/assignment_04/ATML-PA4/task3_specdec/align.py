"""Task 3 Step 5: target-draft agreement on common prefix banks.

For each bank record (prompt, response prefix of length position-1) and each draft we compute, over
the full vocabulary in FP32: forward KL(p_T || q), reverse KL(q || p_T), TV(p_T, q), greedy agreement
(argmax p_T == argmax q) and expected one-token acceptance 1 - TV. All positions of one prompt in one
bank are prefixes of the same sampled response, so a single causal forward per (bank, prompt, model)
yields every position (the longest saved prefix is checked to extend all shorter ones).
"""
from __future__ import annotations

import argparse
import time

import torch
import torch.nn.functional as F

from common.jobs import Job
from common.models import load_model, load_tokenizer
from common.utils import load_config, read_jsonl, write_json, write_jsonl

from .common3 import DRAFT_NAMES, TARGET, chat_ids, load_draft


def bank_groups(rows):
    g = {}
    for r in rows:
        g.setdefault(r["prompt_id"], []).append(r)
    out = []
    for pid, rs in g.items():
        rs.sort(key=lambda r: r["position"])
        longest = max(rs, key=lambda r: len(r["response_prefix_token_ids"]))["response_prefix_token_ids"]
        for r in rs:
            assert longest[: len(r["response_prefix_token_ids"])] == r["response_prefix_token_ids"]
        out.append((pid, rs, longest))
    return out


@torch.no_grad()
def dists(model, ids: list[int], prompt_len: int, positions: list[int]) -> torch.Tensor:
    dev = next(model.parameters()).device
    logits = model(input_ids=torch.tensor(ids, device=dev).unsqueeze(0)).logits[0]
    idx = torch.tensor([prompt_len - 1 + (p - 1) for p in positions], device=dev)
    return F.log_softmax(logits[idx].float(), -1)


def metrics(lp: torch.Tensor, lq: torch.Tensor) -> dict:
    p, q = lp.exp(), lq.exp()
    return {"fkl": (p * (lp - lq)).sum(-1), "rkl": (q * (lq - lp)).sum(-1), "tv": 0.5 * (p - q).abs().sum(-1),
            "greedy_agree": (lp.argmax(-1) == lq.argmax(-1)).float()}


def job(cfg):
    R = cfg["results_root"]
    c = cfg["align"]
    banks = c["banks"]
    with Job(f"{R}/align", pull=[f"{R}/banks", f"{R}/train"]) as jb:
        tok = load_tokenizer(TARGET)
        data = {b: bank_groups(read_jsonl(f"{R}/banks/{b}/bank.jsonl.gz")) for b in banks}
        t0 = time.time()
        target = load_model(TARGET)
        drafts = {d: load_draft(d, R, merged=True) for d in c.get("drafts", DRAFT_NAMES)}
        rows = []
        for b, groups in data.items():
            for pid, rs, longest in groups:
                ids = chat_ids(tok, rs[0]["prompt"])
                pos = [r["position"] for r in rs]
                lp = dists(target, ids + longest, len(ids), pos)
                tp, ti = lp.exp().topk(3, -1)
                for d, model in drafts.items():
                    lq = dists(model, ids + longest, len(ids), pos)
                    m = {k: v.cpu() for k, v in metrics(lp, lq).items()}
                    qp, qi = lq.exp().topk(3, -1)
                    for i, r in enumerate(rs):
                        rows.append({"draft": d, "bank": b, "prompt_id": pid, "domain": r["domain"],
                                     "workload": r["workload"], "position": r["position"],
                                     "source_length": r["source_length"],
                                     **{k: float(v[i]) for k, v in m.items()},
                                     "p_top": [ti[i].tolist(), [round(x, 4) for x in tp[i].tolist()]],
                                     "q_top": [qi[i].tolist(), [round(x, 4) for x in qp[i].tolist()]]})
            print(b, "done", flush=True)
        for r in rows:
            r["exp_accept"] = 1 - r["tv"]
        write_jsonl(rows, jb.dir / "per_position.jsonl.gz")
        write_json({"seconds": time.time() - t0, "banks": banks, "n_rows": len(rows)}, jb.dir / "summary.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    job(load_config(ap.parse_args().config))


if __name__ == "__main__":
    main()
