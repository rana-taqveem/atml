"""Quality evaluation for Task 1: perplexity on fixed scored-token windows and zero-shot HellaSwag.

Perplexity: every window of the supplied manifests is scored independently (no state carried);
targets are token_ids[1 : n+1] (the first token of each window is context only). We save the
per-window summed NLL and token count so bootstrap CIs can resample whole windows.

HellaSwag: replicates the lm-evaluation-harness `hellaswag` task (preprocessing, " " target
delimiter, context/continuation split of `_encode_pair`, acc and acc_norm = argmax of
log-likelihood / character length of the choice string). Per-example candidate scores are saved.
"""
from __future__ import annotations

import math
import re

import numpy as np
import torch
import torch.nn.functional as F

HELLASWAG_FORMAT = {
    "source": "lm-evaluation-harness `hellaswag` (v1.0) replicated: query = preprocess(activity_label"
              " + ': ' + ctx_a + ' ' + ctx_b.capitalize()); choice = preprocess(ending); "
              "continuation = ' ' + choice; acc_norm divides log-likelihood by len(choice) in characters",
    "zero_shot": True,
}


def target_logprobs(model, ids: torch.Tensor, att: torch.Tensor) -> torch.Tensor:
    """log p(ids[:, t+1] | ids[:, :t+1]) for every t, shape (B, L-1), FP32.

    The LM head is applied row by row so the (B, L, |V|) FP32 logits tensor is never materialized
    (|V| = 151,936 for Qwen2.5).
    """
    hidden = model.model(input_ids=ids, attention_mask=att).last_hidden_state
    head = model.get_output_embeddings()
    out = torch.empty(ids.shape[0], ids.shape[1] - 1, device=ids.device, dtype=torch.float32)
    for r in range(ids.shape[0]):
        logits = head(hidden[r, :-1]).float()
        out[r] = -F.cross_entropy(logits, ids[r, 1:], reduction="none")
    return out


# ----------------------------------------------------------------------------- perplexity
@torch.no_grad()
def window_nll(model, windows: list[dict], batch_size: int = 8, device=None) -> dict:
    """Return per-window summed NLL (nats) and scored-token counts."""
    device = device or next(model.parameters()).device
    order = sorted(range(len(windows)), key=lambda i: -len(windows[i]["token_ids"]))
    nll = np.zeros(len(windows))
    ntok = np.zeros(len(windows), dtype=np.int64)
    for s in range(0, len(order), batch_size):
        idx = order[s:s + batch_size]
        L = max(len(windows[i]["token_ids"]) for i in idx)
        ids = torch.zeros(len(idx), L, dtype=torch.long)
        att = torch.zeros(len(idx), L, dtype=torch.long)
        tmask = torch.zeros(len(idx), L, dtype=torch.bool)  # True where position t is a scored target
        for r, i in enumerate(idx):
            w = windows[i]
            t = torch.tensor(w["token_ids"])
            ids[r, :len(t)] = t
            att[r, :len(t)] = 1
            a, b = w["score_target_offsets"]
            assert b - a == w["scored_tokens"]
            tmask[r, a:b] = True
        ids, att, tmask = ids.to(device), att.to(device), tmask.to(device)
        tok_nll = -target_logprobs(model, ids, att)
        m = tmask[:, 1:]
        if not torch.isfinite(tok_nll[m]).all():
            raise FloatingPointError("non-finite NLL in perplexity evaluation")
        per = (tok_nll * m).sum(1).double().cpu().numpy()
        cnt = m.sum(1).cpu().numpy()
        for r, i in enumerate(idx):
            nll[i], ntok[i] = per[r], cnt[r]
    return {"nll_sum": nll, "n_tokens": ntok}


def ppl_summary(res: dict) -> dict:
    N = int(res["n_tokens"].sum())
    mean = float(res["nll_sum"].sum() / N)
    return {"N": N, "mean_nll": mean, "ppl": math.exp(mean), "n_windows": int(len(res["n_tokens"]))}


# ----------------------------------------------------------------------------- HellaSwag
def _preprocess(text: str) -> str:
    text = text.strip()
    text = text.replace(" [title]", ". ")
    text = re.sub("\\[.*?\\]", "", text)
    text = text.replace("  ", " ")
    return text


def hellaswag_doc(ex: dict) -> dict:
    ctx = ex["ctx_a"] + " " + ex["ctx_b"].capitalize()
    return {"query": _preprocess(ex["activity_label"] + ": " + ctx),
            "choices": [_preprocess(e) for e in ex["endings"]], "gold": int(ex["label"])}


def encode_pair(tok, context: str, continuation: str) -> tuple[list[int], list[int]]:
    """lm-eval `_encode_pair`: trailing spaces of the context move into the continuation."""
    n_spaces = len(context) - len(context.rstrip())
    if n_spaces > 0:
        continuation = context[-n_spaces:] + continuation
        context = context[:-n_spaces]
    whole = tok(context + continuation, add_special_tokens=False)["input_ids"]
    ctx = tok(context, add_special_tokens=False)["input_ids"]
    return ctx, whole[len(ctx):]


def build_hellaswag_requests(tok, examples: list[dict]) -> list[dict]:
    reqs = []
    for k, row in enumerate(examples):
        d = hellaswag_doc(row["example"])
        for c, choice in enumerate(d["choices"]):
            ctx, cont = encode_pair(tok, d["query"], " " + choice)
            reqs.append({"ex": k, "choice": c, "ctx": ctx, "cont": cont, "char_len": len(choice),
                         "gold": d["gold"]})
    return reqs


@torch.no_grad()
def score_requests(model, reqs: list[dict], batch_size: int = 32, device=None) -> np.ndarray:
    """Summed log-likelihood of each continuation given its context."""
    device = device or next(model.parameters()).device
    out = np.zeros(len(reqs))
    order = sorted(range(len(reqs)), key=lambda i: -(len(reqs[i]["ctx"]) + len(reqs[i]["cont"])))
    for s in range(0, len(order), batch_size):
        idx = order[s:s + batch_size]
        seqs = [reqs[i]["ctx"] + reqs[i]["cont"] for i in idx]
        L = max(len(x) for x in seqs)
        ids = torch.zeros(len(idx), L, dtype=torch.long)
        att = torch.zeros(len(idx), L, dtype=torch.long)
        for r, x in enumerate(seqs):
            ids[r, :len(x)] = torch.tensor(x)
            att[r, :len(x)] = 1
        ids, att = ids.to(device), att.to(device)
        lp = target_logprobs(model, ids, att).cpu()
        for r, i in enumerate(idx):
            nc, nk = len(reqs[i]["ctx"]), len(reqs[i]["cont"])
            out[i] = lp[r, nc - 1:nc + nk - 1].sum().item()
    if not np.isfinite(out).all():
        raise FloatingPointError("non-finite HellaSwag log-likelihood")
    return out


def hellaswag_eval(model, tok, examples: list[dict], batch_size: int = 32) -> dict:
    reqs = build_hellaswag_requests(tok, examples)
    ll = score_requests(model, reqs, batch_size)
    n = len(examples)
    LL = np.zeros((n, 4))
    CL = np.zeros((n, 4))
    gold = np.zeros(n, dtype=int)
    for r, v in zip(reqs, ll):
        LL[r["ex"], r["choice"]] = v
        CL[r["ex"], r["choice"]] = r["char_len"]
        gold[r["ex"]] = r["gold"]
    pred = LL.argmax(1)
    pred_norm = (LL / CL).argmax(1)
    per = [{"order": int(examples[k]["order"]), "source_row_index": int(examples[k]["source_row_index"]),
            "gold": int(gold[k]), "ll": LL[k].tolist(), "char_len": CL[k].astype(int).tolist(),
            "pred": int(pred[k]), "pred_norm": int(pred_norm[k]),
            "correct": int(pred[k] == gold[k]), "correct_norm": int(pred_norm[k] == gold[k])}
           for k in range(n)]
    return {"acc": float((pred == gold).mean()), "acc_norm": float((pred_norm == gold).mean()),
            "n": n, "per_example": per}
