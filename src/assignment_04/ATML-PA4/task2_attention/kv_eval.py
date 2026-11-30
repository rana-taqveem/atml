"""Task 2C: pretrained KV memory on the 180 staff retrieval prompts (C1 validation, C2-C5 evaluation).

Protocol per prompt (identical chat template for every policy):
  1. prompt text = chat_template(user_text); split at 'QUESTION_BEGIN' into context [0, Lc) and
     question suffix [Lc, L) (token boundary recorded);
  2. prefill the context once (FP16) -> context cache;
  3. FP16 reference: run the suffix on the full context cache while hooking every layer's q_proj;
     the question-aware score of context position j is the FP32 softmax attention mass that the
     rotary-positioned suffix queries put on j, summed over suffix tokens, query heads and layers,
     then max-pooled (kernel 7) - a fixed, simplified SnapKV-style policy (no tuning);
  4. matched budget B4 = M_4(Lc) bytes; each policy compresses the context cache to <= B4, the
     suffix is processed against the compressed cache (post-prefill logits), the gold answer is
     teacher-forced on a copy, and a greedy answer is generated;
  5. retained absolute RoPE positions are preserved (cached keys are post-RoPE); new tokens use
     position_ids = absolute positions and cache_position = physical slots.
"""
from __future__ import annotations

import argparse
import re
import time

import numpy as np
import torch
import torch.nn.functional as F

from common.data import load
from common.jobs import Job
from common.models import load_model, load_tokenizer, model_record
from common.timing import peak_mb, reset_peak, sync
from common.utils import load_config, seed_everything, write_json, write_jsonl

from . import kv_cache as KV

METHODS = ["full_fp16", "evict_sink_recent", "evict_question_aware", "int4_token", "int4_channel_k", "hybrid_fp16_int2"]


# ----------------------------------------------------------------------------- prompts
def prepare(tok, case: dict) -> dict:
    text = tok.apply_chat_template([{"role": "user", "content": case["user_text"]}], tokenize=False,
                                   add_generation_prompt=True)
    enc = tok(text, return_offsets_mapping=True, add_special_tokens=False)
    ids, offs = enc["input_ids"], enc["offset_mapping"]
    q = text.index("QUESTION_BEGIN")
    b = next(i for i, (s, e) in enumerate(offs) if s >= q)
    exact = offs[b][0] == q
    u0 = text.index(case["user_text"])
    es, ee = u0 + case["evidence_char_start"], u0 + case["evidence_char_end"]
    ev = [i for i, (s, e) in enumerate(offs) if s < ee and e > es]
    return {"ids": ids, "Lc": b, "L": len(ids), "boundary_exact": exact, "evidence_pos": ev,
            "code": case["code"], "id": case["id"]}


def extract_answer(text: str) -> str | None:
    m = re.search(r"\d{5}", text)
    return m.group(0) if m else None


# ----------------------------------------------------------------------------- model steps
def step(model, ids: torch.Tensor, cache, abs_start: int, phys_start: int):
    q = ids.shape[1]
    dev = ids.device
    return model(input_ids=ids, past_key_values=cache, use_cache=True,
                 position_ids=torch.arange(abs_start, abs_start + q, device=dev).unsqueeze(0),
                 cache_position=torch.arange(phys_start, phys_start + q, device=dev),
                 attention_mask=torch.ones(1, phys_start + q, dtype=torch.long, device=dev))


class QHooks:
    """Capture q_proj outputs (pre-RoPE) of every layer during one forward."""

    def __init__(self, model):
        self.q = {}
        self.h = [l.self_attn.q_proj.register_forward_hook(self._f(i)) for i, l in enumerate(model.model.layers)]

    def _f(self, i):
        def f(mod, inp, out):
            if i not in self.q:          # keep the first forward after registration (the suffix pass)
                self.q[i] = out.detach()
        return f

    def remove(self):
        for h in self.h:
            h.remove()


@torch.no_grad()
def question_scores(model, qh: QHooks, cache, Lc: int, S: int) -> torch.Tensor:
    from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb

    cfg = model.config
    H, Hkv = cfg.num_attention_heads, cfg.num_key_value_heads
    d = getattr(cfg, "head_dim", cfg.hidden_size // H)
    dev = next(model.parameters()).device
    pos = torch.arange(Lc, Lc + S, device=dev).unsqueeze(0)
    tot = torch.zeros(Lc, device=dev, dtype=torch.float32)
    causal = torch.ones(S, Lc + S, dtype=torch.bool, device=dev)
    causal[:, Lc:] = torch.tril(torch.ones(S, S, dtype=torch.bool, device=dev))
    for li, layer in enumerate(model.model.layers):
        q = qh.q[li].view(1, S, H, d).transpose(1, 2)
        cos, sin = model.model.rotary_emb(q, pos)
        q, _ = apply_rotary_pos_emb(q, q, cos, sin)
        k = cache.layers[li].keys[:, :, : Lc + S].float()
        k = k.repeat_interleave(H // Hkv, dim=1)
        att = (q.float() @ k.transpose(-1, -2)) / d ** 0.5
        att = att.masked_fill(~causal, float("-inf")).softmax(-1)
        tot += att[0, :, :, :Lc].sum((0, 1))
    return KV.maxpool_scores(tot, 7).cpu()


def kl(p_logits: torch.Tensor, q_logits: torch.Tensor) -> torch.Tensor:
    """KL(p || q) per row, FP32, full vocabulary."""
    lp, lq = F.log_softmax(p_logits.float(), -1), F.log_softmax(q_logits.float(), -1)
    return (lp.exp() * (lp - lq)).sum(-1)


def clone_cache(model, cache):
    from transformers import DynamicCache

    c = DynamicCache(config=model.config)
    for li, lay in enumerate(cache.layers):
        c.update(lay.keys.clone(), lay.values.clone(), li)
    return c


@torch.no_grad()
def run_policy(model, tok, cache, comp, prep, g, max_new: int, ref: dict | None, timer: dict) -> dict:
    dev = next(model.parameters()).device
    ids, Lc, L = prep["ids"], prep["Lc"], prep["L"]
    suffix = torch.tensor(ids[Lc:], device=dev).unsqueeze(0)
    phys = cache.layers[0].keys.shape[2]
    sync(); t0 = time.perf_counter()
    out = step(model, suffix, cache, Lc, phys)
    sync(); timer["suffix_s"] = time.perf_counter() - t0
    if comp is not None:
        KV.requantize_tail(cache, comp)
    post = out.logits[0, -1].float()
    phys += suffix.shape[1]
    # teacher-forced gold answer on a copy (no state leaks into free-running decoding)
    gold = tok(prep["code"], add_special_tokens=False)["input_ids"]
    tc = clone_cache(model, cache)
    o2 = step(model, torch.tensor(gold[:-1], device=dev).unsqueeze(0), tc, L, phys) if len(gold) > 1 else None
    tf_logits = torch.cat([post.unsqueeze(0), o2.logits[0].float()] if o2 is not None else [post.unsqueeze(0)], 0)
    del tc
    lp = F.log_softmax(tf_logits, -1)
    gold_t = torch.tensor(gold, device=dev)
    nll = -lp[torch.arange(len(gold)), gold_t]
    res = {"answer_nll_sum": nll.sum().item(), "answer_nll_mean": nll.mean().item(), "n_answer_tokens": len(gold),
           "post_logits": post, "tf_logits": tf_logits}
    # greedy decoding
    gen = []
    nxt = post.argmax().view(1, 1)
    eos = {tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|endoftext|>"), tok.eos_token_id}
    sync(); t0 = time.perf_counter()
    abs_pos = L
    for _ in range(max_new):
        t = nxt.item()
        gen.append(t)
        if t in eos:
            break
        o = step(model, nxt, cache, abs_pos, phys)
        abs_pos += 1
        phys += 1
        if comp is not None:
            KV.requantize_tail(cache, comp)
        if not torch.isfinite(o.logits).all():
            res["nonfinite"] = True
        nxt = o.logits[0, -1].argmax().view(1, 1)
    sync(); timer["decode_s"] = time.perf_counter() - t0
    text = tok.decode([t for t in gen if t not in eos], skip_special_tokens=True)
    res.update({"gen_tokens": gen, "gen_text": text, "answer": extract_answer(text), "n_generated": len(gen),
                "phys_len_final": phys})
    res["exact_match"] = int(res["answer"] == prep["code"])
    if ref is not None:
        res["post_prefill_kl"] = kl(ref["post_logits"].unsqueeze(0), post.unsqueeze(0)).item()
        res["tf_kl_mean"] = kl(ref["tf_logits"], tf_logits).mean().item()
        res["agree_with_ref_answer"] = int(res["answer"] == ref["answer"])
    return res


@torch.no_grad()
def evaluate_prompt(model, tok, case, g, max_new: int, keep_selection: bool = False) -> list[dict]:
    dev = next(model.parameters()).device
    prep = prepare(tok, case)
    Lc, L = prep["Lc"], prep["L"]
    from transformers import DynamicCache

    rows = []
    # (1) context prefill
    cache = DynamicCache(config=model.config)
    reset_peak()
    sync(); t0 = time.perf_counter()
    model(input_ids=torch.tensor(prep["ids"][:Lc], device=dev).unsqueeze(0), past_key_values=cache, use_cache=True)
    sync(); prefill_s = time.perf_counter() - t0
    prefill_peak = peak_mb()
    Kc = [lay.keys[:, :, :Lc].clone().cpu() for lay in cache.layers]
    Vc = [lay.values[:, :, :Lc].clone().cpu() for lay in cache.layers]
    # (2) FP16 reference with question-aware scoring
    qh = QHooks(model)
    timer = {}
    reset_peak()
    ref = run_policy(model, tok, cache, None, prep, g, max_new, None, timer)
    qh.remove()
    sync(); t0 = time.perf_counter()
    scores = question_scores(model, qh, cache, Lc, L - Lc)
    sync(); score_s = time.perf_counter() - t0
    del cache, qh
    torch.cuda.empty_cache() if torch.cuda.is_available() else None
    budget = KV.M_b(Lc, 4, g)
    common = {"id": case["id"], "target_tokens": case["target_tokens"], "position": case["position"],
              "distractors": case["distractors"], "Lc": Lc, "L": L, "suffix_tokens": L - Lc,
              "boundary_exact": prep["boundary_exact"], "budget_bytes": budget, "M16_bytes": KV.M_16(Lc, g),
              "prefill_s": prefill_s, "prefill_peak_alloc_mb": prefill_peak["peak_allocated_mb"],
              "n_evidence_tokens": len(prep["evidence_pos"]), "gold": prep["code"],
              "ref_answer": ref["answer"], "ref_correct": ref["exact_match"]}
    rows.append({**common, "method": "full_fp16", "exact_match": ref["exact_match"], "answer": ref["answer"],
                 "gen_text": ref["gen_text"], "answer_nll_sum": ref["answer_nll_sum"],
                 "answer_nll_mean": ref["answer_nll_mean"], "post_prefill_kl": 0.0, "tf_kl_mean": 0.0,
                 "ctx_bytes": KV.M_16(Lc, g), "fraction_fp16_bytes": 1.0, "evidence_retained": 1.0,
                 "suffix_s": timer["suffix_s"], "decode_s": timer["decode_s"], "n_generated": ref["n_generated"],
                 "score_s": 0.0, "compress_s": 0.0, "decode_peak_alloc_mb": peak_mb()["peak_allocated_mb"],
                 "decode_time_bytes": (L - Lc + ref["n_generated"]) * g.fp16_pos_bytes})
    ev = torch.tensor(prep["evidence_pos"], dtype=torch.long)
    sel_dump = {}
    for meth in METHODS[1:]:
        Ks = [k.to(dev) for k in Kc]
        Vs = [v.to(dev) for v in Vc]
        reset_peak()
        sync(); t0 = time.perf_counter()
        if meth == "evict_sink_recent":
            comp = KV.sink_recent(Ks, Vs, Lc, budget, g)
        elif meth == "evict_question_aware":
            comp = KV.question_aware(Ks, Vs, Lc, budget, g, scores)
        elif meth == "int4_token":
            comp = KV.uniform_quant(Ks, Vs, Lc, 4, "token", g)
        elif meth == "int4_channel_k":
            comp = KV.uniform_quant(Ks, Vs, Lc, 4, "channel_k", g)
        else:
            comp = KV.hybrid(Ks, Vs, Lc, budget, g, scores, 2)
        sync(); compress_s = time.perf_counter() - t0
        compress_peak = peak_mb()["peak_allocated_mb"]
        rec = KV.reconstruction_error(Ks, Vs, comp)
        cache = KV.build_cache(model, comp)
        del Ks, Vs
        comp.keys, comp.values = [], []
        torch.cuda.empty_cache() if torch.cuda.is_available() else None
        reset_peak()
        timer = {}
        r = run_policy(model, tok, cache, comp if comp.quant_layout else None, prep, g, max_new, ref, timer)
        dpeak = peak_mb()["peak_allocated_mb"]
        assert comp.bytes["total"] <= budget, (meth, comp.bytes["total"], budget)
        fp16_set = set(comp.fp16_positions.tolist()) if comp.fp16_positions is not None else set()
        evr = (np.mean([int(p in fp16_set) for p in prep["evidence_pos"]]) if meth.startswith(("evict", "hybrid"))
               and len(ev) else None)
        appended = L - Lc + r["n_generated"]
        if comp.quant_layout:
            live = KV.M_b(Lc + appended, 4, g)
            dec_bytes = live - comp.bytes["total"]
        else:
            dec_bytes = appended * g.fp16_pos_bytes
        rows.append({**common, "method": meth, "exact_match": r["exact_match"], "answer": r["answer"],
                     "gen_text": r["gen_text"], "answer_nll_sum": r["answer_nll_sum"],
                     "answer_nll_mean": r["answer_nll_mean"], "post_prefill_kl": r["post_prefill_kl"],
                     "tf_kl_mean": r["tf_kl_mean"], "agree_with_ref_answer": r["agree_with_ref_answer"],
                     "ctx_bytes": comp.bytes["total"], "bytes_detail": comp.bytes,
                     "fraction_fp16_bytes": comp.bytes["total"] / KV.M_16(Lc, g), "evidence_retained": evr,
                     "n_fp16_positions": int(len(fp16_set)), **rec, "suffix_s": timer["suffix_s"],
                     "decode_s": timer["decode_s"], "n_generated": r["n_generated"],
                     "score_s": score_s + (rows[0]["suffix_s"] if "question" in meth or "hybrid" in meth else 0.0),
                     "compress_s": compress_s, "compress_peak_alloc_mb": compress_peak,
                     "decode_peak_alloc_mb": dpeak, "decode_time_bytes": dec_bytes,
                     "nonfinite": r.get("nonfinite", False)})
        if keep_selection and meth in ("evict_question_aware", "hybrid_fp16_int2", "evict_sink_recent"):
            sel_dump[meth] = sorted(fp16_set)
        del cache
    if keep_selection:
        rows[0]["_selection"] = {"evidence_pos": prep["evidence_pos"], "scores_top20": torch.topk(scores, 20).indices.tolist(),
                                 "selections": sel_dump, "Lc": Lc}
    return rows


# ----------------------------------------------------------------------------- C1 validation
@torch.no_grad()
def validate(model, tok, cases, g, max_new: int) -> dict:
    from transformers import DynamicCache

    dev = next(model.parameters()).device
    out = []
    for case in cases:
        prep = prepare(tok, case)
        ids = torch.tensor(prep["ids"], device=dev).unsqueeze(0)
        Lc, L = prep["Lc"], prep["L"]
        full = model(input_ids=ids).logits[0, Lc:].float()
        cache = DynamicCache(config=model.config)
        model(input_ids=ids[:, :Lc], past_key_values=cache, use_cache=True)
        split = step(model, ids[:, Lc:], cache, Lc, Lc).logits[0].float()
        rec = {"id": case["id"], "Lc": Lc, "L": L, "boundary_exact": prep["boundary_exact"],
               "split_vs_full_max_abs": (split - full).abs().max().item(),
               "split_vs_full_kl_max": kl(full, split).max().item(),
               "split_argmax_agree": float((split.argmax(-1) == full.argmax(-1)).float().mean().item()),
               "finite": bool(torch.isfinite(split).all() and torch.isfinite(full).all())}
        # 100% retention through the cache-editing path reproduces ordinary greedy generation
        # plain greedy (the Instruct generation_config sets repetition_penalty=1.05, which also applies to greedy)
        ref_gen = model.generate(ids, max_new_tokens=max_new, do_sample=False, repetition_penalty=1.0, top_k=None,
                                 top_p=None, temperature=None, pad_token_id=tok.eos_token_id)[0, L:].tolist()
        comp = KV.Compressed("identity", [lay.keys[:, :, :Lc].clone() for lay in cache.layers],
                             [lay.values[:, :, :Lc].clone() for lay in cache.layers], torch.arange(Lc))
        c2 = KV.build_cache(model, comp)
        r = run_policy(model, tok, c2, None, prep, g, max_new, None, {})
        rec["full_retention_tokens_equal"] = r["gen_tokens"] == ref_gen[: len(r["gen_tokens"])]
        rec["ref_generation"] = tok.decode(ref_gen, skip_special_tokens=True)
        # RoPE check: evict every other middle position; compare with a full forward whose suffix queries
        # are masked from the same positions (same absolute positions, physically compacted cache)
        keep = torch.cat([torch.arange(0, 8), torch.arange(8, Lc - 64, 2), torch.arange(Lc - 64, Lc)]).unique()
        comp = KV.Compressed("rope_check", [lay.keys[:, :, keep.to(dev)].clone() for lay in cache.layers],
                             [lay.values[:, :, keep.to(dev)].clone() for lay in cache.layers], keep)
        c3 = KV.build_cache(model, comp)
        ev_logits = step(model, ids[:, Lc:], c3, Lc, len(keep)).logits[0].float()
        try:
            dtype = next(model.parameters()).dtype
            m = torch.full((L, L), float("-inf"), device=dev)
            m = torch.triu(m, 1)
            drop = torch.ones(Lc, dtype=torch.bool)
            drop[keep] = False
            m[Lc:, :Lc][:, drop.to(dev)] = float("-inf")
            ref_masked = model(input_ids=ids, attention_mask=m.to(dtype)[None, None]).logits[0, Lc:].float()
            rec["rope_evicted_vs_masked_full_max_abs"] = (ev_logits - ref_masked).abs().max().item()
            rec["rope_evicted_vs_masked_full_argmax_agree"] = float((ev_logits.argmax(-1) == ref_masked.argmax(-1)).float().mean())
        except Exception as e:  # custom 4D masks unsupported -> record, do not hide
            rec["rope_check_error"] = repr(e)[:300]
        out.append(rec)
        print(rec, flush=True)
    return {"cases": out, "all_finite": all(r["finite"] for r in out),
            "all_full_retention_equal": all(r["full_retention_tokens_equal"] for r in out),
            "max_split_vs_full_abs": max(r["split_vs_full_max_abs"] for r in out)}


# ----------------------------------------------------------------------------- jobs
def job_validate(cfg):
    R = cfg["results_root"]
    with Job(f"{R}/kv_validate") as job:
        model = load_model(cfg["kv"]["model"])
        tok = load_tokenizer(cfg["kv"]["model"])
        cases = load("kv_cases")
        pick = []
        for T in (2048, 4096):
            for pos in ("start", "middle", "end"):
                pick.append(next(c for c in cases if c["target_tokens"] == T and c["position"] == pos))
        pick = pick[: cfg["kv"].get("n_validate", 6)]
        res = validate(model, tok, pick, KV.geo_of(model), cfg["kv"]["max_new_tokens"])
        res["model"] = model_record(cfg["kv"]["model"], model)
        write_json(res, job.dir / "validation.json")


def job_eval(cfg):
    R = cfg["results_root"]
    with Job(f"{R}/kv_eval") as job:
        seed_everything(cfg["seed"])
        model = load_model(cfg["kv"]["model"])
        tok = load_tokenizer(cfg["kv"]["model"])
        g = KV.geo_of(model)
        cases = load("kv_cases")
        n = cfg["kv"].get("n_prompts")
        cases = cases[:n] if n else cases
        keep_ids = set(cfg["kv"]["qualitative_ids"])
        rows, quals = [], []
        for i, case in enumerate(cases):
            rs = evaluate_prompt(model, tok, case, g, cfg["kv"]["max_new_tokens"], case["id"] in keep_ids)
            if "_selection" in rs[0]:
                quals.append({"id": case["id"], **rs[0].pop("_selection"),
                              "generations": {r["method"]: r["gen_text"] for r in rs}})
            rows.extend(rs)
            if i % 10 == 0:
                print(i, case["id"], {r["method"]: r["exact_match"] for r in rs}, flush=True)
        write_jsonl(rows, job.dir / "per_prompt.jsonl")
        write_json(quals, job.dir / "qualitative.json")
        write_json({"model": model_record(cfg["kv"]["model"], model), "geometry": g.__dict__,
                    "methods": METHODS, "n_prompts": len(cases)}, job.dir / "summary.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("job", choices=["validate", "eval"])
    a = ap.parse_args()
    cfg = load_config(a.config)
    {"validate": job_validate, "eval": job_eval}[a.job](cfg)


if __name__ == "__main__":
    main()
