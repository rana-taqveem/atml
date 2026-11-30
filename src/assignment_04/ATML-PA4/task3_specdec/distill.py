"""Task 3 Steps 3-4: off-policy and on-policy forward-KL distillation of LoRA adapters.

Fixed protocol (both methods, seeds 6304 and 6305, each from the original student checkpoint):
  * prompt schedule over the 800-prompt pool (500 GSM8K-train + 300 short-form train): a seeded
    permutation within each category, cycled round-robin; categories are interleaved by quota
    progress (the category with the smaller filled fraction goes next); identical for both methods;
  * quota: 40,000 teacher-scored response tokens = 30,000 math + 10,000 short; caps 192 / 32;
    a response crossing its category quota is truncated and only the permitted prefix is scored;
  * loss: mean over supervised response prefixes h of KL(p_T(.|h) || q_phi(.|h)) over the full
    vocabulary (FP32 log-softmax); the sampled token is never used as a hard target;
  * microbatch 1; one optimizer update per 256 scored tokens exactly (a response is split across
    updates when needed; the final update may be shorter); KL normalized by that update's tokens;
  * AdamW LR 3e-4 (constant), wd 0.01; FP16 frozen backbone, FP32 LoRA (r 8, alpha 16, dropout 0,
    q/k/v/o); FP16 autocast + dynamic loss scaling; clip global norm 1.0 after unscaling.
Off-policy responses come from a frozen teacher rollout pool (prepared once, cost counted);
on-policy responses are sampled from the current adapter (generation is not differentiated).
"""
from __future__ import annotations

import argparse
import math
import time

import numpy as np
import torch
import torch.nn.functional as F

from common.jobs import Job
from common.models import load_model, load_tokenizer
from common.timing import peak_mb, reset_peak, sync
from common.utils import append_jsonl, load_config, read_jsonl, seed_everything, write_json, write_jsonl

from .common3 import DRAFT, TARGET, batched_sample, chat_ids, eos_ids, train_prompts

CAPS = {"math": 192, "short": 32}


# ----------------------------------------------------------------------------- schedule
class Schedule:
    def __init__(self, seed: int, quota: dict[str, int], limit: int | None = None):
        P = train_prompts()
        if limit:  # smoke runs only: same prompt subset as the limited teacher pool
            P = {k: v[:limit] for k, v in P.items()}
        self.prompts = P
        self.quota = quota
        self.used = {k: 0 for k in quota}
        rng = np.random.default_rng(seed)
        self.order = {k: list(rng.permutation(len(P[k]))) for k in P}
        self.ptr = {k: 0 for k in P}

    def done(self) -> bool:
        return all(self.used[k] >= self.quota[k] for k in self.quota)

    def next(self) -> tuple[str, dict]:
        open_ = [k for k in self.quota if self.used[k] < self.quota[k]]
        k = min(open_, key=lambda c: (self.used[c] / self.quota[c], c))
        i = self.order[k][self.ptr[k] % len(self.order[k])]
        self.ptr[k] += 1
        return k, self.prompts[k][i]

    def allow(self, cat: str, n: int) -> int:
        return max(0, min(n, self.quota[cat] - self.used[cat]))


# ----------------------------------------------------------------------------- teacher pool
def job_pool(cfg):
    """Frozen teacher rollouts: one per math prompt; short prompts sampled in rounds until the short pool
    holds >= short_pool_tokens tokens. Batched temperature-1 sampling, caps 192/32."""
    R = cfg["results_root"]
    c = cfg["distill"]
    with Job(f"{R}/pool") as jb:
        tok = load_tokenizer(TARGET)
        model = load_model(TARGET)
        eos = eos_ids(tok)
        P = train_prompts()
        lim = c.get("limit_pool_prompts")
        rows = []
        t0 = time.time()
        sync()
        reset_peak()

        def gen_batch(items, cat, seed):
            g = torch.Generator(device=next(model.parameters()).device).manual_seed(seed)
            outs = batched_sample(model, [chat_ids(tok, x["text"]) for x in items], CAPS[cat], eos, g, tok.pad_token_id)
            for x, o in zip(items, outs):
                rows.append({"source_id": x["id"], "cat": cat, "response_token_ids": o, "rollout_seed": seed,
                             "termination": "eos" if o and o[-1] in eos else "cap", "n_tokens": len(o)})

        bs = c["pool_batch"]
        math_items = P["math"][:lim] if lim else P["math"]
        for b in range(0, len(math_items), bs):
            gen_batch(math_items[b:b + bs], "math", 6304 + b)
        short_items = P["short"][:lim] if lim else P["short"]
        rnd = 0
        while sum(r["n_tokens"] for r in rows if r["cat"] == "short") < c["short_pool_tokens"]:
            for b in range(0, len(short_items), bs * 4):
                gen_batch(short_items[b:b + bs * 4], "short", 9_000_000 + 1000 * rnd + b)
            rnd += 1
        sync()
        write_jsonl(rows, jb.dir / "pool.jsonl.gz")
        stats = {cat: {"responses": sum(r["cat"] == cat for r in rows), "tokens": sum(r["n_tokens"] for r in rows
                                                                                     if r["cat"] == cat),
                       "eos_rate": float(np.mean([r["termination"] == "eos" for r in rows if r["cat"] == cat]))}
                 for cat in ("math", "short")}
        write_json({"generation_seconds": time.time() - t0, **peak_mb(), "stats": stats, "short_rounds": rnd},
                   jb.dir / "summary.json")


# ----------------------------------------------------------------------------- training
def kl_per_position(t_logits: torch.Tensor, s_logits: torch.Tensor) -> torch.Tensor:
    lp = F.log_softmax(t_logits.float(), -1)
    lq = F.log_softmax(s_logits.float(), -1)
    return (lp.exp() * (lp - lq)).sum(-1)


def job_train(cfg, method: str, seed: int):
    R = cfg["results_root"]
    c = cfg["distill"]
    name = f"{method}_s{seed}"
    out = f"{R}/train/{name}"
    pulls = [f"{R}/pool"] if method == "off" else []
    with Job(out, pull=pulls) as jb:
        from peft import LoraConfig, get_peft_model

        seed_everything(seed)
        tok = load_tokenizer(TARGET)
        eos = eos_ids(tok)
        teacher = load_model(TARGET)
        student = load_model(DRAFT)
        dev = next(student.parameters()).device
        lcfg = LoraConfig(r=c["lora_r"], lora_alpha=c["lora_alpha"], lora_dropout=0.0,
                          target_modules=["q_proj", "k_proj", "v_proj", "o_proj"], bias="none", task_type="CAUSAL_LM")
        student = get_peft_model(student, lcfg)
        for n, p in student.named_parameters():
            if p.requires_grad:
                p.data = p.data.float()
        n_train = sum(p.numel() for p in student.parameters() if p.requires_grad)
        n_total = sum(p.numel() for p in student.parameters())
        params = [p for p in student.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=c["lr"], weight_decay=c["weight_decay"])
        use_amp = dev.type == "cuda"
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
        sched = Schedule(seed, dict(c["quota"]), c.get("limit_pool_prompts"))
        pool = {}
        if method == "off":
            for r in read_jsonl(f"{R}/pool/pool.jsonl.gz"):
                pool.setdefault(r["source_id"], []).append(r)
        pool_ptr = {}
        timers = {"teacher_scoring_s": 0.0, "student_rollout_s": 0.0, "student_fwd_bwd_s": 0.0, "optimizer_s": 0.0}
        log_path = jb.dir / "log.jsonl"
        if log_path.exists():
            log_path.unlink()
        acc_tokens, updates, skipped, presentations, truncations = 0, 0, 0, 0, 0
        upd_loss = 0.0
        scored = {k: 0 for k in sched.quota}
        reset_peak()
        t_start = time.perf_counter()
        gen = torch.Generator(device=dev).manual_seed(seed)

        def do_update():
            nonlocal updates, skipped, acc_tokens, upd_loss
            sync(); t0 = time.perf_counter()
            scaler.unscale_(opt)
            for p in params:
                if p.grad is not None:
                    p.grad.div_(acc_tokens)
            gn = torch.nn.utils.clip_grad_norm_(params, c["clip"])
            scale_before = scaler.get_scale()
            scaler.step(opt)
            scaler.update()
            stepped = (not use_amp) or scaler.get_scale() >= scale_before
            skipped += int(not stepped)
            opt.zero_grad(set_to_none=True)
            updates += 1
            sync(); timers["optimizer_s"] += time.perf_counter() - t0
            append_jsonl({"update": updates, "loss": upd_loss / acc_tokens, "tokens": acc_tokens,
                          "scored_total": sum(scored.values()), "scored_math": scored["math"],
                          "scored_short": scored["short"], "grad_norm": float(gn), "loss_scale": scaler.get_scale(),
                          "skipped": not stepped, "lr": c["lr"], "elapsed_s": time.perf_counter() - t_start},
                         log_path)
            acc_tokens, upd_loss = 0, 0.0

        while not sched.done():
            cat, pr = sched.next()
            ids = chat_ids(tok, pr["text"])
            sync(); t0 = time.perf_counter()
            if method == "off":
                lst = pool[pr["id"]]
                k = pool_ptr.get(pr["id"], 0)
                rec = lst[k % len(lst)]
                pool_ptr[pr["id"]] = k + 1
                resp = rec["response_token_ids"]
                rseed = rec["rollout_seed"]
            else:
                student.eval()
                rseed = int(torch.randint(0, 2**31 - 1, (1,), generator=gen, device=dev).item())
                g2 = torch.Generator(device=dev).manual_seed(rseed)
                with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                    resp = batched_sample(student, [ids], CAPS[cat], eos, g2, tok.pad_token_id)[0]
                student.train()
                sync(); timers["student_rollout_s"] += time.perf_counter() - t0
            n_allow = sched.allow(cat, len(resp))
            if n_allow < len(resp):
                truncations += 1
            if n_allow == 0:
                continue
            seq = torch.tensor(ids + resp, device=dev).unsqueeze(0)
            sl = slice(len(ids) - 1, len(ids) - 1 + n_allow)      # positions predicting resp[0..n_allow-1]
            sync(); t0 = time.perf_counter()
            with torch.no_grad():
                t_logits = teacher(input_ids=seq).logits[0, sl]
            sync(); timers["teacher_scoring_s"] += time.perf_counter() - t0
            t0 = time.perf_counter()
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                s_logits = student(input_ids=seq).logits[0, sl]
            kl = kl_per_position(t_logits, s_logits)
            presentations += 1
            sched.used[cat] += n_allow
            scored[cat] += n_allow
            append_jsonl({"source_id": pr["id"], "cat": cat, "rollout_seed": rseed, "response_len": len(resp),
                          "scored": n_allow, "termination": ("eos" if resp and resp[-1] in eos else "cap"),
                          "response_token_ids": resp}, jb.dir / "presentations.jsonl")
            # split this response's positions over 256-token updates. All backward passes run before any
            # optimizer step (stepping would modify tensors saved in the graph); each part's gradients are
            # kept separately and applied in order.
            parts, start, room = [], 0, c["tokens_per_update"] - acc_tokens
            while start < n_allow:
                take = min(room, n_allow - start)
                parts.append((start, take))
                start += take
                room = c["tokens_per_update"]
            prev = [p.grad for p in params]
            part_grads = []
            for j, (a, n) in enumerate(parts):
                for p in params:
                    p.grad = None
                loss_j = kl[a:a + n].sum()
                scaler.scale(loss_j).backward(retain_graph=j < len(parts) - 1)
                part_grads.append(([p.grad for p in params], loss_j.item(), n, scaler.get_scale()))
            for p, g0 in zip(params, prev):
                p.grad = g0
            sync(); timers["student_fwd_bwd_s"] += time.perf_counter() - t0
            for grads, lval, n, sc in part_grads:
                ratio = scaler.get_scale() / sc if use_amp else 1.0   # loss scale may change after a step
                for p, g in zip(params, grads):
                    if g is None:
                        continue
                    g = g * ratio if ratio != 1.0 else g
                    p.grad = g if p.grad is None else p.grad + g
                upd_loss += lval
                acc_tokens += n
                if acc_tokens == c["tokens_per_update"]:
                    do_update()
            if presentations % 50 == 0:
                print(name, presentations, scored, updates, flush=True)
        if acc_tokens > 0:
            do_update()                                  # short final update
        train_s = time.perf_counter() - t_start
        student.save_pretrained(jb.dir / "adapter")
        pool_cost = None
        if method == "off":
            from common.utils import read_json
            pool_cost = read_json(f"{R}/pool/summary.json")["generation_seconds"]
        write_json({"run": name, "method": method, "seed": seed, "scored_tokens": scored, "updates": updates,
                    "skipped_updates": skipped, "presentations": presentations, "quota_truncations": truncations,
                    "train_wall_s": train_s, **timers, "teacher_pool_generation_s": pool_cost,
                    "total_cost_s": train_s + (pool_cost or 0.0), **peak_mb(),
                    "lora_trainable_params": n_train, "student_total_params": n_total,
                    "teacher_params": sum(p.numel() for p in teacher.parameters()),
                    "protocol": c}, jb.dir / "costs.json")


@torch.no_grad()
def job_merge_check(cfg):
    """Merged (fresh FP16 backbone) vs unmerged adapter logits on a fixed prompt batch."""
    from .common3 import DRAFT_NAMES, load_draft, test_prompts

    R = cfg["results_root"]
    with Job(f"{R}/merge_check", pull=[f"{R}/train"]) as jb:
        tok = load_tokenizer(TARGET)
        prompts = [chat_ids(tok, p["text"]) for p in test_prompts()[::15]]
        res = []
        for name in DRAFT_NAMES[1:]:
            t0 = time.time()
            merged = load_draft(name, R, merged=True)
            merge_s = time.time() - t0
            unmerged = load_draft(name, R, merged=False)
            dev = next(merged.parameters()).device
            mx, kls = 0.0, []
            for ids in prompts:
                x = torch.tensor(ids, device=dev).unsqueeze(0)
                a, b = merged(input_ids=x).logits[0].float(), unmerged(input_ids=x).logits[0].float()
                mx = max(mx, (a - b).abs().max().item())
                kls.append(kl_per_position(b, a).max().item())
            res.append({"draft": name, "max_abs_logit_diff": mx, "max_kl": max(kls), "merge_seconds": merge_s,
                        "n_prompts": len(prompts)})
            print(res[-1], flush=True)
            del merged, unmerged
            torch.cuda.empty_cache() if torch.cuda.is_available() else None
        write_json(res, jb.dir / "merge_check.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("job", choices=["pool", "train", "merge_check"])
    ap.add_argument("--method")
    ap.add_argument("--seed", type=int)
    a = ap.parse_args()
    cfg = load_config(a.config)
    {"pool": lambda: job_pool(cfg), "train": lambda: job_train(cfg, a.method, a.seed),
     "merge_check": lambda: job_merge_check(cfg)}[a.job]()


if __name__ == "__main__":
    main()
