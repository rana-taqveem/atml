"""Task 2B training / evaluation jobs.

    python -m task2_attention.mqar_train --config configs/task2.yaml train --arch dense --k 16 --regime mixed --seed 6304
    python -m task2_attention.mqar_train --config configs/task2.yaml sweep

Training stream: the supplied deterministic generator make_example('train', K, regime, i) for
i < 144,000 (= 4,500 updates x 32), cached once per (K, regime); seed s reads the pool in a
seed-specific permutation and initializes the model with seed s. All operators therefore see the
same examples. Protocol (fixed): AdamW peak LR 8e-4, wd 0.01, 200 warm-up updates, linear decay to
15% of peak at update 4,500, global-norm clipping 1.0; development evaluation at updates
500, 1000, 1500, 2000, 3000, 4500; the final (4,500) checkpoint is the evaluated model.
"""
from __future__ import annotations

import argparse
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from common.data import load, mqar_generator
from common.jobs import Job
from common.timing import peak_mb, reset_peak, time_fn
from common.utils import ROOT, append_jsonl, load_config, read_json, seed_everything, write_json

from .mqar_model import VALUE0, MQARModel, linear_recurrent, n_params, pair_counts, state_bytes

POOL_DIR = ROOT / "outputs" / "mqar_pools"
BINS = [(0, 32), (32, 64), (64, 128), (128, 256)]


# ----------------------------------------------------------------------------- data
def to_arrays(rows: list[dict], kmax: int = 16):
    n = len(rows)
    tok = np.zeros((n, 256), np.uint8)
    qp = np.full((n, kmax), -1, np.int16)
    ans = np.zeros((n, kmax), np.uint8)
    dist = np.zeros((n, kmax), np.int16)
    for i, r in enumerate(rows):
        tok[i] = r["tokens"]
        K = r["K"]
        qp[i, :K] = r["query_positions"]
        ans[i, :K] = r["answer_ids"]
        dist[i, :K] = r["distances"]
    return {"tokens": tok, "qpos": qp, "ans": ans, "dist": dist}


def pool(K: int, regime: str, n: int) -> dict:
    """Cached training pool (deterministic; regenerated if absent). Atomic write for concurrent jobs."""
    POOL_DIR.mkdir(parents=True, exist_ok=True)
    p = POOL_DIR / f"train_K{K}_{regime}_{n}.npz"
    if not p.exists():
        gen = mqar_generator()
        t0 = time.time()
        rows, skipped, i = [], [], 0
        while len(rows) < n:                       # validate() runs inside make_example
            try:
                rows.append(gen.make_example("train", K, regime, i))
            except ValueError:
                skipped.append(i)
            i += 1
        arr = to_arrays(rows)
        arr["skipped_indices"] = np.array(skipped, np.int64)
        tmp = p.with_name(p.name + f".{os.getpid()}.tmp.npz")
        np.savez_compressed(tmp, **arr)
        os.replace(tmp, p)
        print(f"[pool] generated K={K} {regime} n={n} in {time.time() - t0:.0f}s", flush=True)
    return dict(np.load(p))


def split_arrays(name: str) -> dict:
    rows = load(name)
    out = {}
    for K in (4, 8, 16):
        for reg in ("near", "far", "mixed"):
            sel = [r for r in rows if r["K"] == K and r["regime"] == reg]
            out[(K, reg)] = to_arrays(sel)
    return out


def batch_tensors(arr, idx, dev):
    t = torch.from_numpy(arr["tokens"][idx].astype(np.int64)).to(dev)
    q = torch.from_numpy(arr["qpos"][idx].astype(np.int64)).to(dev)
    a = torch.from_numpy(arr["ans"][idx].astype(np.int64)).to(dev)
    return t, q, a


def loss_acc(model, t, q, a):
    logits = model(t, q)
    valid = q >= 0
    tgt = (a - VALUE0).clamp(min=0)
    loss = F.cross_entropy(logits[valid], tgt[valid])
    correct = (logits.argmax(-1) == tgt) & valid
    return loss, correct, valid


@torch.no_grad()
def evaluate(model, arr, dev, bs: int = 256) -> dict:
    """Accuracy over supervised queries + per-distance counts (for bins / heatmaps)."""
    model.eval()
    n = arr["tokens"].shape[0]
    corr = np.zeros(251, np.int64)
    tot = np.zeros(251, np.int64)
    loss_sum = 0.0
    for s in range(0, n, bs):
        idx = np.arange(s, min(s + bs, n))
        t, q, a = batch_tensors(arr, idx, dev)
        loss, c, v = loss_acc(model, t, q, a)
        loss_sum += loss.item() * v.sum().item()
        d = torch.from_numpy(arr["dist"][idx].astype(np.int64)).to(dev)
        np.add.at(corr, d[v].cpu().numpy(), c[v].cpu().numpy().astype(np.int64))
        np.add.at(tot, d[v].cpu().numpy(), 1)
    model.train()
    bins = {f"[{a},{b})": float(corr[a:b].sum() / max(tot[a:b].sum(), 1)) if tot[a:b].sum() else None
            for a, b in BINS}
    return {"acc": float(corr.sum() / tot.sum()), "loss": loss_sum / tot.sum(), "n_queries": int(tot.sum()),
            "bins": bins, "per_distance_correct": corr.tolist(), "per_distance_total": tot.tolist()}


def lr_at(step: int, c: dict) -> float:
    peak, warm, total, floor = c["lr"], c["warmup"], c["updates"], c["final_lr_frac"]
    if step < warm:
        return peak * (step + 1) / warm
    frac = (step - warm) / max(total - warm, 1)
    return peak * (1 - (1 - floor) * min(frac, 1.0))


def run_name(arch, K, regime, seed):
    return f"{arch}_K{K}_{regime}_s{seed}"


# ----------------------------------------------------------------------------- jobs
def job_train(cfg, arch: str, K: int, regime: str, seed: int):
    c = cfg["mqar"]
    R = cfg["results_root"]
    name = run_name(arch, K, regime, seed)
    out = f"{R}/mqar/{name}"
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    with Job(out) as job:
        seed_everything(seed)
        model = MQARModel(arch, W=c["window"], Wh=c["hybrid_window"]).to(dev)
        base_params = n_params(MQARModel("dense"))
        opt = torch.optim.AdamW(model.parameters(), lr=c["lr"], weight_decay=c["weight_decay"])
        n_total = c["updates"] * c["batch"]
        tr = pool(K, regime, n_total)
        perm = np.random.default_rng(seed).permutation(n_total)
        dev_arr = split_arrays("mqar_dev")
        curve_path = job.dir / "curve.jsonl"
        if curve_path.exists():
            curve_path.unlink()
        reset_peak()
        t0 = time.perf_counter()
        for step in range(c["updates"]):
            for gp in opt.param_groups:
                gp["lr"] = lr_at(step, c)
            idx = perm[step * c["batch"]:(step + 1) * c["batch"]]
            t, q, a = batch_tensors(tr, idx, dev)
            loss, corr, valid = loss_acc(model, t, q, a)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), c["clip"])
            u = step + 1
            if u % c["log_every"] == 0 or u == 1:
                append_jsonl({"update": u, "train_loss": loss.item(), "train_acc": (corr.sum() / valid.sum()).item(),
                              "lr": lr_at(step, c), "grad_norm": gn.item(), "elapsed_s": time.perf_counter() - t0},
                             curve_path)
            opt.step()
            if u in c["eval_at"]:
                rec = {"update": u, "dev": {}}
                for reg in ("near", "far", "mixed"):
                    e = evaluate(model, dev_arr[(K, reg)], dev)
                    rec["dev"][reg] = {"acc": e["acc"], "loss": e["loss"], "bins": e["bins"]}
                append_jsonl(rec, job.dir / "dev_curve.jsonl")
                print(name, u, {r: round(v["acc"], 3) for r, v in rec["dev"].items()}, flush=True)
        train_s = time.perf_counter() - t0
        torch.save(model.state_dict(), job.dir / "final.pt")
        write_json({"run": name, "arch": arch, "K": K, "regime": regime, "seed": seed, "n_params": n_params(model),
                    "param_ratio_vs_dense": n_params(model) / base_params, "train_seconds": train_s,
                    **peak_mb(), "protocol": {k: c[k] for k in ("lr", "weight_decay", "batch", "updates", "warmup",
                                                                "final_lr_frac", "clip", "eval_at")},
                    "final_checkpoint_rule": "update 4,500 (no development-based selection)",
                    "implementation": "explicit boolean masks + SDPA / masked quadratic linear attention"},
                   job.dir / "train.json")


def job_test(cfg, arch: str, K: int, regime: str, seed: int):
    """Final-test evaluation on all 9 (K, regime) cells; dense models also with a test-time W=64 mask."""
    R = cfg["results_root"]
    c = cfg["mqar"]
    name = run_name(arch, K, regime, seed)
    src = f"{R}/mqar/{name}"
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    with Job(f"{R}/mqar_test/{name}", pull=[src]) as job:
        model = MQARModel(arch, W=c["window"], Wh=c["hybrid_window"]).to(dev)
        model.load_state_dict(torch.load(f"{src}/final.pt", map_location=dev))
        test = split_arrays("mqar_test")
        res = {"run": name, "arch": arch, "trained_K": K, "trained_regime": regime, "seed": seed, "cells": {}}
        for (k, reg), arr in test.items():
            res["cells"][f"K{k}_{reg}"] = evaluate(model, arr, dev)
        if arch == "dense":
            model.set_override("window")
            res["test_time_window_mask"] = {f"K{k}_{reg}": evaluate(model, arr, dev) for (k, reg), arr in test.items()}
            model.set_override(None)
        res["chance_label_space"] = 1 / 64
        res["chance_random_present_value"] = {f"K{k}": 1 / k for k in (4, 8, 16)}
        write_json(res, job.dir / "test.json")
        print(name, {k: round(v["acc"], 3) for k, v in res["cells"].items()}, flush=True)


@torch.no_grad()
def job_sweep(cfg):
    """Forward-only operator sweep with fixed random q, k, v (isolates execution from learnability)."""
    from .mqar_model import head_masks, linear_quadratic

    R = cfg["results_root"]
    c = cfg["mqar"]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    with Job(f"{R}/mqar_sweep") as job:
        rows = []
        B, H, d = c["sweep_B"], 4, 32
        for T in c["sweep_T"]:
            g = torch.Generator(device="cpu").manual_seed(6304 + T)
            q, k, v = (torch.randn(B, H, T, d, generator=g).to(dev) for _ in range(3))
            impls = {
                "dense (is_causal SDPA)": lambda: F.scaled_dot_product_attention(q, k, v, is_causal=True),
                "dense (explicit bool mask)": lambda: F.scaled_dot_product_attention(
                    q, k, v, attn_mask=head_masks("dense", T, H, device=dev)),
                "window W=64 (explicit bool mask)": lambda: F.scaled_dot_product_attention(
                    q, k, v, attn_mask=head_masks("window", T, H, 64, device=dev)),
                "local/dilated (explicit bool mask)": lambda: F.scaled_dot_product_attention(
                    q, k, v, attn_mask=head_masks("local_dilated", T, H, device=dev)),
                "linear (masked quadratic, training form)": lambda: linear_quadratic(q, k, v),
                "linear (chunked recurrent, chunk 256)": lambda: linear_recurrent(q, k, v, 256),
                "hybrid (2 window-32 + 2 linear recurrent)": lambda: torch.cat([
                    F.scaled_dot_product_attention(q[:, :2], k[:, :2], v[:, :2],
                                                   attn_mask=head_masks("hybrid", T, H, Wh=32, device=dev)[:2]),
                    linear_recurrent(q[:, 2:], k[:, 2:], v[:, 2:], 256)], 1),
            }
            for nm, f in impls.items():
                row = {"T": T, "impl": nm, "B": B, "H": H, "d": d}
                try:
                    torch.cuda.empty_cache() if dev == "cuda" else None
                    reset_peak()
                    row["ms"] = time_fn(f, c["sweep_warmup"], c["sweep_reps"])
                    row.update(peak_mb())
                    row["status"] = "ok"
                except torch.cuda.OutOfMemoryError as e:
                    row["status"], row["error"] = "oom", str(e)[:200]
                rows.append(row)
                print(T, nm, row["status"], row.get("ms", {}).get("mean"), flush=True)
        theory = []
        for kind in ("dense", "window", "local_dilated", "linear", "hybrid"):
            theory.append({"arch": kind, **pair_counts(kind, 256, 4, c["window"], c["hybrid_window"]),
                           **state_bytes(kind, 256, 4, 32, c["window"], c["hybrid_window"])})
        write_json({"sweep": rows, "theory_T256": theory,
                    "note": "explicit masks are dense [T,T] tensors: measured memory is not that of a sparse kernel"},
                   job.dir / "sweep.json")


def job_group(cfg, arch: str, K: int, regime: str, test: bool):
    """Train (and test) every seed of one (arch, K, regime) configuration; per-seed DONE markers resume."""
    from common.jobs import is_done
    from common.store import Store

    st = Store()
    R = cfg["results_root"]
    for seed in cfg["mqar"]["seeds"]:
        n = run_name(arch, K, regime, seed)
        if not is_done(f"{R}/mqar/{n}", st):
            job_train(cfg, arch, K, regime, seed)
        if test and not is_done(f"{R}/mqar_test/{n}", st):
            job_test(cfg, arch, K, regime, seed)
    tag = f"{arch}_K{K}_{regime}"
    with Job(f"{R}/mqar_group/{tag}{'' if test else '_train'}"):
        pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("job", choices=["train", "test", "sweep", "group", "group_test"])
    ap.add_argument("--arch")
    ap.add_argument("--k", type=int)
    ap.add_argument("--regime")
    ap.add_argument("--seed", type=int)
    a = ap.parse_args()
    cfg = load_config(a.config)
    gate = lambda: (a.arch != "hybrid") or (ROOT / cfg["mqar"]["b3_prediction_file"]).exists()
    blocked = (f"B3 test evaluation blocked: write the prediction to {cfg['mqar']['b3_prediction_file']} "
               "(committed) before opening final-test results")
    if a.job == "train":
        job_train(cfg, a.arch, a.k, a.regime, a.seed)
    elif a.job == "test":
        if not gate():
            raise SystemExit(blocked)
        job_test(cfg, a.arch, a.k, a.regime, a.seed)
    elif a.job == "group":
        job_group(cfg, a.arch, a.k, a.regime, test=a.arch != "hybrid")
    elif a.job == "group_test":
        if not gate():
            raise SystemExit(blocked)
        job_group(cfg, a.arch, a.k, a.regime, test=True)
    else:
        job_sweep(cfg)


if __name__ == "__main__":
    main()
