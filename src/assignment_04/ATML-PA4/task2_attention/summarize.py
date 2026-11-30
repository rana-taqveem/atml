"""Collect Task 2 evidence (CPU only): tables, bootstrap CIs, figures, numbers-only fact sheet.

    python -m task2_attention.summarize --config configs/task2.yaml
"""
from __future__ import annotations

import argparse
import glob
import os

import numpy as np
import pandas as pd

from common import plotting as P
from common.jobs import Job
from common.stats import bootstrap_mean, paired_bootstrap_mean
from common.store import Store
from common.utils import load_config, read_json, read_jsonl, rel, write_json


# ----------------------------------------------------------------------------- Part A
def part_a(R, out, figdir):
    import matplotlib.pyplot as plt

    p = rel(R) / "ops/ops.jsonl"
    if not p.exists():
        return
    rows = read_jsonl(p)
    flat = []
    for r in rows:
        f = {k: r[k] for k in ("L", "dtype", "impl", "status", "reference")}
        if r["status"] == "ok":
            f.update({"out_max_abs": r["out_err"]["max_abs"], "out_rel": r["out_err"]["rel_fro"],
                      "dq_rel": r["dq_err"]["rel_fro"], "dk_rel": r["dk_err"]["rel_fro"], "dv_rel": r["dv_err"]["rel_fro"],
                      "dq_max_abs": r["dq_err"]["max_abs"],
                      "fwd_ms": r["fwd_ms"]["mean"], "fwd_ms_std": r["fwd_ms"]["std"],
                      "fwdbwd_ms": r["fwdbwd_ms"]["mean"], "fwdbwd_ms_std": r["fwdbwd_ms"]["std"],
                      "reps": r["fwd_ms"]["reps"],
                      "fwd_peak_alloc_MB": r["fwd_peak"]["peak_allocated_mb"],
                      "fwd_peak_reserved_MB": r["fwd_peak"]["peak_reserved_mb"],
                      "fwdbwd_peak_alloc_MB": r["fwdbwd_peak"]["peak_allocated_mb"],
                      "fwdbwd_peak_reserved_MB": r["fwdbwd_peak"]["peak_reserved_mb"]})
        else:
            f["error"] = r.get("error", "")[:160]
        flat.append(f)
    df = pd.DataFrame(flat)
    df.to_csv(out / "a_ops.csv", index=False)
    df.pivot_table(index=["impl", "dtype"], columns="L", values="status", aggfunc="first").to_csv(out / "a_status.csv")
    s = read_json(rel(R) / "ops/summary.json")
    write_json({"backends": s["backends"], "edge_cases": s["edge_cases"], "device": s["env"].get("device")},
               out / "a_backends_edge_cases.json")
    P.setup()
    ok = df[df.status == "ok"]
    impls = list(df.impl.unique())
    cmap = P.color_map(impls, neutral=("dense",))
    fig, ax = plt.subplots(1, 3, figsize=(P.TEXT_WIDTH, 2.6), layout="constrained")
    for dt, ls in (("fp16", "-"), ("fp32", "--")):
        for im in impls:
            d = ok[(ok.impl == im) & (ok.dtype == dt)].sort_values("L")
            if d.empty:
                continue
            lab = im if dt == "fp16" else None
            ax[0].plot(d.L, d.fwd_ms, ls, color=cmap[im], label=lab, marker="o", ms=2)
            ax[1].plot(d.L, d.fwdbwd_ms, ls, color=cmap[im], marker="o", ms=2)
            ax[2].plot(d.L, d.fwdbwd_peak_alloc_MB, ls, color=cmap[im], marker="o", ms=2)
    for a, t in zip(ax, ("forward (ms)", "fwd + bwd (ms)", "peak alloc. fwd+bwd (MB)")):
        a.set_xscale("log", base=2)
        a.set_yscale("log")
        a.set_title(t, fontsize=7)
        a.tick_params(labelsize=6)
    for a in ax:
        a.set_xlabel("sequence length L", fontsize=6.5)
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside lower center", ncol=4, fontsize=5.5,
               title="solid FP16, dashed FP32 · B=2, H=4, d=64 · 10 warmed repetitions", title_fontsize=5.5)
    P.save(fig, f"{figdir}/a_latency_memory")


# ----------------------------------------------------------------------------- Part B
def part_b(R, cfg, out, figdir):
    import matplotlib.pyplot as plt

    tests = [read_json(p) for p in sorted(glob.glob(str(rel(R) / "mqar_test/*/test.json")))]
    trains = {read_json(p)["run"]: read_json(p) for p in glob.glob(str(rel(R) / "mqar/*/train.json"))}
    if not tests:
        return
    rows = []
    for t in tests:
        for cell, e in t["cells"].items():
            K, reg = cell.split("_")
            rows.append({"run": t["run"], "arch": t["arch"], "trained_K": t["trained_K"],
                         "trained_regime": t["trained_regime"], "seed": t["seed"], "eval_K": int(K[1:]),
                         "eval_regime": reg, "acc": e["acc"], "loss": e["loss"], "n_queries": e["n_queries"],
                         **{f"bin_{k}": v for k, v in e["bins"].items()}, "mask": "trained"})
        for cell, e in (t.get("test_time_window_mask") or {}).items():
            K, reg = cell.split("_")
            rows.append({"run": t["run"], "arch": "dense+test-time W=64", "trained_K": t["trained_K"],
                         "trained_regime": t["trained_regime"], "seed": t["seed"], "eval_K": int(K[1:]),
                         "eval_regime": reg, "acc": e["acc"], "loss": e["loss"], "n_queries": e["n_queries"],
                         **{f"bin_{k}": v for k, v in e["bins"].items()}, "mask": "test-time window"})
    df = pd.DataFrame(rows)
    df.to_csv(out / "b_test_all_cells.csv", index=False)
    own = df[df.eval_K == df.trained_K]
    agg = own.groupby(["arch", "trained_K", "trained_regime", "eval_regime"]).acc.agg(["mean", "std", "count"])
    agg.reset_index().to_csv(out / "b_accuracy_own_K.csv", index=False)
    bins = [c for c in df.columns if c.startswith("bin_")]
    own.groupby(["arch", "trained_K", "trained_regime", "eval_regime"])[bins].mean().reset_index().to_csv(
        out / "b_accuracy_bins.csv", index=False)
    tr = pd.DataFrame([{k: v for k, v in t.items() if k in ("run", "arch", "K", "regime", "seed", "n_params",
                                                            "param_ratio_vs_dense", "train_seconds",
                                                            "peak_allocated_gb")} for t in trains.values()])
    tr.to_csv(out / "b_training.csv", index=False)
    sw = rel(R) / "mqar_sweep/sweep.json"
    if sw.exists():
        s = read_json(sw)
        pd.DataFrame(s["theory_T256"]).to_csv(out / "b_theory_T256.csv", index=False)
        pd.DataFrame([{"T": r["T"], "impl": r["impl"], "status": r["status"], "ms": (r.get("ms") or {}).get("mean"),
                       "ms_std": (r.get("ms") or {}).get("std"), "peak_alloc_MB": r.get("peak_allocated_mb")}
                      for r in s["sweep"]]).to_csv(out / "b_inference_sweep.csv", index=False)
    # learning curves
    P.setup()
    archs = sorted(df.arch.unique())
    cmap = P.color_map(archs)
    runs = sorted({(t["arch"], t["trained_K"], t["trained_regime"]) for t in tests} |
                  {(v["arch"], v["K"], v["regime"]) for v in trains.values()})
    nc = 4
    nr = int(np.ceil(len(runs) / nc))
    fig, axes = plt.subplots(nr, nc, figsize=(P.TEXT_WIDTH, 1.3 * nr), sharex=True, sharey=True, squeeze=False,
                             layout="constrained")
    for ax, (arch, K, reg) in zip(axes.flat, runs):
        for j, seed in enumerate(cfg["mqar"]["seeds"]):
            d = rel(R) / f"mqar/{arch}_K{K}_{reg}_s{seed}"
            c = read_jsonl(d / "curve.jsonl")
            dv = read_jsonl(d / "dev_curve.jsonl")
            if len(c) >= 5:   # per-batch train accuracy, centred moving average over 5 logged points
                y = np.convolve([r["train_acc"] for r in c], np.ones(5) / 5, mode="valid")
                ax.plot([r["update"] for r in c][2:-2], y, color=P.SERIES[j], lw=0.6, alpha=0.55)
            if dv:
                ax.plot([r["update"] for r in dv], [r["dev"][reg]["acc"] for r in dv], "o--", color=P.SERIES[j],
                        ms=2.2, lw=0.7, label=f"seed {seed}")
        ax.axhline(1 / K, color=P.NEUTRAL, lw=0.6, ls=":")
        ax.set_title(("B3 " if arch == "hybrid" else "") + f"{arch.replace('_', '/')} K={K} {reg}", fontsize=6)
        ax.set_ylim(-0.02, 1.04)
        ax.tick_params(labelsize=5)
    for ax in axes.flat[len(runs):]:
        ax.axis("off")
    fig.supylabel("accuracy", fontsize=6.5)
    h, l = axes.flat[0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside lower center", ncol=3, fontsize=5.5,
               title="x: optimizer update · thin lines: train accuracy (smoothed) · markers: dev accuracy on the "
                     "training regime · dotted: 1/K", title_fontsize=5.5)
    P.save(fig, f"{figdir}/b_learning_curves")
    # distance-by-load heatmaps (pooled over the three regimes and seeds), one panel per trained run
    edges = list(range(0, 257, 16))
    fig, axes = plt.subplots(nr, nc, figsize=(P.TEXT_WIDTH, 1.15 * nr), sharex=True, sharey=True, squeeze=False,
                             layout="constrained")
    for ax, (arch, K, reg) in zip(axes.flat, runs):
        H = np.full((3, len(edges) - 1), np.nan)
        for i, ek in enumerate((4, 8, 16)):
            corr = np.zeros(251)
            tot = np.zeros(251)
            for t in tests:
                if (t["arch"], t["trained_K"], t["trained_regime"]) != (arch, K, reg):
                    continue
                for r2 in ("near", "far", "mixed"):
                    e = t["cells"][f"K{ek}_{r2}"]
                    corr += np.array(e["per_distance_correct"])
                    tot += np.array(e["per_distance_total"])
            for b in range(len(edges) - 1):
                a, z = edges[b], min(edges[b + 1], 251)
                if tot[a:z].sum():
                    H[i, b] = corr[a:z].sum() / tot[a:z].sum()
        im = ax.imshow(H, aspect="auto", vmin=0, vmax=1, cmap="viridis", extent=[0, 256, 2.5, -0.5])
        ax.set_yticks([0, 1, 2], ["K4", "K8", "K16"], fontsize=5)
        ax.axvline(126.5, color="w", lw=0.6, ls=":")
        ax.set_title(("B3 " if arch == "hybrid" else "") + f"{arch.replace('_', '/')} K={K} {reg}", fontsize=5.5)
        ax.tick_params(labelsize=5)
        ax.grid(False)
        if np.isnan(H).all():
            ax.text(128, 1, "no test results yet", ha="center", va="center", fontsize=5.5, color=P.NEUTRAL)
    for ax in axes.flat[len(runs):]:
        ax.axis("off")
    fig.colorbar(im, ax=axes, shrink=0.6, label="test accuracy (seeds and regimes pooled)")
    fig.supxlabel("source-query distance (16-token bins); dotted: 2(W-1)=126, reach of two W=64 layers", fontsize=6.5)
    fig.supylabel("evaluated K", fontsize=6.5)
    P.save(fig, f"{figdir}/b_distance_heatmaps")


# ----------------------------------------------------------------------------- Part C
PRINCIPAL = [("evict_question_aware", "evict_sink_recent"), ("int4_channel_k", "int4_token"),
             ("hybrid_fp16_int2", "evict_question_aware"), ("hybrid_fp16_int2", "int4_channel_k"),
             ("int4_channel_k", "evict_question_aware")]


def part_c(R, out, figdir):
    p = rel(R) / "kv_eval/per_prompt.jsonl"
    if not p.exists():
        return
    df = pd.DataFrame(read_jsonl(p))
    df.drop(columns=[c for c in ("bytes_detail",) if c in df], errors="ignore").to_csv(out / "c_per_prompt.csv", index=False)
    metrics = ["exact_match", "answer_nll_mean", "post_prefill_kl", "tf_kl_mean", "evidence_retained",
               "fraction_fp16_bytes", "ctx_bytes", "k_rel_err", "v_rel_err"]
    rows = []
    for m, d in df.groupby("method", sort=False):
        r = {"method": m, "n_prompts": len(d)}
        for k in metrics:
            if k in d and d[k].notna().any():
                r[k] = d[k].mean()
        r["exact_match_ci"] = bootstrap_mean(d.exact_match.values)
        rc = d[d.ref_correct == 1]
        r["exact_match_given_ref_correct"] = rc.exact_match.mean() if len(rc) else None
        r["n_ref_correct"] = len(rc)
        rows.append(r)
    write_json(rows, out / "c_matched_budget_table.json")
    pd.DataFrame([{k: v for k, v in r.items() if k != "exact_match_ci"} for r in rows]).to_csv(
        out / "c_matched_budget_table.csv", index=False)
    # paired bootstrap over prompts for principal differences
    piv = {k: df.pivot(index="id", columns="method", values=k) for k in ("exact_match", "answer_nll_mean")}
    ci = []
    for a, b in PRINCIPAL:
        if a in piv["exact_match"] and b in piv["exact_match"]:
            for k in piv:
                x = piv[k][a].values
                y = piv[k][b].values
                r = paired_bootstrap_mean(x, y, 10000)
                scale = 100 if k == "exact_match" else 1
                ci.append({"a": a, "b": b, "metric": k + (" (pp)" if scale == 100 else ""), "diff": scale * r["diff"],
                           "lo": scale * r["lo"], "hi": scale * r["hi"], "n_prompts": r["n_units"],
                           "n_resamples": r["n_resamples"]})
    pd.DataFrame(ci).to_csv(out / "c_bootstrap.csv", index=False)
    # breakdowns (descriptive; 10 prompts per grid cell)
    for fac in ("target_tokens", "position", "distractors"):
        df.pivot_table(index="method", columns=fac, values="exact_match", aggfunc="mean").to_csv(
            out / f"c_by_{fac}.csv")
        df.pivot_table(index="method", columns=fac, values="evidence_retained", aggfunc="mean").to_csv(
            out / f"c_evidence_by_{fac}.csv")
    sysm = df.groupby(["method", "target_tokens"])[["prefill_s", "score_s", "compress_s", "suffix_s", "decode_s",
                                                    "n_generated", "prefill_peak_alloc_mb", "decode_peak_alloc_mb",
                                                    "ctx_bytes", "decode_time_bytes", "Lc"]].mean()
    sysm["decode_ms_per_token"] = 1000 * sysm.decode_s / sysm.n_generated.clip(lower=1)
    sysm.reset_index().to_csv(out / "c_systems.csv", index=False)
    b = rel(R) / "kv_bench/bench.json"
    if b.exists():
        rows = []
        for r in read_json(b)["rows"]:
            if "oom" in r:
                rows.append({"B": r["B"], "target_tokens": r["target_tokens"], "status": "oom"})
                continue
            rows.append({"B": r["B"], "L": r["L"], "target_tokens": r["target_tokens"],
                         "serialized_MB": r["serialized_bytes"] / 2**20, "formula_MB": r["formula_bytes_M4"] / 2**20,
                         "fp16_MB": r["fp16_bytes"] / 2**20, "pack_ms": r["pack_ms"]["mean"],
                         "unpack_ms": r["unpack_ms"]["mean"], "decode_fp16_ms": r["decode_step_fp16_ms"]["mean"],
                         "decode_packed_ms": r["decode_step_packed_ms"]["mean"],
                         "decode_fp16_peak_MB": r["decode_fp16_peak"]["peak_allocated_mb"],
                         "decode_packed_peak_MB": r["decode_packed_peak"]["peak_allocated_mb"],
                         "reps": r["pack_ms"]["reps"], "roundtrip_max_abs": r["roundtrip_max_abs_vs_fakequant"]})
        pd.DataFrame(rows).to_csv(out / "c_bench.csv", index=False)
    v = rel(R) / "kv_validate/validation.json"
    if v.exists():
        vv = read_json(v)
        write_json({k: vv[k] for k in vv if k != "cases"} | {"cases": [{k: c[k] for k in c if k != "ref_generation"}
                                                                      for c in vv["cases"]]}, out / "c_validation.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    a = ap.parse_args()
    cfg = load_config(a.config)
    R = cfg["results_root"]
    figdir = "report/figures/task2" if R == "results/task2" else f"{R}/figures"
    st = Store()
    for sub in ("ops", "mqar", "mqar_test", "mqar_sweep", "kv_validate", "kv_eval", "kv_bench"):
        st.pull(f"{R}/{sub}")
    with Job(f"{R}/summary") as job:
        part_a(R, job.dir, figdir)
        part_b(R, cfg, job.dir, figdir)
        part_c(R, job.dir, figdir)
        write_json({"b3_test_included": bool(glob.glob(str(rel(R) / "mqar_test/hybrid_*/test.json")))},
                   job.dir / "b3_included.json")
        if rel(figdir).exists():
            job.push(figdir)   # figures live outside the job dir: upload them before the DONE marker
        print("summary written to", job.dir)


if __name__ == "__main__":
    main()
