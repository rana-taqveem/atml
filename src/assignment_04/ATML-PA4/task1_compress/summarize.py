"""Collect Task 1 evidence into tables, figures and a numbers-only fact sheet (CPU only).

    python -m task1_compress.summarize --config configs/task1.yaml

Outputs (results_root/summary/): quality_table.csv, bootstrap.csv, resources.csv, budget_checks.csv,
calibration_vs_heldout.csv, selection_candidates.csv, allocation_maps.csv, overlap.csv,
qualitative_hellaswag.json, facts.md; figures in report/figures/task1/.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from common import plotting as P
from common.jobs import Job
from common.stats import paired_bootstrap_mean, paired_bootstrap_ppl
from common.utils import load_config, read_json, read_jsonl, rel, write_json

SUITES = ("wikitext2_test", "c4_validation")


def family(name):
    return {"fp": "FP16", "p1": "P1 magnitude", "p2": "P2 Wanda", "p3": "P3 non-uniform", "q1": "Q1 uniform",
            "q2": "Q2 AWQ", "q3": "Q3 mixed"}[name[:2]] + (" 2:4" if "_24" in name else "")


def load_conditions(R):
    out = {}
    for d in sorted((rel(R) / "conditions").glob("*/summary.json")):
        name = d.parent.name
        s = read_json(d)
        s["_ppl"] = read_json(d.parent / "ppl_windows.json")
        s["_hs"] = {r["order"]: r for r in read_jsonl(d.parent / "hellaswag_per_example.jsonl")}
        le = d.parent / "layer_errors.jsonl"
        s["_err"] = read_jsonl(le) if le.exists() else []
        out[name] = s
    return out


def hs_paired(a, b, key="correct_norm"):
    common = sorted(set(a) & set(b))
    return [a[k][key] for k in common], [b[k][key] for k in common], len(common)


def quality_table(C):
    fp = C["fp16"]
    rows = []
    for n, s in C.items():
        q = s["quality"]
        st = s["storage"]
        r = {"condition": n, "family": family(n), "sparsity": s["spec"].get("sparsity"),
             "bits": s["spec"].get("bits"), "budget_bits": s["spec"].get("budget_bits")}
        for su in SUITES:
            r[f"{su}_ppl"] = q[su]["ppl"]
            r[f"{su}_mean_nll"] = q[su]["mean_nll"]
            r[f"{su}_N"] = q[su]["N"]
            r[f"{su}_dppl_vs_fp16"] = q[su]["ppl"] - fp["quality"][su]["ppl"]
        hs = q["hellaswag"]
        r.update({"hs_subset": hs["subset"], "hs_n": hs["n"], "hs_acc": hs["acc"], "hs_acc_norm": hs["acc_norm"]})
        a, b, k = hs_paired(s["_hs"], fp["_hs"])
        r["hs_acc_norm_paired_dpp_vs_fp16"] = 100 * (np.mean(a) - np.mean(b))
        a, b, _ = hs_paired(s["_hs"], fp["_hs"], "correct")
        r["hs_acc_paired_dpp_vs_fp16"] = 100 * (np.mean(a) - np.mean(b))
        r["hs_paired_n"] = k
        r["storage_total_bytes"] = st["total_bytes"]
        r["storage_eligible_bytes"] = st["eligible_bytes"]
        r["storage_format"] = st["format"]
        r["bits_per_eligible_weight"] = st.get("bits_per_eligible_weight", st.get("bits_per_eligible_weight_incl_metadata"))
        r["nominal_bits"] = st.get("nominal_bits_per_eligible_weight", 16.0 if n == "fp16" else None)
        r["achieved_sparsity"] = st.get("sparsity")
        r["mean_layer_rel_err"] = float(np.mean([e["rel_err"] for e in s["_err"]])) if s["_err"] else 0.0
        rows.append(r)
    return pd.DataFrame(rows)


def bootstrap_table(C, n=10000):
    pairs = [("p3_s50", "p2_s50"), ("p3_s75", "p2_s75"), ("q3_int4", "q2_b4"), ("q3_int3", "q2_b3")]
    pairs += [(c, "fp16") for c in C if c != "fp16"]
    rows = []
    for a, b in pairs:
        if a not in C or b not in C:
            continue
        for su in SUITES:
            A, B = C[a]["_ppl"][su], C[b]["_ppl"][su]
            r = paired_bootstrap_ppl(A["nll_sum"], A["n_tokens"], B["nll_sum"], B["n_tokens"], n)
            rows.append({"a": a, "b": b, "metric": f"{su}_ppl", **r})
        for key in ("correct_norm", "correct"):
            x, y, k = hs_paired(C[a]["_hs"], C[b]["_hs"], key)
            r = paired_bootstrap_mean(x, y, n)
            rows.append({"a": a, "b": b, "metric": f"hellaswag_{'acc_norm' if key == 'correct_norm' else 'acc'}_pp",
                         "diff": 100 * r["diff"], "lo": 100 * r["lo"], "hi": 100 * r["hi"], "n_units": k,
                         "n_resamples": n})
    return pd.DataFrame(rows)


def _lat(res: dict, std: bool = False) -> dict:
    out = {}
    for k, v in res.items():
        if not isinstance(v, dict) or not (k.startswith("prefill_") or k.startswith("decode_")):
            continue
        out[f"{k}_ms"] = v["mean"]
        if std:
            out[f"{k}_std"] = v["std"]
        out[f"{k}_peak_alloc_MB"] = v.get("peak_allocated_mb")
        out[f"{k}_reps"] = v["reps"]
        if k.startswith("decode_"):
            out["decode_ms_per_tok"] = v["ms_per_token"]
    return out


def resources_table(C, R):
    rows = []
    for n, s in C.items():
        res = s["resources"]
        st = s["storage"]
        rows.append({"condition": n, "storage_total_MB": st["total_bytes"] / 2**20,
                     "eligible_MB": st["eligible_bytes"] / 2**20, "format": st["format"],
                     "nonzero": st.get("nonzero"), "compress_wall_s": s["compress_wall_s"],
                     **{f"phase_{k}": v for k, v in s.get("phase_seconds", {}).items()},
                     "compress_peak_alloc_MB": s["compress_peak"].get("peak_allocated_mb"),
                     **_lat(res), "kernel": res["kernel"], "timed_while_other_gpu_busy": True})
    df = pd.DataFrame(rows)
    ex = rel(R) / "resources_exclusive" / "resources.json"
    exc = None
    if ex.exists():
        e = read_json(ex)
        exc = pd.DataFrame([{"path": k, **_lat(v, std=True)} for k, v in e.items()])
    return df, exc


def budget_checks(C):
    rows = []
    for n, s in C.items():
        if "sparsity_check" in s:
            rows.append({"condition": n, "check": "eligible zeros vs target", **s["sparsity_check"]})
        if n.startswith("q3"):
            bb = s["spec"]["budget_bits"]
            ref = C.get(f"q2_b{bb}")
            rows.append({"condition": n, "check": f"total packed bytes <= Q2-INT{bb}",
                         "q3_total_bytes": s["storage"]["total_bytes"],
                         "q2_total_bytes": ref["storage"]["total_bytes"] if ref else None,
                         "ok": (s["storage"]["total_bytes"] <= ref["storage"]["total_bytes"]) if ref else None,
                         "q3_eligible_bytes": s["storage"]["eligible_bytes"],
                         "knapsack_budget_eligible": s["q3_choice"]["budget"]})
        if "awq_fp_rescaling_check" in s:
            rows.append({"condition": n, "check": "AWQ FP rescaling preserves outputs (before rounding)",
                         **s["awq_fp_rescaling_check"]})
    return pd.DataFrame(rows)


def overlap_table(C):
    rows = []
    for n, s in C.items():
        if not n.startswith("p2_s"):
            continue
        det = read_json(rel(s["_dir"]) / "block_detail.json") if "_dir" in s else None
        if det is None:
            continue
        for blk in det:
            for p, rec in blk["prune"].items():
                rows.append({"condition": n, "sparsity": s["spec"]["sparsity"], "block": blk["block"], "proj": p,
                             "mag_wanda_overlap": rec.get("mag_wanda_overlap"),
                             "score_q50": (rec.get("score_quantiles") or [None] * 3)[2],
                             "xnorm_q50": (rec.get("xnorm_quantiles") or [None] * 3)[2],
                             "xnorm_q99": (rec.get("xnorm_quantiles") or [None] * 5)[4]})
    return pd.DataFrame(rows)


def layer_errors(C):
    rows = []
    for n, s in C.items():
        for e in s["_err"]:
            rows.append({"condition": n, **e})
    return pd.DataFrame(rows)


def qualitative(C, R, k=3):
    from common.data import load
    from task1_compress.evaluate import hellaswag_doc

    ex = {r["order"]: r for r in load("hellaswag")}
    conds = [c for c in C if c != "fp16"]
    shared = sorted(set.intersection(*[set(C[c]["_hs"]) for c in C]))
    fp = C["fp16"]["_hs"]
    flips = {o: sum(C[c]["_hs"][o]["correct_norm"] != fp[o]["correct_norm"] for c in conds) for o in shared}
    lost = sorted([o for o in shared if fp[o]["correct_norm"]], key=lambda o: (-flips[o], o))[:k]
    gained = sorted([o for o in shared if not fp[o]["correct_norm"]], key=lambda o: (-flips[o], o))[:k]
    control = shared[:2]
    rule = (f"From the {len(shared)} HellaSwag IDs scored by every condition: the {k} FP16-correct examples "
            f"with the most acc_norm flips across conditions, the {k} FP16-wrong examples with the most flips, "
            "and the first 2 IDs as controls (ties broken by ID).")
    items = []
    for tag, ids in (("fp16_correct_most_flips", lost), ("fp16_wrong_most_flips", gained), ("control", control)):
        for o in ids:
            d = hellaswag_doc(ex[o]["example"])
            items.append({"tag": tag, "order": o, "query": d["query"], "endings": d["choices"], "gold": d["gold"],
                          "n_flips": flips[o],
                          "per_condition": {c: {"ll": C[c]["_hs"][o]["ll"],
                                                "ll_per_char": (np.array(C[c]["_hs"][o]["ll"]) /
                                                                np.array(C[c]["_hs"][o]["char_len"])).round(4).tolist(),
                                                "pred_norm": C[c]["_hs"][o]["pred_norm"],
                                                "correct_norm": C[c]["_hs"][o]["correct_norm"]} for c in C}})
    return {"selection_rule": rule, "items": items}


# ----------------------------------------------------------------------------- figures
def _fam_label(f):
    # Q3 is a budgeted allocation; with the exact-byte knapsack it chose a uniform width at both budgets,
    # so "mixed" would misdescribe the plotted points (the CSV keeps the family key unchanged).
    return "Q3 allocated" if f.startswith("Q3") else f


def figures(C, Q, R, figdir):
    import matplotlib.pyplot as plt

    P.setup()
    # (1) quality vs actual stored bytes, pruning and quantization separated
    fig, axes = plt.subplots(1, 2, figsize=(P.TEXT_WIDTH, 2.7), layout="constrained")
    fams = [f for f in Q["family"].unique() if f != "FP16"]
    cmap = P.color_map(fams)
    for ax, metric, lab in ((axes[0], "wikitext2_test_ppl", "WikiText-2 PPL"), (axes[1], "hs_acc_norm", "HellaSwag acc_norm")):
        hs = metric.startswith("hs_")
        for f in fams:
            d = Q[Q.family == f].sort_values("storage_total_bytes")
            mk = "o" if "P" in f else "s"
            if f.startswith("Q3"):  # can coincide with Q2: draw as large hollow diamonds on top, no line
                ax.plot(d.storage_total_bytes / 2**30, d[metric], ls="none", marker="D", ms=6, mfc="none",
                        mew=1.0, color=cmap[f], label=None if hs else _fam_label(f), zorder=6)
                continue
            if hs:  # HellaSwag subsets differ in difficulty: never join a first-512 point to a full-2000 point
                for sub, fill in (("full_", cmap[f]), ("first_", "none")):
                    dd = d[d.hs_subset.str.startswith(sub)]
                    # first-512 points are markers only: linestyle "none", not lw=0 (a zero-width dashed
                    # line scales the dash pattern to all zeros, which newer matplotlib rejects)
                    ls = ("-" if "P" in f else "--") if sub == "full_" else "none"
                    ax.plot(dd.storage_total_bytes / 2**30, dd[metric], marker=mk, ls=ls,
                            color=cmap[f], mfc=fill, ms=3, lw=1)
            else:
                ax.plot(d.storage_total_bytes / 2**30, d[metric], mk + ("-" if "P" in f else "--"), color=cmap[f],
                        label=_fam_label(f), ms=3)
        b = Q[Q.condition == "fp16"].iloc[0]
        ax.scatter([b.storage_total_bytes / 2**30], [b[metric]], color=P.NEUTRAL, marker="*", s=40,
                   label=None if hs else "FP16", zorder=5)
        ax.set_ylabel(lab)
        ax.set_xlabel("stored size (GiB)")
    axes[0].set_yscale("log")
    axes[1].set_title("filled: full 2,000 IDs (joined) · hollow: first 512 IDs", fontsize=6)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside lower center", ncol=4, fontsize=6)
    P.save(fig, f"{figdir}/tradeoff_bytes")
    # (2) sensitivity measures and final allocation maps
    sel_p3 = rel(R) / "selection/p3/choice.json"
    sel_q3 = rel(R) / "selection/q3/choice.json"
    if sel_p3.exists() and sel_q3.exists():
        p3, q3 = read_json(sel_p3), read_json(sel_q3)
        probe = read_json(rel(R) / "sensitivity/prune_probe/probe.json")
        qprobe = read_json(rel(R) / "sensitivity/quant_probe/probe.json")
        owl = read_json(rel(R) / "calib_dense/summary.json")["owl_outlier_ratio"]
        fig, ax = plt.subplots(2, 2, figsize=(P.TEXT_WIDTH, 4.0), layout="constrained")
        L = len(owl)
        x = np.arange(L)
        for j, s in enumerate(sorted({r["sparsity"] for r in probe["rows"]})):
            ax[0, 0].plot(x, [r["delta_nll"] for r in probe["rows"] if r["sparsity"] == s], "o-", ms=2,
                          color=P.SERIES[j], label=f"probe s={s}")
        ax[0, 0].set_yscale("log")
        ax[0, 0].set_ylabel("ΔNLL (calib)\none block pruned")
        a2 = ax[0, 0].twinx()
        a2.spines["right"].set_visible(True)
        a2.grid(False)
        a2.plot(x, owl, color=P.NEUTRAL, lw=1, label="OWL outlier ratio (right)")
        a2.set_ylabel("OWL outlier ratio", color=P.NEUTRAL)
        a2.tick_params(axis="y", colors=P.NEUTRAL)
        h1, l1 = ax[0, 0].get_legend_handles_labels()
        h2, l2 = a2.get_legend_handles_labels()
        ax[0, 0].legend(h1 + h2, l1 + l2, fontsize=5.5, loc="upper center")
        for j, (t, ch) in enumerate(sorted(p3.items())):
            ax[0, 1].step(x, ch["block_sparsity"], where="mid", color=P.SERIES[j],
                          label=f"P3 {float(t):.0%} ({ch['measure']}, λ={ch['lambda']})")
            ax[0, 1].axhline(float(t), color=P.SERIES[j], ls=":", lw=0.8)
        ax[0, 1].set_ylabel("block sparsity")
        ax[0, 1].set_ylim(0, 0.95)
        ax[0, 1].legend(fontsize=5.5, loc="lower center")
        for j, b in enumerate(sorted({r["bits"] for r in qprobe["rows"]})):
            ax[1, 0].plot(x, [max(r["delta_nll"], 1e-5) for r in qprobe["rows"] if r["bits"] == b], "o-", ms=2,
                          color=P.SERIES[j], label=f"INT{b}")
        ax[1, 0].set_yscale("log")
        ax[1, 0].set_ylabel("ΔNLL (calib), one block\nquantized (floor $10^{-5}$)")
        ax[1, 0].set_xlabel("block")
        ax[1, 0].legend(fontsize=5.5, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.13))
        for j, (t, ch) in enumerate(sorted(q3.items())):
            ax[1, 1].step(x, ch["block_bits"], where="mid", color=P.SERIES[j], label=f"Q3 ≤ INT{t} bytes ({ch['measure']})")
        ax[1, 1].set_ylabel("bits")
        ax[1, 1].set_yticks([2, 3, 4, 8])
        ax[1, 1].set_xlabel("block")
        ax[1, 1].set_ylim(1.7, 8.3)
        ax[1, 1].legend(fontsize=5.5, loc="upper right")
        P.save(fig, f"{figdir}/sensitivity_allocation")
    # (3) calibration criterion vs held-out quality
    fig, ax = plt.subplots(figsize=(P.SINGLE_COL, 2.3), layout="constrained")
    d = Q[Q.condition != "fp16"]
    for f in fams:
        dd = d[d.family == f]
        if f.startswith("Q3"):  # hollow and larger so a coinciding Q2 point stays visible underneath
            ax.scatter(dd.mean_layer_rel_err, dd.wikitext2_test_ppl, facecolors="none", edgecolors=cmap[f],
                       marker="D", s=30, linewidths=1.0, label=_fam_label(f), zorder=6)
        else:
            ax.scatter(dd.mean_layer_rel_err, dd.wikitext2_test_ppl, color=cmap[f], s=10, label=f)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("mean projection output rel. error (calibration)")
    ax.set_ylabel("WikiText-2 PPL")
    ax.legend(fontsize=5.5)
    P.save(fig, f"{figdir}/calib_err_vs_ppl")


PROJ = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def fig_rq1(ov: pd.DataFrame, le: pd.DataFrame, figdir: str, sparsity: float = 0.5):
    """Magnitude vs Wanda: mask overlap and input-activation norms per projection, layer error per block."""
    import matplotlib.pyplot as plt

    if ov.empty or le.empty:
        return
    P.setup()
    fig, ax = plt.subplots(1, 3, figsize=(P.TEXT_WIDTH, 2.3), layout="constrained")
    sp = sorted(ov.sparsity.unique())
    m = ov.groupby(["proj", "sparsity"]).mag_wanda_overlap.mean().unstack().reindex(PROJ)
    w = 0.6 / len(sp)
    for j, s in enumerate(sp):  # points, not bars: the values sit in a narrow band far from zero
        ax[0].plot(np.arange(len(PROJ)) + (j - (len(sp) - 1) / 2) * w, m[s].values, "o", ms=3.5, color=P.SERIES[j],
                   label=f"{s:.0%}")
    ax[0].set_xticks(range(len(PROJ)), [p.replace("_proj", "") for p in PROJ], rotation=90)
    ax[0].set_ylabel("Wanda-pruned weights also\npruned by magnitude (fraction)")
    ax[0].legend(title="sparsity", fontsize=6, title_fontsize=6, loc="lower right")
    # norms are recorded on the sequentially pruned model, so they depend on sparsity: use the panel-(c) level
    x = ov[np.isclose(ov.sparsity, sparsity)].groupby("proj")[["xnorm_q50", "xnorm_q99"]].mean().reindex(PROJ)
    ax[1].bar(np.arange(len(PROJ)) - 0.2, x.xnorm_q50, 0.4, color=P.SERIES[0], label="median")
    ax[1].bar(np.arange(len(PROJ)) + 0.2, x.xnorm_q99, 0.4, color=P.SERIES[1], label="99th pct.")
    ax[1].set_xticks(range(len(PROJ)), [p.replace("_proj", "") for p in PROJ], rotation=90)
    ax[1].set_ylabel(f"input-channel ‖x_j‖₂ at {sparsity:.0%}\n(mean of blocks)")
    ax[1].legend(fontsize=6, loc="upper right")
    fams = {"p1": "P1 magnitude", "p2": "P2 Wanda", "p3": "P3 non-uniform"}
    for j, (k, lab) in enumerate(fams.items()):
        c = f"{k}_s{int(round(100 * sparsity))}"
        d = le[le.condition == c].groupby("block").rel_err.mean()
        if len(d):
            ax[2].plot(d.index, d.values, "o-", ms=2, lw=1, color=P.SERIES[j], label=lab)
    ax[2].set_yscale("log")
    ax[2].set_xlabel("block")
    ax[2].set_ylabel(f"relative output error at {sparsity:.0%}\n(mean of 7 projections)")
    ax[2].legend(fontsize=6, loc="lower left")
    for a_, t in zip(ax, "abc"):
        a_.set_title(f"({t})", fontsize=7, loc="left")
    P.save(fig, f"{figdir}/rq1_overlap_error")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    a = ap.parse_args()
    cfg = load_config(a.config)
    R = cfg["results_root"]
    figdir = "report/figures/task1" if R == "results/task1" else f"{R}/figures"
    with Job(f"{R}/summary") as job:
        from common.store import Store
        st = Store()
        for p in ("conditions", "calib_dense", "sensitivity", "selection", "resources_exclusive"):
            st.pull(f"{R}/{p}")
        C = load_conditions(R)
        for n in C:
            C[n]["_dir"] = f"{R}/conditions/{n}"
        out = job.dir
        Q = quality_table(C)
        Q.to_csv(out / "quality_table.csv", index=False)
        bootstrap_table(C).to_csv(out / "bootstrap.csv", index=False)
        res, exc = resources_table(C, R)
        res.to_csv(out / "resources.csv", index=False)
        if exc is not None:
            exc.to_csv(out / "resources_exclusive.csv", index=False)
        budget_checks(C).to_csv(out / "budget_checks.csv", index=False)
        ov, le = overlap_table(C), layer_errors(C)
        ov.to_csv(out / "overlap.csv", index=False)
        le.to_csv(out / "layer_errors.csv", index=False)
        fig_rq1(ov, le, figdir)
        for k in ("p3", "q3"):
            p = rel(R) / f"selection/{k}/candidates.jsonl"
            if p.exists():
                pd.DataFrame(read_jsonl(p)).to_csv(out / f"selection_{k}_candidates.csv", index=False)
        write_json(qualitative(C, R), out / "qualitative_hellaswag.json")
        figures(C, Q, R, figdir)
        job.push(figdir)   # figures live outside the job dir: upload them before the DONE marker
        facts = ["# Task 1 numbers (generated; no interpretation)", ""]
        for _, r in Q.iterrows():
            facts.append(f"- {r.condition}: Wiki PPL {r.wikitext2_test_ppl:.3f} (N={r.wikitext2_test_N}), "
                         f"C4 PPL {r.c4_validation_ppl:.3f}, HS acc_norm {100 * r.hs_acc_norm:.2f}% ({r.hs_subset}), "
                         f"size {r.storage_total_bytes / 2**20:.1f} MiB")
        (out / "facts.md").write_text("\n".join(facts) + "\n", encoding="utf-8")
        print("\n".join(facts))


if __name__ == "__main__":
    main()
