"""Collect Task 3 evidence (CPU only): tables, bootstrap CIs, figures, numbers-only facts.

    python -m task3_specdec.summarize --config configs/task3.yaml
"""
from __future__ import annotations

import argparse
import glob

import numpy as np
import pandas as pd

from common import plotting as P
from common.jobs import Job
from common.stats import bootstrap_mean, paired_bootstrap_mean
from common.store import Store
from common.utils import load_config, read_json, read_jsonl, rel, write_json

DRAFTS = ["original", "off_s6304", "off_s6305", "on_s6304", "on_s6305"]
POS_BINS = [(1, 16), (17, 32), (33, 64), (65, 192)]


def pos_bin(p):
    return next(f"[{a},{b}]" for a, b in POS_BINS if a <= p <= b)


def len_bin(n):
    return "1-16" if n <= 16 else "17-32" if n <= 32 else "33-63" if n < 64 else "64 (cap)"


def break_even(gamma: int, c: float, v: float):
    """Smallest alpha in [0,1] with 1 + sum_{j<=gamma} alpha^j > gamma c + v (None if none)."""
    a = np.linspace(0, 1, 100001)
    lhs = 1 + sum(a ** j for j in range(1, gamma + 1))
    ok = np.nonzero(lhs > gamma * c + v)[0]
    return float(a[ok[0]]) if len(ok) else None


def s_hat(alpha, gamma, c, v):
    return (1 + sum(alpha ** j for j in range(1, gamma + 1))) / (gamma * c + v)


# ----------------------------------------------------------------------------- sections
def sampler(R, out):
    p = rel(R) / "sampler/sampler_tests.json"
    if not p.exists():
        return
    s = read_json(p)
    pd.DataFrame([{k: v for k, v in r.items() if k != "table"} for r in s["chi2"] + [s["chi2_eos"]]]).to_csv(
        out / "sampler_chi2.csv", index=False)
    tab = pd.DataFrame(s["chi2"][0]["table"]).rename(columns={"empirical": "empirical_exact_g4"})
    tab["empirical_broken_g4"] = [r["empirical"] for r in s["chi2"][2]["table"]]
    tab.to_csv(out / "sampler_joint_table.csv", index=False)
    write_json({"unit_tests": s["unit_tests"], "real_models": s.get("real_models"), "pass": s["pass"]},
               out / "sampler_checks.json")


def distill(R, out, figdir):
    runs = sorted(glob.glob(str(rel(R) / "train/*/costs.json")))
    if not runs:
        return
    rows = []
    for f in runs:
        c = read_json(f)
        rows.append({k: v for k, v in c.items() if k not in ("protocol", "scored_tokens")} |
                    {"scored_math": c["scored_tokens"]["math"], "scored_short": c["scored_tokens"]["short"]})
    fig_distill(R, figdir)
    df = pd.DataFrame(rows)
    mc = rel(R) / "merge_check/merge_check.json"
    if mc.exists():
        m = pd.DataFrame(read_json(mc)).rename(columns={"draft": "run"})  # same names: off_s6304, ...
        df = df.merge(m, on="run", how="left")
    df.to_csv(out / "distill_costs.csv", index=False)
    pool = rel(R) / "pool/summary.json"
    if pool.exists():
        write_json(read_json(pool), out / "teacher_pool.json")


def align(R, out, figdir):
    p = rel(R) / "align/per_position.jsonl.gz"
    if not p.exists():
        return None
    df = pd.DataFrame(read_jsonl(p))
    df["pos_bin"] = df.position.map(pos_bin)
    m = ["fkl", "rkl", "tv", "greedy_agree", "exp_accept"]
    df.groupby(["bank", "draft"])[m].mean().reset_index().to_csv(out / "align_bank_draft.csv", index=False)
    df.groupby(["bank", "draft", "workload"])[m].mean().reset_index().to_csv(out / "align_by_workload.csv", index=False)
    df.groupby(["bank", "draft", "pos_bin"])[m].mean().reset_index().to_csv(out / "align_by_position.csv", index=False)
    # seed dispersion for trained methods (mean and |s6304 - s6305| per bank)
    df["method"] = df.draft.str.split("_").str[0]
    disp = df[df.method != "original"].groupby(["bank", "method", "draft"])[m].mean().reset_index()
    disp.groupby(["bank", "method"])[m].agg(["mean", "std"]).to_csv(out / "align_seed_dispersion.csv")
    # paired bootstrap over prompts: on vs off (seed-averaged) and trained vs original, per bank
    ci = []
    per_prompt = df.groupby(["bank", "draft", "prompt_id"])[m].mean().reset_index()
    for b in df.bank.unique():
        x = per_prompt[per_prompt.bank == b].pivot(index="prompt_id", columns="draft", values="exp_accept")
        cols = set(x.columns)
        pairs = []
        if {"on_s6304", "on_s6305", "off_s6304", "off_s6305"} <= cols:
            pairs.append(("on (seed mean)", (x.on_s6304 + x.on_s6305) / 2, "off (seed mean)", (x.off_s6304 + x.off_s6305) / 2))
        for d in DRAFTS[1:]:
            if d in cols and "original" in cols:
                pairs.append((d, x[d], "original", x["original"]))
        for an, a, bn, bb in pairs:
            r = paired_bootstrap_mean(a.values, bb.values, 10000)
            ci.append({"bank": b, "a": an, "b": bn, "metric": "exp_accept (pp)", "diff": 100 * r["diff"],
                       "lo": 100 * r["lo"], "hi": 100 * r["hi"], "n_prompts": r["n_units"]})
    pd.DataFrame(ci).to_csv(out / "align_bootstrap.csv", index=False)
    # distributional consistency: teacher vs exact-speculative banks (same target law)
    cons = []
    if {"teacher", "exact_spec_original_gamma4"} <= set(df.bank.unique()):
        for d in df.draft.unique():
            a = per_prompt[(per_prompt.bank == "teacher") & (per_prompt.draft == d)].set_index("prompt_id")
            b = per_prompt[(per_prompt.bank == "exact_spec_original_gamma4") & (per_prompt.draft == d)].set_index("prompt_id")
            common = a.index.intersection(b.index)
            for k in ("tv", "fkl", "greedy_agree"):
                r = paired_bootstrap_mean(b.loc[common, k].values, a.loc[common, k].values, 10000)
                cons.append({"draft": d, "metric": k, "spec_minus_teacher": r["diff"], "lo": r["lo"], "hi": r["hi"],
                             "n_prompts": len(common)})
        L = df[df.draft == "original"].groupby(["bank", "prompt_id"]).source_length.first().reset_index()
        la = L[L.bank == "teacher"].set_index("prompt_id").source_length
        lb = L[L.bank == "exact_spec_original_gamma4"].set_index("prompt_id").source_length
        cm = la.index.intersection(lb.index)
        r = paired_bootstrap_mean(lb.loc[cm].values, la.loc[cm].values, 10000)
        cons.append({"draft": "-", "metric": "response length (tokens)", "spec_minus_teacher": r["diff"],
                     "lo": r["lo"], "hi": r["hi"], "n_prompts": len(cm)})
    pd.DataFrame(cons).to_csv(out / "spec_vs_teacher_consistency.csv", index=False)
    # aligned disagreements: largest-TV positions on the teacher bank for each trained draft (fixed rule)
    dis = []
    for d in DRAFTS[1:]:
        sub = df[(df.bank == "teacher") & (df.draft == d)].nlargest(3, "tv")
        for _, r in sub.iterrows():
            dis.append({"draft": d, "prompt_id": r.prompt_id, "position": int(r.position), "tv": r.tv,
                        "p_top": r.p_top, "q_top": r.q_top})
    write_json({"rule": "3 largest-TV positions per trained draft on the teacher bank", "items": dis},
               out / "align_disagreements.json")
    fig_align_position(df.groupby(["bank", "draft", "pos_bin"]).exp_accept.mean().reset_index(), figdir)
    return df


def spec(R, out, figdir, al):
    files = {d: rel(R) / f"spec/{d}/per_run.jsonl" for d in DRAFTS}
    files = {d: f for d, f in files.items() if f.exists()}
    if not files:
        return
    df = pd.concat([pd.DataFrame(read_jsonl(f)) for f in files.values()], ignore_index=True)
    df["speedup"] = df.target_wall_ms / df.spec_wall_ms
    df["len_bin"] = df.spec_tokens.map(len_bin)
    for k in ("draft", "verify", "sample", "rollback", "prefill", "host"):
        if f"t_{k}_ms" in df:
            df[f"t_{k}_ms_per_tok"] = df[f"t_{k}_ms"] / df.spec_tokens
    df.drop(columns=["accepted_per_round", "spec_text", "target_text"]).to_csv(out / "spec_per_run.csv", index=False)
    agg = []
    for (d, g), x in df.groupby(["draft", "gamma"]):
        c = read_json(rel(R) / f"spec/{d}/costs.json")
        iso = pd.DataFrame(c["isolated_costs"])
        cc, vv = iso["c"].median(), iso[f"v_g{g}"].median()
        alpha = x.accepted.sum() / x.examined.sum()
        S = x.target_wall_ms.mean() / x.spec_wall_ms.mean()
        row = {"draft": d, "gamma": g, "n_runs": len(x), "accepted_over_examined": alpha,
               "accepted_over_proposed": x.accepted.sum() / x.proposed.sum(),
               "mean_accepted_prefix_per_round": x.accepted.sum() / x.rounds.sum(),
               "target_passes_per_token": x.target_passes.sum() / x.spec_tokens.sum(),
               "draft_passes_per_token": x.draft_passes.sum() / x.spec_tokens.sum(),
               "spec_tok_per_s": x.spec_tok_per_s.mean(), "target_tok_per_s": x.target_tok_per_s.mean(),
               "measured_speedup_S": S, "mean_per_prompt_speedup": x.speedup.mean(), "c": cc, "v_gamma": vv,
               "predicted_S_hat": s_hat(alpha, g, cc, vv), "break_even_alpha": break_even(g, cc, vv),
               "spec_eos_rate": x.spec_eos.mean(), "spec_trunc_rate": x.spec_truncated.mean(),
               "spec_peak_alloc_mb": x.spec_peak_alloc_mb.max(), "target_peak_alloc_mb": x.target_peak_alloc_mb.max(),
               **{f"{k}_ms_per_tok": x[f"t_{k}_ms"].sum() / x.spec_tokens.sum()
                  for k in ("draft", "verify", "sample", "rollback", "prefill", "host") if f"t_{k}_ms" in x}}
        row["speedup_ci"] = bootstrap_mean(x.groupby("prompt_id").speedup.mean().values)
        agg.append(row)
    write_json(agg, out / "spec_summary.json")
    pd.DataFrame([{k: v for k, v in r.items() if k != "speedup_ci"} | {"speedup_lo": r["speedup_ci"]["lo"],
                                                                        "speedup_hi": r["speedup_ci"]["hi"]}
                  for r in agg]).to_csv(out / "spec_summary.csv", index=False)
    df.groupby(["draft", "gamma", "workload"]).agg(acc_rate=("accepted", "sum"), ex=("examined", "sum"),
                                                     speedup=("speedup", "mean"), tps=("spec_tok_per_s", "mean"),
                                                     tpt=("target_passes", "sum"), tok=("spec_tokens", "sum")) \
        .assign(accepted_over_examined=lambda t: t.acc_rate / t.ex, target_passes_per_token=lambda t: t.tpt / t.tok) \
        .reset_index().to_csv(out / "spec_by_workload.csv", index=False)
    df.groupby(["draft", "gamma", "len_bin"]).agg(n=("speedup", "size"), speedup=("speedup", "mean"),
                                                    acc=("accepted", "sum"), ex=("examined", "sum")) \
        .assign(accepted_over_examined=lambda t: t.acc / t.ex).reset_index().to_csv(out / "spec_by_length.csv",
                                                                                   index=False)
    # paired bootstrap over prompts vs the original draft (throughput and acceptance), each seed separately
    ci = []
    for g in sorted(df.gamma.unique()):
        base = df[(df.draft == "original") & (df.gamma == g)].groupby("prompt_id")
        if base.ngroups == 0:
            continue
        b_tps, b_acc = base.spec_tok_per_s.mean(), base.accepted.sum() / base.examined.sum()
        for d in DRAFTS[1:]:
            x = df[(df.draft == d) & (df.gamma == g)].groupby("prompt_id")
            if x.ngroups == 0:
                continue
            tps, acc = x.spec_tok_per_s.mean(), x.accepted.sum() / x.examined.sum()
            idx = tps.index.intersection(b_tps.index)
            for name, a, b in (("spec tokens/s", tps, b_tps), ("accepted/examined (pp)", acc, b_acc)):
                r = paired_bootstrap_mean(a.loc[idx].values, b.loc[idx].values, 10000)
                s = 100 if "pp" in name else 1
                ci.append({"gamma": g, "draft": d, "vs": "original", "metric": name, "diff": s * r["diff"],
                           "lo": s * r["lo"], "hi": s * r["hi"], "n_prompts": len(idx)})
    pd.DataFrame(ci).to_csv(out / "spec_bootstrap.csv", index=False)
    # expected (bank) vs empirical acceptance per draft x workload
    if al is not None:
        e = al[al.bank == "teacher"].groupby(["draft", "workload"]).exp_accept.mean().rename("bank_expected_accept")
        emp = df.groupby(["draft", "gamma", "workload"]).apply(lambda t: t.accepted.sum() / t.examined.sum(),
                                                               include_groups=False).rename("empirical_accept")
        emp.reset_index().merge(e.reset_index(), on=["draft", "workload"], how="left").to_csv(
            out / "expected_vs_empirical_acceptance.csv", index=False)
    fx = []
    for d in files:
        f = rel(R) / f"spec/{d}/fixed64.jsonl"
        if f.exists():
            t = pd.DataFrame(read_jsonl(f))
            t["draft"] = d
            fx.append(t)
    if fx:
        t = pd.concat(fx)
        t.groupby(["draft", "gamma"]).agg(spec_ms=("spec_ms", "mean"), target_ms=("target_ms", "mean"),
                                          acc=("accepted", "sum"), ex=("examined", "sum")) \
            .assign(speedup=lambda z: z.target_ms / z.spec_ms).reset_index().to_csv(out / "spec_fixed64.csv", index=False)
    um = []
    for d in files:
        c = read_json(rel(R) / f"spec/{d}/costs.json")
        if "unmerged_vs_merged" in c:
            u = pd.DataFrame(c["unmerged_vs_merged"])
            um.append(u.groupby("mode").agg(wall_ms=("wall_ms", "mean"), tokens=("tokens", "mean")).reset_index()
                      .assign(draft=d))
            pd.DataFrame(c["isolated_costs_unmerged"]).assign(draft=d, mode="unmerged").to_csv(
                out / "isolated_costs_unmerged.csv", index=False)
    if um:
        pd.concat(um).to_csv(out / "unmerged_vs_merged.csv", index=False)
    iso = []
    for d in files:
        for r in read_json(rel(R) / f"spec/{d}/costs.json")["isolated_costs"]:
            iso.append({"draft": d, **r})
    pd.DataFrame(iso).to_csv(out / "isolated_costs.csv", index=False)
    a = pd.DataFrame(agg)
    fig_spec_predicted(a, figdir)
    fig_time_breakdown(df, figdir)
    if al is not None:
        fig_workload(pd.read_csv(out / "expected_vs_empirical_acceptance.csv"),
                     pd.read_csv(out / "spec_by_workload.csv"), figdir)
    return a


def quality(R, out):
    rows = []
    for f in glob.glob(str(rel(R) / "quality/*/answers.jsonl")):
        rows.extend(read_jsonl(f))
    if not rows:
        return None
    df = pd.DataFrame(rows)
    g = df.groupby(["model", "workload"]).agg(acc=("correct", "mean"), n=("correct", "size"), eos=("eos", "mean"),
                                              trunc=("truncated", "mean"), mean_tokens=("n_tokens", "mean"))
    if "format_compliant" in df:
        g["format_compliant"] = df.groupby(["model", "workload"]).format_compliant.mean()
    g.reset_index().to_csv(out / "quality.csv", index=False)
    return df


def amortized(R, out, spec_agg):
    if spec_agg is None:
        return
    rows = []
    for f in glob.glob(str(rel(R) / "train/*/costs.json")):
        c = read_json(f)
        name = c["run"]
        merge_s = None
        mc = rel(R) / "merge_check/merge_check.json"
        if mc.exists():
            merge_s = next((m["merge_seconds"] for m in read_json(mc) if m["draft"] == name), None)
        for _, r in spec_agg[spec_agg.draft == name].iterrows():
            x = pd.DataFrame(read_jsonl(rel(R) / f"spec/{name}/per_run.jsonl"))
            x = x[x.gamma == r.gamma]
            o = pd.DataFrame(read_jsonl(rel(R) / "spec/original/per_run.jsonl"))
            o = o[o.gamma == r.gamma]
            save_vs_target = (x.target_wall_ms - x.spec_wall_ms).mean() / 1e3
            save_vs_original = (o.spec_wall_ms.mean() - x.spec_wall_ms.mean()) / 1e3
            cost = c["total_cost_s"] + (merge_s or 0.0)
            rows.append({"draft": name, "gamma": r.gamma, "distillation_cost_s": cost,
                         "saving_per_request_vs_target_s": save_vs_target,
                         "saving_per_request_vs_original_draft_s": save_vs_original,
                         "break_even_requests_vs_original_draft": (cost / save_vs_original) if save_vs_original > 0 else None})
    pd.DataFrame(rows).to_csv(out / "amortized_cost.csv", index=False)


# ----------------------------------------------------------------------------- figures
# Each figure takes the saved table it plots, so tools/make_report_assets.py can redraw it from results/
# without the raw per-position / per-run files.
BANK_ORDER = ["teacher", "exact_spec_original_gamma4", "original_draft", "student_off_s6304", "student_off_s6305",
              "student_on_s6304", "student_on_s6305"]
BANK_LABEL = {"teacher": "teacher samples", "exact_spec_original_gamma4": "exact spec. (orig. draft, γ=4)",
              "original_draft": "original-draft samples", "student_off_s6304": "student off s6304",
              "student_off_s6305": "student off s6305", "student_on_s6304": "student on s6304",
              "student_on_s6305": "student on s6305"}
WORKLOADS = ["math", "familiar", "shifted"]
GAMMA_MARK = {2: "o", 4: "^"}


def _legend_handles(items):
    from matplotlib.lines import Line2D

    return [Line2D([], [], ls="none", marker=m, color=c, mfc=c if fill else "none", ms=4, label=l)
            for l, c, m, fill in items]


def fig_align_position(abp: pd.DataFrame, figdir: str):
    """Expected acceptance (1 - TV) by response-position bin; one panel per common-prefix bank."""
    import matplotlib.pyplot as plt

    P.setup()
    bks = [b for b in BANK_ORDER if b in set(abp.bank)] + sorted(set(abp.bank) - set(BANK_ORDER))
    ncol = 4
    nrow = -(-(len(bks) + 1) // ncol)  # one spare cell holds the legend
    fig, axes = plt.subplots(nrow, ncol, figsize=(P.TEXT_WIDTH, 1.75 * nrow), sharey=True, sharex=True,
                             squeeze=False, layout="constrained")
    cmap = P.color_map(DRAFTS, neutral=("original",))
    order = [f"[{a},{b}]" for a, b in POS_BINS]
    for ax, b in zip(axes.flat, bks):
        g = abp[abp.bank == b].pivot(index="draft", columns="pos_bin", values="exp_accept").reindex(columns=order)
        for d in [d for d in DRAFTS if d in g.index]:
            ax.plot(range(len(order)), g.loc[d].values, "o-", ms=2.5, lw=1, color=cmap.get(d, P.NEUTRAL), label=d)
        ax.set_xticks(range(len(order)), order, rotation=35, fontsize=6)
        ax.set_title(BANK_LABEL.get(b, b), fontsize=7)
    for ax in axes[:, 0]:
        ax.set_ylabel("E[accept] = 1 − TV")
    for ax in axes[-1]:
        ax.set_xlabel("response position", fontsize=7)
    spare = list(axes.flat)[len(bks):]
    h, l = axes.flat[0].get_legend_handles_labels()
    spare[0].legend(h, l, loc="center", fontsize=7, title="draft", title_fontsize=7)
    for ax in spare:
        ax.axis("off")
    P.save(fig, f"{figdir}/align_position")


def fig_distill(R: str, figdir: str, window: int = 15):
    """Per-update forward KL during distillation: raw (faint) and a centred moving average."""
    import matplotlib.pyplot as plt

    runs = sorted(glob.glob(str(rel(R) / "train/*/costs.json")))
    if not runs:
        return
    P.setup()
    fig, ax = plt.subplots(figsize=(P.SINGLE_COL, 2.4), layout="constrained")
    cmap = {"off": P.SERIES[0], "on": P.SERIES[1]}
    for f in runs:
        c = read_json(f)
        log = pd.DataFrame(read_jsonl(f.replace("costs.json", "log.jsonl")))
        ls = "-" if c["seed"] == 6304 else "--"
        ax.plot(log.scored_total, log.loss, color=cmap[c["method"]], ls=ls, lw=0.5, alpha=0.25)
        ax.plot(log.scored_total, log.loss.rolling(window, center=True, min_periods=1).mean(),
                color=cmap[c["method"]], ls=ls, lw=1.2, label=f"{c['method']}-policy s{c['seed']}")
    ax.set_xlabel("teacher-scored response tokens")
    ax.set_ylabel(f"forward KL / token\n(faint: per update; line: {window}-update mean)")
    ax.set_yscale("log")
    ax.legend(fontsize=6, ncol=2)
    P.save(fig, f"{figdir}/distill_curves")


def fig_spec_predicted(a: pd.DataFrame, figdir: str):
    """Measured speedup S vs cost-model prediction Ŝ, axes zoomed to the data with the y = x line."""
    import matplotlib.pyplot as plt

    P.setup()
    fig, ax = plt.subplots(figsize=(P.SINGLE_COL, 3.0), layout="constrained")
    cmap = P.color_map(DRAFTS, neutral=("original",))
    for _, r in a.iterrows():
        ax.scatter(r.predicted_S_hat, r.measured_speedup_S, color=cmap.get(r.draft, P.NEUTRAL),
                   marker=GAMMA_MARK.get(int(r.gamma), "^"), s=24, alpha=0.8, edgecolors="white",
                   linewidths=0.6, zorder=3)
    v = a[["predicted_S_hat", "measured_speedup_S"]].to_numpy()
    hi = max(v.max(), 1.0)                       # always show the break-even value S = 1
    pad = 0.06 * (hi - v.min())
    lim = [v.min() - pad, hi + pad]
    ax.plot(lim, lim, color=P.NEUTRAL, lw=0.8, ls="-", label="y = x (prediction agreement)")
    ax.axhline(1.0, color=P.NEUTRAL, lw=0.8, ls=":")
    ax.axvline(1.0, color=P.NEUTRAL, lw=0.8, ls=":", label="S = 1 (break-even)")
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_aspect("equal")
    ax.set_xlabel("predicted Ŝγ (measured α, c, vγ)")
    ax.set_ylabel("measured S (target / spec wall time)")
    items = [(d, cmap.get(d, P.NEUTRAL), "o", True) for d in DRAFTS if d in set(a.draft)]
    items += [(f"γ={g}", P.INK2, m, False) for g, m in GAMMA_MARK.items() if g in set(a.gamma)]
    fig.legend(handles=_legend_handles(items) + ax.get_legend_handles_labels()[0], loc="outside lower center",
               ncol=4, fontsize=6)
    P.save(fig, f"{figdir}/spec_predicted_vs_measured")


TIME_PARTS = [("draft proposals", ("t_draft_ms",)), ("target verification", ("t_verify_ms",)),
              ("sampling + rollback", ("t_sample_ms", "t_rollback_ms")), ("prefill + host", ("t_prefill_ms", "t_host_ms"))]


def fig_time_breakdown(runs: pd.DataFrame, figdir: str):
    """Speculative wall time per generated token split into four parts, against target-only decoding."""
    import matplotlib.pyplot as plt

    P.setup()
    keys = [(d, g) for d in DRAFTS for g in sorted(runs.gamma.unique()) if ((runs.draft == d) & (runs.gamma == g)).any()]
    fig, ax = plt.subplots(figsize=(P.SINGLE_COL, 0.22 * len(keys) + 1.1), layout="constrained")
    for i, (d, g) in enumerate(keys):
        x = runs[(runs.draft == d) & (runs.gamma == g)]
        left = 0.0
        for j, (name, cols) in enumerate(TIME_PARTS):
            w = sum(x[c].sum() for c in cols) / x.spec_tokens.sum()
            ax.barh(i, w, left=left, color=P.SERIES[j], height=0.7, label=name if i == 0 else None)
            left += w
        ax.plot(x.target_wall_ms.sum() / x.target_tokens.sum(), i, marker="|", ms=9, mew=1.6, color=P.INK,
                ls="none", label="target-only decoding" if i == 0 else None)
    ax.set_yticks(range(len(keys)), [f"{d}  γ={g}" for d, g in keys], fontsize=6)
    ax.invert_yaxis()
    ax.set_xlabel("wall time per generated token (ms)")
    ax.grid(axis="y", visible=False)
    fig.legend(loc="outside lower center", ncol=2, fontsize=6)
    P.save(fig, f"{figdir}/spec_time_breakdown")


def fig_workload(evse: pd.DataFrame, sbw: pd.DataFrame, figdir: str):
    """Workload breakdown: fixed-prefix vs during-generation acceptance, target passes/token, speedup."""
    import matplotlib.pyplot as plt

    P.setup()
    wl = [w for w in WORKLOADS if w in set(sbw.workload)]
    col = {w: P.SERIES[i] for i, w in enumerate(wl)}
    fig, ax = plt.subplots(1, 3, figsize=(P.TEXT_WIDTH, 2.3), layout="constrained")
    for _, r in evse.iterrows():
        ax[0].scatter(r.bank_expected_accept, r.empirical_accept, color=col[r.workload],
                      marker=GAMMA_MARK.get(int(r.gamma), "^"), s=14, zorder=3)
    v = evse[["bank_expected_accept", "empirical_accept"]].to_numpy()
    lim = [v.min() - 0.01, v.max() + 0.01]
    ax[0].plot(lim, lim, color=P.NEUTRAL, lw=0.8, ls=":")
    ax[0].set_xlim(lim)
    ax[0].set_ylim(lim)
    ax[0].set_xlabel("fixed-prefix E[accept]\n(teacher bank)")
    ax[0].set_ylabel("accepted / examined\n(during generation)")
    rng = np.random.default_rng(0)
    for k, (metric, lab) in enumerate((("target_passes_per_token", "target passes / token"),
                                       ("speedup", "mean speedup (target / spec)")), start=1):
        for i, w in enumerate(wl):
            for g, off in ((2, -0.18), (4, 0.18)):
                y = sbw[(sbw.workload == w) & (sbw.gamma == g)][metric].to_numpy()
                ax[k].scatter(i + off + rng.uniform(-0.05, 0.05, len(y)), y, color=col[w], s=12,
                              marker=GAMMA_MARK[g], zorder=3)
        ax[k].set_xticks(range(len(wl)), wl)
        ax[k].set_ylabel(lab)
    ax[2].axhline(1.0, color=P.NEUTRAL, lw=0.8, ls="--")
    for a_, t in zip(ax, "abc"):
        a_.set_title(f"({t})", fontsize=7, loc="left")
    items = [(w, col[w], "o", True) for w in wl] + [(f"γ={g}", P.INK2, m, False) for g, m in GAMMA_MARK.items()]
    fig.legend(handles=_legend_handles(items), loc="outside lower center", ncol=len(items), fontsize=6)
    P.save(fig, f"{figdir}/spec_workload")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    cfg = load_config(ap.parse_args().config)
    R = cfg["results_root"]
    figdir = "report/figures/task3" if R == "results/task3" else f"{R}/figures"
    st = Store()
    for sub in ("sampler", "train", "pool", "merge_check", "align", "spec", "quality", "banks"):
        st.pull(f"{R}/{sub}")
    with Job(f"{R}/summary") as job:
        out = job.dir
        sampler(R, out)
        distill(R, out, figdir)
        al = align(R, out, figdir)
        sp = spec(R, out, figdir, al)
        quality(R, out)
        amortized(R, out, sp)
        if rel(figdir).exists():
            job.push(figdir)   # figures live outside the job dir: upload them before the DONE marker
        print("summary written to", out)


if __name__ == "__main__":
    main()
