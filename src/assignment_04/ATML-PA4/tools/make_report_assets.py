"""Report figures and LaTeX tables from the saved results (CPU only; no models, no GPU).

    python tools/make_report_assets.py                # Tasks 1, 2 and 3
    python tools/make_report_assets.py --only task3

Inputs : results/task{1,2,3}/summary/*, plus the small raw files the figures need
         (results/task1/{selection,sensitivity,calib_dense}, results/task3/train/*/log.jsonl,
          results/task3/spec/*/per_run.jsonl).
Outputs: report/figures/task{1,3}/*.pdf|png and report/tables/task{1,2,3}/*.tex (Task 2 figures come from task2_attention/summarize.py)

Each .tex file is a bare tabular (booktabs) to \\input inside your own table environment and caption.
Numbers are copied from the result files; the only change is display rounding, applied uniformly:
  perplexity 3 decimals (values >= 1e5 in a x 10^k form, 3 significant digits); PPL change vs FP16 4 decimals
  when |value| < 1, else 3; paired-bootstrap PPL differences (t1_paired) 5 decimals when |value| < 1, else 2;
  percentages and percentage points 2 decimals; MiB 1 decimal;
  bits/weight 3 decimals; seconds and milliseconds 1 decimal; KL/TV 4 decimals; rates per token 3 decimals.
Full precision stays in the CSV/JSON files.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

T1 = ROOT / "results/task1"
T3 = ROOT / "results/task3"
S1, S3 = T1 / "summary", T3 / "summary"
TAB = ROOT / "report/tables"

# Task 1 qualitative cases shown in the table (the IDs discussed in the report) and the conditions listed.
QUAL_IDS = [325, 240]
QUAL_CONDS = ["fp16", "p1_s50", "p2_s50", "p3_s50", "q1_b4", "q2_b4", "q3_int4", "q1_b3", "q2_b3", "q3_int3"]
# Task 3 matched-continuation examples: first prompt of each short workload, original draft, gamma 4.
MATCHED = {"draft": "original", "gamma": 4, "prompts": ["SHORT-familiar-0000", "SHORT-shifted-0000"]}

T1_ORDER = ["fp16", "p1_s25", "p1_s50", "p1_s75", "p2_s25", "p2_s50", "p2_s75", "p2_24_s50", "p3_s50", "p3_s75",
            "q1_b3", "q1_b4", "q1_b8", "q2_b3", "q2_b4", "q2_b8", "q3_int3", "q3_int4"]
DRAFTS = ["original", "off_s6304", "off_s6305", "on_s6304", "on_s6305"]
DRAFT_TEX = {"original": "original", "off_s6304": "off s6304", "off_s6305": "off s6305", "on_s6304": "on s6304",
             "on_s6305": "on s6305", "target": "target (1.5B)"}
BANKS = ["teacher", "exact_spec_original_gamma4", "original_draft", "student_off_s6304", "student_off_s6305",
         "student_on_s6304", "student_on_s6305"]
BANK_TEX = {"teacher": "teacher samples", "exact_spec_original_gamma4": "exact spec.\\ (orig., $\\gamma{=}4$)",
            "original_draft": "original-draft samples", "student_off_s6304": "student off s6304",
            "student_off_s6305": "student off s6305", "student_on_s6304": "student on s6304",
            "student_on_s6305": "student on s6305"}
def _env(job_dir: Path) -> tuple[str, str]:
    try:
        e = json.loads((job_dir / "DONE.json").read_text()).get("env", {})
        return e.get("device", "?"), e.get("torch", "?")
    except (OSError, ValueError):
        return "?", "?"


def _env_outliers() -> tuple[set[str], str, dict]:
    """Task 1 jobs whose (GPU, torch) differ from the majority -- read from each job's DONE.json, so the
    tables flag a mixed-hardware run automatically and stay clean when every job ran on the same setup."""
    jobs = {p.parent.relative_to(T1).as_posix(): _env(p.parent) for p in T1.glob("**/DONE.json")
            if "_archive" not in p.parts and p.parent.name != "summary"}
    if not jobs:
        return set(), "", {}
    from collections import Counter
    major = Counter(jobs.values()).most_common(1)[0][0]
    odd = {j for j, e in jobs.items() if e != major}
    return odd, f"{major[0]}, torch {major[1].split('+')[0]}", {j: jobs[j] for j in odd}


ENV_ODD, ENV_MAJOR, ENV_ODD_DETAIL = _env_outliers()
RERUN_GPU = {j.split("/")[-1] for j in ENV_ODD if j.startswith("conditions/")}


# ----------------------------------------------------------------------------- formatting
def _nan(x):
    return x is None or (isinstance(x, float) and math.isnan(x))


def f(x, d=2):
    return "--" if _nan(x) else f"{x:.{d}f}"


def sf(x, d=2):
    """Signed fixed-point."""
    return "--" if _nan(x) else f"{x:+.{d}f}".replace("-", "$-$") if x < 0 else f"{x:+.{d}f}"


def neg(s: str) -> str:
    return s.replace("-", "$-$") if s.startswith("-") else s


def num(x, d=2):
    return "--" if _nan(x) else neg(f"{x:.{d}f}")


def ci(diff, lo, hi, d=2):
    return f"{sf(diff, d)} [{num(lo, d)}, {num(hi, d)}]"


def stack(a: str, b: str, align: str = "r") -> str:
    """Two lines in one cell (estimate over its interval), no extra LaTeX package needed."""
    return f"\\begin{{tabular}}{{@{{}}{align}@{{}}}}{a}\\\\[-1pt]{{\\scriptsize {b}}}\\end{{tabular}}"


def cis(diff, lo, hi, d=2) -> str:
    return stack(sf(diff, d), f"[{num(lo, d)}, {num(hi, d)}]")


def note(text: str) -> str:
    """A factual line under the tabular (inside the caller's table environment), wrapped to the line width."""
    return f"\\par\\vspace{{2pt}}{{\\footnotesize\\raggedright {text}\\par}}"


SMALL = ["\\footnotesize", "\\setlength{\\tabcolsep}{3pt}"]
TINYSEP = ["\\footnotesize", "\\setlength{\\tabcolsep}{2.5pt}"]


def ppl(x):
    if _nan(x):
        return "--"
    if abs(x) >= 1e5:
        e = int(math.floor(math.log10(abs(x))))
        return f"${x / 10 ** e:.2f}\\times10^{{{e}}}$"
    return f"{x:.3f}"


def dppl(x, d=None):
    if _nan(x):
        return "--"
    if abs(x) >= 1e5:
        e = int(math.floor(math.log10(abs(x))))
        return f"${'+' if x > 0 else '-'}{abs(x) / 10 ** e:.2f}\\times10^{{{e}}}$"
    return sf(x, d if d is not None else (4 if abs(x) < 1 else 3))


def pct(x, d=2):
    return "--" if _nan(x) else f"{100 * x:.{d}f}"


def sci(x, d=2):
    """a x 10^k with d decimals in a (3 significant digits by default); exact zero stays 0."""
    if _nan(x):
        return "--"
    if x == 0:
        return "0"
    m, e = f"{x:.{d}e}".split("e")
    return f"${m}\\times10^{{{int(e)}}}$"


def intc(x):
    return "--" if _nan(x) else f"{int(round(x)):,}"


def tex(s: str) -> str:
    return (str(s).replace("\\", "\\textbackslash{}").replace("&", "\\&").replace("%", "\\%").replace("_", "\\_")
            .replace("#", "\\#").replace("$", "\\$"))


def write(path: Path, lines: list[str], sources: list[str], notes: list[str] | None = None):
    path.parent.mkdir(parents=True, exist_ok=True)
    head = [f"% generated by tools/make_report_assets.py -- do not edit by hand (re-run the script)",
            f"% source: {', '.join(sources)}"] + [f"% {n}" for n in notes or []]
    path.write_text("\n".join(head + lines) + "\n", encoding="utf-8")
    print("wrote", path.relative_to(ROOT))


def tabular(spec: str, header: list[str], rows: list[list[str] | str], pre: list[str] | None = None,
            post: list[str] | None = None) -> list[str]:
    out = list(pre or []) + [f"\\begin{{tabular}}{{{spec}}}", "\\toprule"] + header + ["\\midrule"]
    for r in rows:
        out.append(r if isinstance(r, str) else " & ".join(r) + " \\\\")
    return out + ["\\bottomrule", "\\end{tabular}"] + list(post or [])


def draft_hdr(drafts: list[str]) -> tuple[str, str]:
    """Two-line column heads: method over seed (keeps draft columns narrow)."""
    top = [("orig." if d == "original" else d.split("_")[0]) for d in drafts]
    bot = [("" if d == "original" else d.split("_s")[-1]) for d in drafts]
    return " & ".join(top), " & ".join(bot)


# ----------------------------------------------------------------------------- Task 1
def t1_name(c: str) -> str:
    if c == "fp16":
        return "FP16"
    if c.startswith("p"):
        s = c.split("_s")[-1]
        return f"P{c[1]}{' 2:4' if '_24' in c else ''} {s}\\%"
    if c.startswith("q3"):
        return f"Q3 (INT{c[-1]})"  # Q3 allocated under the packed-byte budget of uniform INT{b}
    return f"Q{c[1]} INT{c.split('_b')[-1]}"


def env_note() -> str:
    if not ENV_ODD:
        return f"all Task 1 jobs ran on the same setup: {ENV_MAJOR}"
    odd = "; ".join(f"{j}: {d} / torch {t.split('+')[0]}" for j, (d, t) in sorted(ENV_ODD_DETAIL.items()))
    return f"dagger: job ran on a different setup than the rest ({ENV_MAJOR}) -- {odd}"


def t1_mark(c: str) -> str:
    return t1_name(c) + ("$^\\dagger$" if c in RERUN_GPU else "")


def task1_tables():
    Q = pd.read_csv(S1 / "quality_table.csv").set_index("condition").reindex(T1_ORDER)
    B = pd.read_csv(S1 / "bootstrap.csv")
    Rs = pd.read_csv(S1 / "resources.csv").set_index("condition")
    X = pd.read_csv(S1 / "resources_exclusive.csv").set_index("path")
    BC = pd.read_csv(S1 / "budget_checks.csv")
    ov = pd.read_csv(S1 / "overlap.csv")
    le = pd.read_csv(S1 / "layer_errors.csv")

    def fam_break(c, prev):
        return prev is not None and c.split("_")[0][:2] != prev.split("_")[0][:2]

    # T1.1 quality summary --------------------------------------------------------------------------
    rows, prev = [], None
    for c, r in Q.iterrows():
        if fam_break(c, prev):
            rows.append("\\midrule")
        prev = c
        rows.append([t1_name(c), f(r.storage_total_bytes / 2 ** 20, 1),
                     ppl(r.wikitext2_test_ppl), "--" if c == "fp16" else dppl(r.wikitext2_test_dppl_vs_fp16),
                     ppl(r.c4_validation_ppl), "--" if c == "fp16" else dppl(r.c4_validation_dppl_vs_fp16),
                     intc(r.hs_n), pct(r.hs_acc), pct(r.hs_acc_norm),
                     "--" if c == "fp16" else sf(r.hs_acc_norm_paired_dpp_vs_fp16, 2)])
    n_w, n_c = int(Q.loc["fp16", "wikitext2_test_N"]), int(Q.loc["fp16", "c4_validation_N"])
    hdr = ["& Size & \\multicolumn{2}{c}{WikiText-2 PPL} & \\multicolumn{2}{c}{C4 PPL} & "
           "\\multicolumn{4}{c}{HellaSwag} \\\\",
           "\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}\\cmidrule(lr){7-10}",
           "Condition & (MiB) & PPL & $\\Delta$ & PPL & $\\Delta$ & $n$ & acc & acc\\textsubscript{norm} & "
           "$\\Delta$\\textsubscript{norm} \\\\"]
    write(TAB / "task1/t1_quality.tex", tabular("@{}l r rr rr r rrr@{}", hdr, rows, pre=TINYSEP),
          ["results/task1/summary/quality_table.csv"],
          [f"PPL over N={n_w:,} (WikiText-2 test) and N={n_c:,} (C4 validation) scored tokens; Delta = condition - FP16",
           "HellaSwag n = scored IDs (2000 = full set, 512 = first 512 IDs); acc, acc_norm in %; Delta_norm in pp, "
           "paired vs FP16 on the same IDs",
           "Size = all stored bytes incl. non-eligible tensors and metadata (bits per weight: see t1_resources)"])

    # T1.2 paired bootstrap: P3-P2 and Q3-Q2, with the matched-budget checks ------------------------
    def brow(a, b):
        g = B[(B.a == a) & (B.b == b)].set_index("metric")
        w, c4, hn = g.loc["wikitext2_test_ppl"], g.loc["c4_validation_ppl"], g.loc["hellaswag_acc_norm_pp"]
        d = lambda v: 5 if abs(v) < 1 else 2  # Q3-Q2 differences are ~1e-3..1e-5: keep them visible
        return w, c4, hn, d

    rows = []
    for a, b in (("p3_s50", "p2_s50"), ("p3_s75", "p2_s75"), ("q3_int4", "q2_b4"), ("q3_int3", "q2_b3")):
        w, c4, hn, d = brow(a, b)
        if a.startswith("p3"):
            k = BC[(BC.condition == a) & BC.check.str.startswith("eligible zeros")].iloc[0]
            chk = stack(intc(k.achieved_zeros), f"/ {intc(k.target_zeros)} zeros")
        else:
            k = BC[(BC.condition == a) & BC.check.str.startswith("total packed")].iloc[0]
            chk = stack(intc(k.q3_total_bytes), f"/ {intc(k.q2_total_bytes)} B")
        rows.append([stack(t1_name(a), f"$-$ {t1_name(b)}", "l"), cis(w.diff_ppl, w.lo, w.hi, d(w.diff_ppl)),
                     cis(c4.diff_ppl, c4.lo, c4.hi, d(c4.diff_ppl)), cis(hn["diff"], hn.lo, hn.hi, 2),
                     intc(hn.n_units), chk])
    nw = int(B[B.metric == "wikitext2_test_ppl"].n_windows.iloc[0])
    nc = int(B[B.metric == "c4_validation_ppl"].n_windows.iloc[0])
    hdr = ["& & & & & Budget check \\\\",
           "Comparison & $\\Delta$ WikiText-2 PPL & $\\Delta$ C4 PPL & $\\Delta$ acc\\textsubscript{norm} (pp) & "
           "$n_{\\mathrm{HS}}$ & (achieved / target) \\\\"]
    write(TAB / "task1/t1_paired.tex", tabular("@{}l rrr r r@{}", hdr, rows, pre=SMALL),
          ["results/task1/summary/bootstrap.csv", "results/task1/summary/budget_checks.csv"],
          [f"95% paired bootstrap intervals, {int(B.n_resamples.iloc[0]):,} resamples over {nw} WikiText-2 / {nc} C4 "
           "windows and over HellaSwag IDs",
           "Budget column: P3 = eligible zeros achieved / target; Q3 = total packed bytes of Q3 / Q2 at that width"])

    # T1.2b paired bootstrap of every condition vs FP16 (appendix) -----------------------------------
    rows = []
    for c in T1_ORDER[1:]:
        g = B[(B.a == c) & (B.b == "fp16")].set_index("metric")
        if g.empty:
            continue
        w, c4, hn = g.loc["wikitext2_test_ppl"], g.loc["c4_validation_ppl"], g.loc["hellaswag_acc_norm_pp"]
        u = lambda s: s.replace("$+", "$").lstrip("+")  # interval ends carry no explicit plus sign
        cell = lambda r: stack(dppl(r.diff_ppl), f"[{u(dppl(r.lo))}, {u(dppl(r.hi))}]")
        rows.append([t1_name(c), cell(w), cell(c4), cis(hn["diff"], hn.lo, hn.hi, 2), intc(hn.n_units)])
    write(TAB / "task1/t1_bootstrap_vs_fp16.tex",
          tabular("@{}l rrr r@{}", ["Condition & $\\Delta$ WikiText-2 PPL & $\\Delta$ C4 PPL & "
                                    "$\\Delta$ acc\\textsubscript{norm} (pp) & $n_{\\mathrm{HS}}$ \\\\"], rows,
                  pre=SMALL),
          ["results/task1/summary/bootstrap.csv"], ["condition - FP16, 95% paired bootstrap intervals"])

    # T1.3 resources --------------------------------------------------------------------------------
    rows, fmt_prev = [], None
    for c in T1_ORDER:
        r, q = Rs.loc[c], Q.loc[c]
        fmt = r.format.split(" (")[0]
        if fmt != fmt_prev:
            if fmt_prev is not None:
                rows.append("\\midrule")
            rows.append(f"\\multicolumn{{12}}{{@{{}}l}}{{\\textit{{{tex(fmt)}}}}} \\\\")
            fmt_prev = fmt
        rows.append([t1_mark(c), f(r.storage_total_MB, 1), f(r.eligible_MB, 1), f(q.bits_per_eligible_weight, 3),
                     f(r.phase_t_stats_s, 1), f(r.phase_t_compress_s, 1), f(r.compress_wall_s, 1),
                     f(r.compress_peak_alloc_MB, 1), f(r.prefill_512_ms, 1), f(r.prefill_2048_ms, 1),
                     f(r.decode_ms_per_tok, 1), f(max(r.prefill_2048_peak_alloc_MB, r.decode_64_peak_alloc_MB), 1)])
    hdr = ["& \\multicolumn{3}{c}{Storage} & \\multicolumn{4}{c}{Preparation} & \\multicolumn{4}{c}{Inference (dense FP16 kernel)} \\\\",
           "\\cmidrule(lr){2-4}\\cmidrule(lr){5-8}\\cmidrule(lr){9-12}",
           "Condition & Total & Elig. & Bits/w & Stats & Compress & Total & Peak & Prefill & Prefill & Decode & Peak \\\\",
           "& (MiB) & (MiB) & & (s) & (s) & (s) & (MiB) & 512 (ms) & 2048 (ms) & (ms/tok) & (MiB) \\\\"]
    reps = int(Rs.prefill_512_reps.iloc[0])
    write(TAB / "task1/t1_resources.tex",
          tabular("@{}l rrr rrrr rrrr@{}", hdr, rows, pre=TINYSEP),
          ["results/task1/summary/resources.csv", "results/task1/summary/quality_table.csv"],
          [f"latency: mean of {reps} reps, timed inside each condition job (another GPU job could be running: "
           "timed_while_other_gpu_busy=True); every model runs as dense FP16 (torch SDPA), no sparse/low-bit kernel",
           env_note(),
           "per-condition latency is noisy (identical Q2/Q3 models differ by up to ~17% in prefill): use "
           "t1_resources_exclusive for latency comparisons",
           "Stats = calibration statistics phase, Compress = mask/quantization phase, Total = whole compression job wall time",
           "Peak (inference) = max allocated over prefill-2048 and 64-token decode"])

    # T1.3b exclusive timing re-run --------------------------------------------------------------------
    rows = []
    for p, r in X.iterrows():
        rows.append([t1_name(p), f"{f(r.prefill_512_ms, 1)} $\\pm$ {f(r.prefill_512_std, 1)}",
                     f"{f(r.prefill_2048_ms, 1)} $\\pm$ {f(r.prefill_2048_std, 1)}",
                     f"{f(r.decode_64_ms, 1)} $\\pm$ {f(r.decode_64_std, 1)}", f(r.decode_ms_per_tok, 2),
                     f(r.prefill_2048_peak_alloc_MB, 1), intc(r.prefill_512_reps)])
    write(TAB / "task1/t1_resources_exclusive.tex",
          tabular("@{}l lll r r r@{}", ["Path & Prefill 512 (ms) & Prefill 2048 (ms) & Decode 64 tok (ms) & ms/tok & "
                                         "Peak (MiB) & Reps \\\\"], rows, pre=SMALL),
          ["results/task1/summary/resources_exclusive.csv"],
          ["exclusive benchmark (no other job on the machine), mean +- std over reps; "
           f"{' / '.join(_env(T1 / 'resources_exclusive'))}"])

    # T1.3c one-off preparation costs shared by several conditions -------------------------------------
    cd = json.loads((T1 / "calib_dense/summary.json").read_text())
    pp = json.loads((T1 / "sensitivity/prune_probe/probe.json").read_text())
    qp = json.loads((T1 / "sensitivity/quant_probe/probe.json").read_text())
    p3 = json.loads((T1 / "selection/p3/summary.json").read_text())
    q3 = json.loads((T1 / "selection/q3/summary.json").read_text())
    rows = [["Dense calibration pass (activation statistics, OWL ratios)", f(cd["pass_seconds"], 1),
             f(cd["peak_allocated_mb"], 1)]]
    rows += [[f"AWQ scale search, INT{b}", f(s, 1), "--"] for b, s in sorted(cd["awq_search_seconds_by_bits"].items(),
                                                                             key=lambda t: int(t[0]))]
    rows += [["Pruning sensitivity probe", f(pp["seconds"], 1), "--"],
             ["Quantization sensitivity probe", f(qp["seconds"], 1), "--"],
             [f"P3 selection ({p3['n_candidates']} candidates, dev NLL)", f(p3["seconds"], 1), "--"],
             ["Q3 selection (knapsack + dev NLL)" + ("$^\\dagger$" if "selection/q3" in ENV_ODD else ""),
              f(q3["seconds"], 1), "--"]]
    write(TAB / "task1/t1_prep_shared.tex", tabular("@{}l r r@{}", ["Step & Wall (s) & Peak (MiB) \\\\"], rows),
          ["results/task1/calib_dense/summary.json", "results/task1/sensitivity/*/probe.json",
           "results/task1/selection/*/summary.json"], [env_note()])

    # T1.4 RQ1: overlap, activation norms, layer error per projection ----------------------------------
    from task1_compress.summarize import PROJ

    sp = sorted(ov.sparsity.unique())
    m = ov.groupby(["proj", "sparsity"]).mag_wanda_overlap.mean().unstack().reindex(PROJ)
    xn = ov[np.isclose(ov.sparsity, 0.5)].groupby("proj")[["xnorm_q50", "xnorm_q99"]].mean().reindex(PROJ)
    e = le.groupby(["condition", "proj"]).rel_err.mean().unstack().reindex(columns=PROJ)
    rows = []
    for p in PROJ:
        rows.append([p.replace("_", "\\_")] + [f(m.loc[p, s], 3) for s in sp] +
                    [f(xn.loc[p, "xnorm_q50"], 1), f(xn.loc[p, "xnorm_q99"], 1)] +
                    [f(e.loc[c, p], 4) for c in ("p1_s50", "p2_s50", "p3_s50")])
    rows.append("\\midrule")
    rows.append(["all"] + [f(ov[np.isclose(ov.sparsity, s)].mag_wanda_overlap.mean(), 3) for s in sp] +
                ["", ""] + [f(Q.loc[c, "mean_layer_rel_err"], 4) for c in ("p1_s50", "p2_s50", "p3_s50")])
    hdr = [f"& \\multicolumn{{{len(sp)}}}{{c}}{{Mask overlap}} & \\multicolumn{{2}}{{c}}{{$\\|x_j\\|_2$ at 50\\%}} & "
           "\\multicolumn{3}{c}{Rel.\\ output error at 50\\%} \\\\",
           f"\\cmidrule(lr){{2-{1 + len(sp)}}}\\cmidrule(lr){{{2 + len(sp)}-{3 + len(sp)}}}"
           f"\\cmidrule(lr){{{4 + len(sp)}-{6 + len(sp)}}}",
           "Projection & " + " & ".join(f"{int(100 * s)}\\%" for s in sp) + " & median & p99 & P1 & P2 & P3 \\\\"]
    write(TAB / "task1/t1_rq1.tex", tabular("@{}l " + "r" * len(sp) + " rr rrr@{}", hdr, rows),
          ["results/task1/summary/overlap.csv", "results/task1/summary/layer_errors.csv",
           "results/task1/summary/quality_table.csv"],
          ["mask overlap = fraction of the weights Wanda (P2) prunes that magnitude pruning would also prune, mean of 28 blocks",
           "||x_j||_2 = input-channel activation norm on the calibration set (median / 99th percentile over channels), "
           "recorded in the P2 50% run, mean of blocks",
           "rel. output error = ||W X - W_hat X||_F^2 / ||W X||_F^2 on calibration inputs (task1_compress/calib.py "
           "OutputError), mean of 28 blocks; 'all' row = mean over all projections"])

    rows = []
    for fam in ("p1", "p2", "p3"):
        rows.append([{"p1": "P1 magnitude", "p2": "P2 Wanda", "p3": "P3 non-uniform"}[fam]] +
                    [f(Q.loc[f"{fam}_s{int(100 * s)}", "mean_layer_rel_err"], 4) if f"{fam}_s{int(100 * s)}" in Q.index
                     and not _nan(Q.loc[f"{fam}_s{int(100 * s)}", "mean_layer_rel_err"]) else "--" for s in sp])
    write(TAB / "task1/t1_layer_error.tex",
          tabular("@{}l " + "r" * len(sp) + "@{}", ["Method & " + " & ".join(f"{int(100 * s)}\\%" for s in sp) + " \\\\"],
                  rows),
          ["results/task1/summary/quality_table.csv"], ["mean relative projection output error on calibration inputs"])

    # T1.5 qualitative HellaSwag cases -----------------------------------------------------------------
    qd = json.loads((S1 / "qualitative_hellaswag.json").read_text())
    items = {it["order"]: it for it in qd["items"]}
    lines = ["\\setlength{\\tabcolsep}{3.5pt}", "\\begin{tabular}{@{}l rrrr c@{}}", "\\toprule"]
    for k, o in enumerate(QUAL_IDS):
        it = items[o]
        g = it["gold"]
        if k:
            lines.append("\\midrule")
        ends = "; ".join(f"({'ABCD'[i]}{'*' if i == g else ''}) {tex(e)}" for i, e in enumerate(it["endings"]))
        lines.append(f"\\multicolumn{{6}}{{@{{}}p{{0.97\\linewidth}}@{{}}}}{{\\textbf{{ID {o}}}: "
                     f"{tex(it['query'])} \\ldots\\ {ends}}} \\\\")
        lines.append("\\midrule")
        lines.append("Condition & " + " & ".join(f"{'ABCD'[i]}{'*' if i == g else ''}" for i in range(4)) +
                     " & Pred. \\\\")
        for c in QUAL_CONDS:
            pc = it["per_condition"][c]
            cells = []
            for i, v in enumerate(pc["ll_per_char"]):
                s = num(v, 4)
                cells.append(f"\\textbf{{{s}}}" if i == pc["pred_norm"] else s)
            mark = " \\checkmark" if pc["correct_norm"] else ""
            lines.append(f"{t1_name(c)} & " + " & ".join(cells) + f" & {'ABCD'[pc['pred_norm']]}{mark} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    write(TAB / "task1/t1_qualitative.tex", lines, ["results/task1/summary/qualitative_hellaswag.json"],
          ["cells = log-likelihood per character of each ending (acc_norm score); bold = chosen ending; * = gold",
           f"selection rule for the saved cases: {qd['selection_rule']}", f"IDs shown: {QUAL_IDS} (QUAL_IDS)"])


def task1_figures():
    from task1_compress import summarize as S

    Q = pd.read_csv(S1 / "quality_table.csv")
    S.figures(None, Q, "results/task1", "report/figures/task1")
    S.fig_rq1(pd.read_csv(S1 / "overlap.csv"), pd.read_csv(S1 / "layer_errors.csv"), "report/figures/task1")


# ----------------------------------------------------------------------------- Task 3
def task3_tables():
    # T3.1 sampler checks ---------------------------------------------------------------------------
    chi = pd.read_csv(S3 / "sampler_chi2.csv")
    sc = json.loads((S3 / "sampler_checks.json").read_text())
    ut = {k: v for k, v in sc["unit_tests"].items() if k != "all_pass"}
    rm = sc["real_models"]
    rows = []
    for i, r in chi.iterrows():
        what = ("broken sampler (negative control)" if r.broken else
                "exact sampler, EOS-terminated sequences" if i == len(chi) - 1 else "exact sampler")
        p = "$<10^{-300}$" if r.p_value == 0 else f(r.p_value, 3)
        rows.append([f"{what}, $\\gamma{{=}}{int(r.gamma)}$", intc(r.n), f"{f(r.chi2, 2)} ({int(r.dof)})", p,
                     "rejected" if r["rejected_at_0.01"] else "not rejected"])
    post = [note(f"Unit tests passed: {sum(ut.values())}/{len(ut)} (bonus token, truncation, short rounds, EOS, "
                 f"cache length and content for $\\gamma\\in\\{{1,2,3,5,8\\}}$). Real models: vocabulary "
                 f"{rm['vocab_target']:,} / {rm['vocab_draft']:,}; tokenizer agree: "
                 f"{'yes' if rm['tokenizer_agree'] else 'no'}; chat template agree: "
                 f"{'yes' if rm['chat_template_agree'] else 'no'}; max $|\\Delta\\mathrm{{logit}}|$ split vs full prefill "
                 f"{f(rm['max_split_prefill_abs'], 4)}; max cache-row TV {f(rm['max_cache_rows_tv'], 4)}.")]
    write(TAB / "task3/t3_sampler.tex",
          tabular("@{}l r r r l@{}", ["Check & Samples & $\\chi^2$ (dof) & $p$ & at $\\alpha=0.01$ \\\\"], rows,
                  pre=SMALL, post=post),
          ["results/task3/summary/sampler_chi2.csv", "results/task3/summary/sampler_checks.json"],
          ["chi-square goodness of fit of the joint law of generated sequences to the target law (toy models)"])

    # T3.2 distillation costs --------------------------------------------------------------------------
    dc = pd.read_csv(S3 / "distill_costs.csv").set_index("run").reindex(DRAFTS[1:])
    rows = []
    for run, r in dc.iterrows():
        rows.append([r.method, str(int(r.seed)), f"{int(r.updates)} ({int(r.skipped_updates)})", intc(r.presentations),
                     f(r.teacher_pool_generation_s, 1), f(r.student_rollout_s, 1), f(r.teacher_scoring_s, 1),
                     f(r.student_fwd_bwd_s, 1), f(r.total_cost_s, 1), f(r.peak_allocated_mb, 1),
                     f(r.merge_seconds, 2), f(r.max_kl, 4)])
    r0 = dc.iloc[0]
    post = [note(f"Parameters: LoRA trainable {intc(r0.lora_trainable_params)}; student "
                 f"{intc(r0.student_total_params)}; teacher {intc(r0.teacher_params)}. Teacher-scored tokens per run: "
                 f"{intc(r0.scored_math)} math + {intc(r0.scored_short)} short.")]
    hdr = ["& & Updates & Presen- & Teacher & Student & Teacher & Fwd/ & Total & Peak & Merge & Merge \\\\",
           "Method & Seed & (skip.) & tations & pool & rollouts & scoring & bwd & & (MiB) & (s) & max KL \\\\"]
    write(TAB / "task3/t3_distill.tex",
          tabular("@{}ll r r rrrr r r r r@{}", hdr, rows, pre=SMALL, post=post),
          ["results/task3/summary/distill_costs.csv"],
          ["times in seconds unless marked; off-policy runs train on the shared teacher pool (its generation time is "
           "charged to each off run's total)",
           "merge max KL = largest per-token KL between merged and unmerged LoRA draft over 8 prompts"])

    # T3.3 common-prefix alignment: E[accept] and forward KL per bank x draft ----------------------------
    al = pd.read_csv(S3 / "align_bank_draft.csv")
    piv = lambda m: al.pivot(index="bank", columns="draft", values=m).reindex(index=BANKS, columns=DRAFTS)
    ea, fk, rk = piv("exp_accept"), piv("fkl"), piv("rkl")
    rows = [[BANK_TEX[b]] + [pct(ea.loc[b, d]) for d in DRAFTS] + [f(fk.loc[b, d], 4) for d in DRAFTS] for b in BANKS]
    rows.insert(3, "\\midrule")
    dh = " & ".join(DRAFT_TEX[d] for d in DRAFTS)
    t, b_ = draft_hdr(DRAFTS)
    hdr = ["& \\multicolumn{5}{c}{E[accept] $= 1-\\mathrm{TV}$ (\\%)} & \\multicolumn{5}{c}{Forward KL (nats/token)} \\\\",
           "\\cmidrule(lr){2-6}\\cmidrule(lr){7-11}", f"& {t} & {t} \\\\", f"Bank & {b_} & {b_} \\\\"]
    write(TAB / "task3/t3_align.tex", tabular("@{}l rrrrr rrrrr@{}", hdr, rows, pre=SMALL),
          ["results/task3/summary/align_bank_draft.csv"],
          ["mean over all response positions of each bank; first three banks are shared by all drafts, the student "
           "banks are sampled from each trained draft"])
    rows = [[BANK_TEX[b]] + [f(rk.loc[b, d], 4) for d in DRAFTS] for b in BANKS]
    rows.insert(3, "\\midrule")
    write(TAB / "task3/t3_align_rkl.tex", tabular("@{}l rrrrr@{}", [f"Bank & {dh} \\\\"], rows),
          ["results/task3/summary/align_bank_draft.csv"], ["reverse KL (nats/token), same banks as t3_align"])

    # T3.3b paired intervals: trained - original, on - off, seed spread ----------------------------------
    ab = pd.read_csv(S3 / "align_bootstrap.csv")
    sd = pd.read_csv(S3 / "align_seed_dispersion.csv", header=[0, 1], index_col=[0, 1])
    rows = []
    for b in BANKS:
        g = ab[ab.bank == b]
        cell = lambda a_, b_: (lambda r: cis(r["diff"], r.lo, r.hi, 2))(g[(g.a == a_) & (g.b == b_)].iloc[0])
        sds = [f(100 * sd.loc[(b, m), ("exp_accept", "std")], 2) for m in ("off", "on")]
        rows.append([BANK_TEX[b]] + [cell(d, "original") for d in DRAFTS[1:]] + [cell("on (seed mean)", "off (seed mean)")]
                    + sds)
    rows.insert(3, "\\midrule")
    t, b_ = draft_hdr(DRAFTS[1:])
    hdr = ["& \\multicolumn{4}{c}{trained $-$ original (pp)} & on $-$ off & \\multicolumn{2}{c}{seed s.d.\\ (pp)} \\\\",
           "\\cmidrule(lr){2-5}\\cmidrule(lr){7-8}",
           f"& {t} & (seed & & \\\\", f"Bank & {b_} & mean, pp) & off & on \\\\"]
    write(TAB / "task3/t3_align_ci.tex", tabular("@{}l rrrr r rr@{}", hdr, rows, pre=SMALL),
          ["results/task3/summary/align_bootstrap.csv", "results/task3/summary/align_seed_dispersion.csv"],
          [f"E[accept] differences, 95% paired bootstrap over {int(ab.n_prompts.iloc[0])} prompts (10,000 resamples)",
           "seed s.d. = standard deviation of bank-mean E[accept] across the two training seeds"])

    # T3.3c speculative output vs teacher samples (distributional consistency) --------------------------
    cs = pd.read_csv(S3 / "spec_vs_teacher_consistency.csv")
    rows = []
    for d in DRAFTS:
        g = cs[cs.draft == d].set_index("metric")
        rows.append([DRAFT_TEX[d], cis(g.loc["tv", "spec_minus_teacher"], g.loc["tv", "lo"], g.loc["tv", "hi"], 4),
                     cis(g.loc["fkl", "spec_minus_teacher"], g.loc["fkl", "lo"], g.loc["fkl", "hi"], 4),
                     cis(100 * g.loc["greedy_agree", "spec_minus_teacher"], 100 * g.loc["greedy_agree", "lo"],
                         100 * g.loc["greedy_agree", "hi"], 2)])
    L = cs[cs.metric == "response length (tokens)"].iloc[0]
    post = [note(f"Response length, exact spec.\\ $-$ teacher: {ci(L.spec_minus_teacher, L.lo, L.hi, 2)} tokens.")]
    write(TAB / "task3/t3_consistency.tex",
          tabular("@{}l rrr@{}", ["Draft scored & $\\Delta$ TV & $\\Delta$ forward KL & $\\Delta$ greedy agree (pp) \\\\"],
                  rows, pre=SMALL, post=post),
          ["results/task3/summary/spec_vs_teacher_consistency.csv"],
          [f"exact-speculative bank (original draft, gamma 4) minus teacher bank, per-prompt paired bootstrap 95% CI, "
           f"{int(cs.n_prompts.iloc[0])} prompts"])

    # T3.4 speculative decoding: acceptance, passes, throughput ------------------------------------------
    ss = pd.read_csv(S3 / "spec_summary.csv")
    sb = pd.read_csv(S3 / "spec_bootstrap.csv")
    ss["o"] = ss.draft.map(DRAFTS.index)
    ss = ss.sort_values(["gamma", "o"])
    rows, gp = [], None
    for _, r in ss.iterrows():
        if gp is not None and r.gamma != gp:
            rows.append("\\midrule")
        gp = r.gamma
        b = sb[(sb.gamma == r.gamma) & (sb.draft == r.draft) & (sb.metric == "spec tokens/s")]
        dtp = "--" if b.empty else cis(b.iloc[0]["diff"], b.iloc[0].lo, b.iloc[0].hi, 2)
        rows.append([DRAFT_TEX[r.draft], str(int(r.gamma)), pct(r.accepted_over_examined), pct(r.accepted_over_proposed),
                     f(r.mean_accepted_prefix_per_round, 3), f(r.target_passes_per_token, 3),
                     f(r.draft_passes_per_token, 3), f(r.spec_tok_per_s, 2), f(r.target_tok_per_s, 2), dtp])
    hdr = ["& & Acc./ & Acc./ & Acc.\\ prefix & Target & Draft & \\multicolumn{2}{c}{Tokens/s} & $\\Delta$ spec tok/s \\\\",
           "\\cmidrule(lr){8-9}",
           "Draft & $\\gamma$ & exam.\\ (\\%) & prop.\\ (\\%) & / round & passes/tok & passes/tok & spec & target & "
           "vs original \\\\"]
    write(TAB / "task3/t3_spec.tex", tabular("@{}lr rr r rr rr r@{}", hdr, rows, pre=SMALL),
          ["results/task3/summary/spec_summary.csv", "results/task3/summary/spec_bootstrap.csv"],
          [f"{int(ss.n_runs.iloc[0])} runs per row (120 prompts x 2 reps); acceptance pooled over runs (sum accepted / sum examined or proposed)",
           "Delta spec tok/s: paired bootstrap 95% CI over 120 prompts vs the original draft at the same gamma"])

    # T3.4b cost model ----------------------------------------------------------------------------------
    rows, gp = [], None
    for _, r in ss.iterrows():
        if gp is not None and r.gamma != gp:
            rows.append("\\midrule")
        gp = r.gamma
        rows.append([DRAFT_TEX[r.draft], str(int(r.gamma)), f(r.c, 3), f(r.v_gamma, 3), f(r.accepted_over_examined, 3),
                     f(r.break_even_alpha, 3), f(r.predicted_S_hat, 3), f(r.measured_speedup_S, 3),
                     f"{f(r.mean_per_prompt_speedup, 3)} [{f(r.speedup_lo, 3)}, {f(r.speedup_hi, 3)}]"])
    hdr = ["Draft & $\\gamma$ & $c$ & $v_\\gamma$ & $\\alpha$ & break-even $\\alpha$ & $\\hat S_\\gamma$ & $S$ & "
           "per-prompt $S$ [95\\% CI] \\\\"]
    write(TAB / "task3/t3_costmodel.tex", tabular("@{}lr rr r r rr l@{}", hdr, rows, pre=SMALL),
          ["results/task3/summary/spec_summary.csv"],
          ["c = draft step / target step, v = verify(gamma) / target step (medians over isolated prompt lengths 64/256/512)",
           "alpha = accepted/examined; S = mean target wall / mean spec wall; per-prompt S = mean of per-prompt ratios with bootstrap CI"])

    # T3.4c time decomposition and per-request latency --------------------------------------------------
    pr = pd.read_csv(S3 / "spec_per_run.csv")
    rows, gp = [], None
    for _, r in ss.iterrows():
        if gp is not None and r.gamma != gp:
            rows.append("\\midrule")
        gp = r.gamma
        x = pr[(pr.draft == r.draft) & (pr.gamma == r.gamma)]
        rows.append([DRAFT_TEX[r.draft], str(int(r.gamma)), f(r.draft_ms_per_tok, 2), f(r.verify_ms_per_tok, 2),
                     f(r.sample_ms_per_tok + r.rollback_ms_per_tok, 2), f(r.prefill_ms_per_tok + r.host_ms_per_tok, 2),
                     f(x.spec_wall_ms.mean(), 1), f(x.target_wall_ms.mean(), 1), pct(r.spec_eos_rate, 1),
                     pct(r.spec_trunc_rate, 1), f(r.spec_peak_alloc_mb, 1), f(r.target_peak_alloc_mb, 1)])
    hdr = ["& & \\multicolumn{4}{c}{Spec.\\ ms per generated token} & \\multicolumn{2}{c}{ms / request} "
           "& EOS & Trunc. & \\multicolumn{2}{c}{Peak (MiB)} \\\\",
           "\\cmidrule(lr){3-6}\\cmidrule(lr){7-8}\\cmidrule(lr){11-12}",
           "& & & & sample+ & prefill+ & & & & & & \\\\",
           "Draft & $\\gamma$ & draft & verify & rollback & host & spec & target & (\\%) & (\\%) & spec & target \\\\"]
    write(TAB / "task3/t3_spec_time.tex",
          tabular("@{}lr rrrr rr rr rr@{}", hdr, rows, pre=SMALL),
          ["results/task3/summary/spec_summary.csv", "results/task3/summary/spec_per_run.csv"],
          ["generation capped at 64 new tokens; latency = mean wall time per request over 240 runs",
           "both models stay loaded during target-only timing, so the two peak-memory columns share the draft's weights"])

    # T3.5 standalone quality -----------------------------------------------------------------------------
    qu = pd.read_csv(S3 / "quality.csv")
    models = ["target", *DRAFTS]
    W = ["math", "familiar", "shifted"]
    rows = []
    for mname in models:
        cells = [DRAFT_TEX[mname]]
        for w in W:
            r = qu[(qu.model == mname) & (qu.workload == w)].iloc[0]
            cells += [pct(r.acc), pct(r.eos, 1), pct(r.trunc, 1)]
        rows.append(cells)
    rows.insert(1, "\\midrule")
    nW = {w: int(qu[qu.workload == w].n.iloc[0]) for w in W}
    hdr = [" & " + " & ".join(f"\\multicolumn{{3}}{{c}}{{{w} ($n={nW[w]}$)}}" for w in W) + " \\\\",
           "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\\cmidrule(lr){8-10}",
           "Model & " + " & ".join(["acc & EOS & trunc."] * 3) + " \\\\"]
    write(TAB / "task3/t3_quality.tex", tabular("@{}l rrr rrr rrr@{}", hdr, rows, pre=SMALL),
          ["results/task3/summary/quality.csv"], ["all values in %; standalone generation of each model"])
    rows = []
    for mname in models:
        cells = [DRAFT_TEX[mname]]
        for w in W:
            r = qu[(qu.model == mname) & (qu.workload == w)].iloc[0]
            cells += [f(r.mean_tokens, 1)] + ([] if w == "math" else [pct(r.format_compliant)])
        rows.append(cells)
    rows.insert(1, "\\midrule")
    write(TAB / "task3/t3_quality_extra.tex",
          tabular("@{}l r rr rr@{}", ["& math & \\multicolumn{2}{c}{familiar} & \\multicolumn{2}{c}{shifted} \\\\",
                                      "\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}",
                                      "Model & tokens & tokens & format (\\%) & tokens & format (\\%) \\\\"], rows),
          ["results/task3/summary/quality.csv"], ["mean generated tokens and format compliance"])

    # T3.6 deployment: merged vs unmerged, amortized cost -------------------------------------------------
    um = pd.read_csv(S3 / "unmerged_vs_merged.csv").set_index("mode")
    iu = pd.read_csv(S3 / "isolated_costs_unmerged.csv").iloc[0]
    iso = pd.read_csv(S3 / "isolated_costs.csv")
    im = iso[(iso.draft == iu.draft) & (iso.prompt_len == iu.prompt_len)].iloc[0]
    rows = [["merged", f(um.loc["merged", "wall_ms"], 1), f(im.draft_step_ms, 2), f(im.c, 3), f(im.verify_g4_ms, 2)],
            ["unmerged (LoRA hooks)", f(um.loc["unmerged", "wall_ms"], 1), f(iu.draft_step_ms, 2), f(iu.c, 3),
             f(iu.verify_g4_ms, 2)]]
    write(TAB / "task3/t3_merge.tex",
          tabular("@{}l r r r r@{}", ["Draft weights & Spec.\\ wall / request (ms) & Draft step (ms) & $c$ & "
                                       "Verify $\\gamma{=}4$ (ms) \\\\"], rows, pre=SMALL),
          ["results/task3/summary/unmerged_vs_merged.csv", "results/task3/summary/isolated_costs*.csv"],
          [f"draft {iu.draft}, gamma 4, {int(um.loc['merged', 'tokens'])} generated tokens; isolated step costs at prompt "
           f"length {int(iu.prompt_len)}"])
    am = pd.read_csv(S3 / "amortized_cost.csv")
    am["o"] = am.draft.map(DRAFTS.index)
    rows = [[DRAFT_TEX[r.draft], str(int(r.gamma)), f(r.distillation_cost_s, 1), num(r.saving_per_request_vs_target_s, 3),
             num(r.saving_per_request_vs_original_draft_s, 3),
             "never" if _nan(r.break_even_requests_vs_original_draft) else intc(r.break_even_requests_vs_original_draft)]
            for _, r in am.sort_values(["o", "gamma"]).iterrows()]
    write(TAB / "task3/t3_amortized.tex",
          tabular("@{}lr r rr r@{}", ["& & Distillation & \\multicolumn{2}{c}{Saving per request (s)} & Break-even \\\\",
                                      "\\cmidrule(lr){4-5}",
                                      "Draft & $\\gamma$ & cost (s) & vs target & vs original draft & requests \\\\"], rows),
          ["results/task3/summary/amortized_cost.csv"],
          ["cost = training (+ teacher pool for off-policy) + merge; saving < 0 means slower; "
           "break-even = cost / saving vs original draft, 'never' when the saving is not positive"])

    # T3.7 matched continuations -----------------------------------------------------------------------
    runs = {d: pd.DataFrame([json.loads(l) for l in open(T3 / f"spec/{d}/per_run.jsonl", encoding="utf-8")])
            for d in DRAFTS if (T3 / f"spec/{d}/per_run.jsonl").exists()}
    x = runs[MATCHED["draft"]]
    x = x[(x.gamma == MATCHED["gamma"]) & x.prompt_id.isin(MATCHED["prompts"])].sort_values(["prompt_id", "rep"])
    rows = [[tex(r.prompt_id), str(int(r.rep)), f"``{tex(r.spec_text)}'' / ``{tex(r.target_text)}''",
             str(int(r.spec_tokens)), f"{int(r.accepted)}/{int(r.examined)}", str(int(r.target_passes)),
             f(r.spec_wall_ms, 1), f(r.target_wall_ms, 1)] for _, r in x.iterrows()]
    ident = "; ".join(f"{DRAFT_TEX[d]} {int((t.spec_text == t.target_text).sum())}/{len(t)}" for d, t in runs.items())
    post = [note(f"Runs whose speculative and target continuations are identical (all prompts, both $\\gamma$): {ident}.")]
    hdr = ["& & Output & & Acc./ & Target & \\multicolumn{2}{c}{Wall (ms)} \\\\", "\\cmidrule(lr){7-8}",
           "Prompt & Rep & spec.\\ / target & Tok. & exam. & passes & spec. & target \\\\"]
    write(TAB / "task3/t3_matched.tex",
          tabular("@{}l r l r r r r r@{}", hdr, rows, pre=SMALL, post=post),
          [f"results/task3/spec/*/per_run.jsonl"],
          [f"rule: {MATCHED['draft']} draft, gamma {MATCHED['gamma']}, prompts {MATCHED['prompts']} (first ID of each short workload)"])


def task3_figures():
    from task3_specdec import summarize as S

    fd = "report/figures/task3"
    S.fig_align_position(pd.read_csv(S3 / "align_by_position.csv"), fd)
    S.fig_distill("results/task3", fd)
    S.fig_spec_predicted(pd.read_csv(S3 / "spec_summary.csv"), fd)
    S.fig_time_breakdown(pd.read_csv(S3 / "spec_per_run.csv"), fd)
    S.fig_workload(pd.read_csv(S3 / "expected_vs_empirical_acceptance.csv"), pd.read_csv(S3 / "spec_by_workload.csv"), fd)


S2 = ROOT / "results/task2/summary"
T2_IMPL = ["dense", "tiled_recompute", "tiled_autograd", "sdpa_default", "sdpa_math", "sdpa_efficient", "sdpa_flash",
           "sdpa_cudnn"]
T2_RUNS = [("dense", 4, "mixed"), ("dense", 8, "mixed"), ("dense", 16, "mixed"), ("dense", 16, "near"),
           ("dense+test-time W=64", 16, "mixed"), ("dense+test-time W=64", 16, "near"),
           ("window", 4, "near"), ("window", 8, "near"), ("window", 16, "near"), ("window", 16, "mixed"),
           ("linear", 4, "mixed"), ("linear", 8, "mixed"), ("linear", 16, "mixed"),
           ("local_dilated", 4, "mixed"), ("local_dilated", 16, "mixed"), ("hybrid", 16, "mixed")]
T2_ARCH = {"dense": "dense", "dense+test-time W=64": "dense, test-time $W{=}64$", "window": "window $W{=}64$",
           "linear": "linear", "local_dilated": "local/dilated", "hybrid": "B3 hybrid"}
T2_METH = ["full_fp16", "evict_sink_recent", "evict_question_aware", "int4_token", "int4_channel_k", "hybrid_fp16_int2"]
T2_METH_TEX = {"full_fp16": "-- full FP16", "evict_sink_recent": "C2a sink+recent",
               "evict_question_aware": "C2b question-aware", "int4_token": "C3a INT4 token-wise",
               "int4_channel_k": "C3b INT4 channel-K", "hybrid_fp16_int2": "C4 FP16/INT2 hybrid"}


def task2_tables():
    # ---- Part A: exact attention at the longest length
    a = pd.read_csv(S2 / "a_ops.csv")
    L = int(a.L.max())
    rows = []
    for dt in ("fp32", "fp16"):
        for im in T2_IMPL:
            r = a[(a.L == L) & (a.dtype == dt) & (a.impl == im)]
            if r.empty:
                continue
            r = r.iloc[0]
            if r.status != "ok":
                rows.append([dt.upper(), tex(im), f"\\multicolumn{{5}}{{l}}{{{tex(r.status)}}}"])
                continue
            rows.append([dt.upper(), tex(im), sci(r.out_rel), sci(r.dq_rel), f(r.fwd_ms, 2), f(r.fwdbwd_ms, 2),
                         f(r.fwdbwd_peak_alloc_MB, 1)])
    hdr = ["dtype & implementation & out.\\ rel.\\ err. & $dQ$ rel.\\ err. & fwd (ms) & fwd+bwd (ms) & peak (MiB) \\\\"]
    write(TAB / "task2/t2_ops.tex", tabular("@{}l l r r r r r@{}", hdr, rows, pre=SMALL,
          post=[note(f"$L={L:,}$, $B=2$, $H=4$, $d=64$; errors vs the FP32 dense reference; mean of 10 warmed "
                     "repetitions; peak = allocated memory during forward+backward.")]),
          ["results/task2/summary/a_ops.csv"], ["errors 3 significant digits; ms 2 decimals; MiB 1 decimal"])

    # ---- Part B: MQAR accuracy (own K, mean +- s.d. over 3 seeds)
    b = pd.read_csv(S2 / "b_accuracy_own_K.csv")
    rows = []
    for arch, K, reg in T2_RUNS:
        cells = []
        for ev in ("near", "far", "mixed"):
            r = b[(b.arch == arch) & (b.trained_K == K) & (b.trained_regime == reg) & (b.eval_regime == ev)]
            cells.append("--" if r.empty else f"{pct(r.iloc[0]['mean'])} $\\pm$ {pct(r.iloc[0]['std'])}")
        rows.append([T2_ARCH[arch], str(K), reg, *cells, pct(1 / K)])
    hdr = ["architecture & $K$ & trained on & near & far & mixed & $1/K$ \\\\"]
    write(TAB / "task2/t2_mqar.tex", tabular("@{}l r l r r r r@{}", hdr, rows, pre=SMALL,
          post=[note("Final-test accuracy (\\%) at the trained $K$, mean $\\pm$ s.d.\\ over seeds 6304--6306; "
                     "class chance $1/64 = 1.56\\%$.")]),
          ["results/task2/summary/b_accuracy_own_K.csv"], ["percent 2 decimals"])

    # ---- Part B: forward-only inference sweep
    s = pd.read_csv(S2 / "b_inference_sweep.csv")
    Ts = sorted(s["T"].unique())
    impls = list(dict.fromkeys(s.impl))
    rows = []
    for im in impls:
        cell = []
        for T in Ts:
            r = s[(s["T"] == T) & (s.impl == im)].iloc[0]
            cell.append(stack(f(r.ms, 2), f"{f(r.peak_alloc_MB, 1)} MiB") if r.status == "ok" else tex(r.status))
        rows.append([tex(im)] + cell)
    hdr = ["implementation & " + " & ".join(f"$T={T:,}$" for T in Ts) + " \\\\"]
    write(TAB / "task2/t2_sweep.tex", tabular("@{}l " + "r " * len(Ts) + "@{}", hdr, rows, pre=SMALL,
          post=[note("Forward-only operator time (ms, mean of 10 warmed repetitions) over peak allocated memory; "
                     "random $q,k,v$, $B=2$, $H=4$, $d=32$.")]),
          ["results/task2/summary/b_inference_sweep.csv"], ["ms 2 decimals; MiB 1 decimal"])

    # ---- Part C: matched INT4 budget
    m = pd.read_csv(S2 / "c_matched_budget_table.csv").set_index("method")
    pos = pd.read_csv(S2 / "c_by_position.csv").set_index("method")
    rows = []
    for k in T2_METH:
        r = m.loc[k]
        ev = "--" if _nan(r.evidence_retained) else pct(r.evidence_retained)
        # eviction keeps FP16 values (nothing reconstructed), so a reconstruction error does not apply
        kv = "--" if _nan(r.k_rel_err) or k.startswith("evict") else f"{r.k_rel_err:.5f} / {r.v_rel_err:.5f}"
        rows.append([T2_METH_TEX[k].lstrip("- "), pct(r.exact_match), pct(r.exact_match_given_ref_correct),
                     f"{r.answer_nll_mean:.6f}", f"{r.post_prefill_kl:.4f}", ev, pct(r.fraction_fp16_bytes),
                     kv, " / ".join(pct(pos.loc[k, p], 1) for p in ("start", "middle", "end"))])
    hdr = ["method & EM & EM$|$ref & answer NLL & KL & evid. & bytes & K / V rel.\\ err. & EM start/mid/end \\\\"]
    n = int(m.loc["full_fp16", "n_prompts"])
    write(TAB / "task2/t2_kv.tex", tabular("@{}l r r r r r r r r@{}", hdr, rows, pre=TINYSEP,
          post=[note(f"{n} prompts, Qwen2.5-1.5B-Instruct. EM = exact match (\\%); EM$|$ref = EM on prompts the "
                     "FP16 reference answered correctly; KL = post-prefill KL to FP16; evid.\\ = marked evidence "
                     "positions kept in FP16 (\\%); bytes = context bytes as \\% of FP16.")]),
          ["results/task2/summary/c_matched_budget_table.csv", "results/task2/summary/c_by_position.csv"],
          ["percent 2 decimals (by position 1); NLL 6 decimals; KL 4 decimals; rel. err. 5 decimals"])

    bt = pd.read_csv(S2 / "c_bootstrap.csv")
    rows = []
    for _, r in bt.iterrows():
        d = 2 if "pp" in r.metric else 6
        rows.append([f"{T2_METH_TEX[r.a].split(' ', 1)[1]} $-$ {T2_METH_TEX[r.b].split(' ', 1)[1]}",
                     "EM (pp)" if "pp" in r.metric else "answer NLL", ci(r["diff"], r.lo, r.hi, d)])
    hdr = ["comparison & metric & difference [95\\% CI] \\\\"]
    write(TAB / "task2/t2_kv_boot.tex", tabular("@{}l l r@{}", hdr, rows, pre=SMALL,
          post=[note(f"Paired bootstrap over {int(bt.n_prompts.iloc[0])} prompts, "
                     f"{int(bt.n_resamples.iloc[0]):,} resamples.")]),
          ["results/task2/summary/c_bootstrap.csv"], ["pp 2 decimals; NLL 6 decimals"])

    be = pd.read_csv(S2 / "c_bench.csv")
    rows = [[str(int(r.B)), f"{int(r.L):,}", f(r.fp16_MB, 2), f(r.serialized_MB, 2), f(r.pack_ms, 2),
             f(r.unpack_ms, 2), f(r.decode_fp16_ms, 2), f(r.decode_packed_ms, 2), f(r.decode_fp16_peak_MB, 1),
             f(r.decode_packed_peak_MB, 1)] for _, r in be.iterrows()]
    hdr = ["$B$ & $L$ & FP16 & packed & pack & unpack & dec.\\ FP16 & dec.\\ packed & peak FP16 & peak packed \\\\",
           " & & (MiB) & (MiB) & (ms) & (ms) & (ms) & (ms) & (MiB) & (MiB) \\\\"]
    write(TAB / "task2/t2_bench.tex", tabular("@{}r r r r r r r r r r@{}", hdr, rows, pre=TINYSEP,
          post=[note(f"Independent INT4 (channel-K / token-V) packed-cache benchmark, "
                     f"{int(be.reps.iloc[0])} warmed repetitions; decode = one step with unpacking before SDPA.")]),
          ["results/task2/summary/c_bench.csv"], ["MiB and ms 2 decimals; peak MiB 1 decimal"])


# ----------------------------------------------------------------------------- compact main-body tables
def key_tables():
    """Compact headline tables for the main body (subsets of t1_quality, t2_kv and t3_spec; same sources)."""
    # Task 1: all P/Q conditions, pruning and quantization side by side
    Q = pd.read_csv(S1 / "quality_table.csv").set_index("condition").reindex(T1_ORDER)

    def cells(c):
        if c is None:
            return [""] * 5
        r = Q.loc[c]
        mark = "$^{\\ast}$" if int(r.hs_n) < 2000 else ""
        return [t1_name(c), f(r.storage_total_bytes / 2 ** 20, 1), ppl(r.wikitext2_test_ppl), ppl(r.c4_validation_ppl),
                sf(r.hs_acc_norm_paired_dpp_vs_fp16, 2) + mark]

    P = [c for c in T1_ORDER if c.startswith("p")]
    Qc = [c for c in T1_ORDER if c.startswith("q")]
    Qc += [None] * (len(P) - len(Qc))
    r0 = Q.loc["fp16"]
    rows = ["\\multicolumn{11}{@{}l}{FP16: " + f(r0.storage_total_bytes / 2 ** 20, 1) + " MiB, WikiText-2 PPL "
            + ppl(r0.wikitext2_test_ppl) + ", C4 PPL " + ppl(r0.c4_validation_ppl) + ", HellaSwag acc\\textsubscript{norm} "
            + pct(r0.hs_acc_norm) + "\\%} \\\\", "\\midrule"]
    rows += [cells(p) + [""] + cells(q) for p, q in zip(P, Qc)]
    one = "Cond. & MiB & WT2 & C4 & $\\Delta$HS"
    hdr = [one + " & & " + one + " \\\\"]
    n_w, n_c = int(r0.wikitext2_test_N), int(r0.c4_validation_N)
    write(TAB / "task1/t1_key.tex",
          tabular("@{}l r r r r c l r r r r@{}", hdr, rows, pre=SMALL,
                  post=[note(f"WT2/C4: perplexity on {n_w:,}/{n_c:,} scored tokens. $\\Delta$HS: paired change in "
                             "HellaSwag acc\\textsubscript{norm} vs FP16 (pp) on 2,000 examples; "
                             "$^{\\ast}$ first 512 examples.")]),
          ["results/task1/summary/quality_table.csv"], ["subset of t1_quality (all conditions, fewer columns)"])

    # Task 2: matched INT4-budget KV fidelity
    m = pd.read_csv(S2 / "c_matched_budget_table.csv").set_index("method")
    rows = []
    for k in T2_METH:
        r = m.loc[k]
        ev = "--" if _nan(r.evidence_retained) else pct(r.evidence_retained)
        rows.append([T2_METH_TEX[k].lstrip("- "), pct(r.exact_match), f"{r.answer_nll_mean:.6f}",
                     f"{r.post_prefill_kl:.4f}", ev, pct(r.fraction_fp16_bytes)])
    hdr = ["Method & EM (\\%) & Answer NLL & KL & Evid.\\ (\\%) & Bytes (\\%) \\\\"]
    write(TAB / "task2/t2_key.tex", tabular("@{}l r r r r r@{}", hdr, rows, pre=SMALL),
          ["results/task2/summary/c_matched_budget_table.csv"], ["subset of t2_kv (fewer columns)"])

    # Task 3: speculative decoding, gamma 2 and 4 side by side
    ss = pd.read_csv(S3 / "spec_summary.csv")
    sb = pd.read_csv(S3 / "spec_bootstrap.csv")

    def spec(d, g):
        r = ss[(ss.draft == d) & (ss.gamma == g)].iloc[0]
        b = sb[(sb.gamma == g) & (sb.draft == d) & (sb.metric == "spec tokens/s")]
        dtp = "--" if b.empty else cis(b.iloc[0]["diff"], b.iloc[0].lo, b.iloc[0].hi, 2)
        return [pct(r.accepted_over_proposed), f(r.target_passes_per_token, 3), f(r.spec_tok_per_s, 2), dtp]

    rows = [[DRAFT_TEX[d]] + spec(d, 2) + [""] + spec(d, 4) for d in DRAFTS]
    hdr = ["& \\multicolumn{4}{c}{$\\gamma=2$} & & \\multicolumn{4}{c}{$\\gamma=4$} \\\\",
           "\\cmidrule(lr){2-5}\\cmidrule(lr){7-10}",
           "Draft & Acc./prop. & Tgt/tok & Tok/s & $\\Delta$ tok/s & & Acc./prop. & Tgt/tok & Tok/s & $\\Delta$ tok/s \\\\"]
    write(TAB / "task3/t3_key.tex", tabular("@{}l rrrr c rrrr@{}", hdr, rows, pre=SMALL,
          post=[note("Acc./prop.: accepted/proposed (\\%); Tgt/tok: target passes per output token; Tok/s: speculative "
                     "tokens/s; $\\Delta$ tok/s: paired bootstrap 95\\% CI vs original over 120 prompts.")]),
          ["results/task3/summary/spec_summary.csv", "results/task3/summary/spec_bootstrap.csv"],
          ["subset of t3_spec (fewer columns)"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["task1", "task2", "task3", "key"])
    ap.add_argument("--no-figures", action="store_true")
    a = ap.parse_args()
    if a.only in (None, "task1"):
        task1_tables()
        if not a.no_figures:
            task1_figures()
    if a.only in (None, "task2"):
        task2_tables()
    if a.only in (None, "task3"):
        task3_tables()
        if not a.no_figures:
            task3_figures()
    if a.only in (None, "key"):
        key_tables()


if __name__ == "__main__":
    main()
