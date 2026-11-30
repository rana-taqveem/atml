import os
import shutil
import subprocess
import sys

import torch

from conftest import ROOT, write_cfg


def test_answer_extraction():
    from task3_specdec.common3 import extract_math, math_correct, short_eval

    assert extract_math("so 3 + 4 = 7. The answer is 1,234.") == "1234"
    assert math_correct("Thus \boxed{18} apples", "18") == 1
    assert math_correct("no number", "5") == 0
    assert short_eval("February\n", "February") == {"correct": 1, "format_compliant": 1, "extracted": "february"}
    assert short_eval("The month is February", "February")["correct"] == 0


def test_bank_positions_match_staff_rule():
    import random

    from task3_specdec.banks import positions

    seq_len = 150
    rng = random.Random("PA4-banks-v1:6304:GSM8K-0000:teacher")   # staff script, verbatim logic
    ref = []
    for lo, hi, n in [(1, 16, 8), (17, 32, 8), (33, 64, 16), (65, 192, 16)]:
        cand = list(range(lo, min(hi, seq_len) + 1))
        ref.extend(sorted(rng.sample(cand, min(n, len(cand)))))
    assert positions("GSM8K-0000", "teacher", seq_len) == ref


def test_task3_pipeline(tiny_model, tiny_draft, data_root):
    out = ROOT / "results_test" / "task3"
    if out.exists():
        shutil.rmtree(out)
    cfg = write_cfg("task3_tiny.yaml", f"""
inherit: {ROOT / 'configs' / 'task3_smoke.yaml'}
results_root: results_test/task3
sampler: {{n_sequences: 3000, n_real_prompts: 1, real_models_on_cpu: true}}
banks: {{n_prompts: 2}}
distill: {{quota: {{math: 300, short: 40}}, limit_pool_prompts: 3, short_pool_tokens: 40, pool_batch: 4}}
spec: {{n_prompts: 2, reps: 1, max_new: 12, fixed64_prompts: 1, cost_prompt_lengths: [32], cost_reps: 2,
        unmerged_prompts: 1}}
quality: {{n_prompts: 6, reps: 1, cap_math: 8, cap_short: 4, batch: 4}}
align: {{banks: [teacher, original_draft, exact_spec_original_gamma4, student_off_s6304, student_on_s6304],
         drafts: [original, off_s6304, on_s6304]}}
""")
    env = dict(os.environ, PA4_T3_TARGET=tiny_model, PA4_T3_DRAFT=tiny_draft)
    steps = [("sampler_tests",), ("banks", "teacher"), ("banks", "original_draft"),
             ("banks", "exact_spec_original_gamma4"), ("distill", "pool"),
             ("distill", "train", "--method", "off", "--seed", "6304"),
             ("distill", "train", "--method", "on", "--seed", "6304"),
             ("banks", "student_off_s6304"), ("banks", "student_on_s6304"), ("align",),
             ("spec_bench", "original"), ("spec_bench", "off_s6304"), ("quality", "target"), ("quality", "on_s6304"),
             ("summarize",)]
    # merge_check needs all four trained drafts; give summarize a stand-in file so its merge path is exercised
    from common.utils import write_json
    (out / "merge_check").mkdir(parents=True, exist_ok=True)
    write_json([{"draft": d, "max_abs_logit_diff": 0.0, "max_kl": 0.0, "merge_seconds": 1.0, "n_prompts": 1}
                for d in ("off_s6304", "on_s6304")], out / "merge_check/merge_check.json")
    for s in steps:
        r = subprocess.run([sys.executable, "-m", f"task3_specdec.{s[0]}", "--config", cfg, *s[1:]], cwd=ROOT, env=env,
                           capture_output=True, text=True)
        assert r.returncode == 0, (s, r.stdout[-3000:], r.stderr[-5000:])
    from common.utils import read_json, read_jsonl
    st = read_json(out / "sampler/sampler_tests.json")
    assert st["pass"] and st["real_models"]["max_split_prefill_abs"] < 1e-3 and st["real_models"]["max_cache_rows_tv"] < 1e-4
    c = read_json(out / "train/off_s6304/costs.json")
    assert c["scored_tokens"] == {"math": 300, "short": 40}
    log = read_jsonl(out / "train/off_s6304/log.jsonl")
    assert sum(r["tokens"] for r in log) == 340 and all(r["tokens"] == 256 for r in log[:-1])
    con = read_json(out / "train/on_s6304/costs.json")
    assert con["scored_tokens"] == {"math": 300, "short": 40} and con["student_rollout_s"] > 0
    assert (out / "summary/spec_summary.csv").exists() and (out / "summary/align_bank_draft.csv").exists()
    import pandas as pd
    dc = pd.read_csv(out / "summary/distill_costs.csv")
    assert dc.columns.is_unique and dc.max_abs_logit_diff.notna().all()
