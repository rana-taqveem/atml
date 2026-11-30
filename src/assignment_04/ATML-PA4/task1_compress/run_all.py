"""Schedule every Task 1 job on the available GPUs (resumable; finished jobs are skipped).

    python -m task1_compress.run_all --gpus 0,1 --hours 11.3 [--smoke] [--only a,b] [--redo job --redo-tag label]
"""
from __future__ import annotations

import argparse

from common.runner import Job, run_jobs
from common.store import Store
from common.utils import load_config

DATA_DONE = "external/atml-pa4-datasets/data/public_locked/DONE.json"


def jobs(cfg_path: str, cfg: dict) -> list[Job]:
    R = cfg["results_root"]
    J = ["-m", "task1_compress.jobs", "--config", cfg_path]
    d = lambda p: f"{R}/{p}/DONE.json"
    out = [Job("t1_data", ["-m", "common.setup_data_job", "--public"], DATA_DONE, [], 1.0, gpu=False)]
    cond = lambda n, deps, h: Job(f"t1_{n}", J + ["condition", n], d(f"conditions/{n}"), ["t1_data"] + deps, h)
    out.append(cond("fp16", [], 0.25))
    out.append(Job("t1_calib_dense", J + ["calib_dense"], d("calib_dense"), ["t1_data"], 0.3))
    for s in cfg["sparsities"]:
        k = int(round(s * 100))
        out.append(cond(f"p1_s{k}", [], 0.2))
        out.append(cond(f"p2_s{k}", [], 0.2))
    out.append(cond("p2_24_s50", [], 0.15))
    out.append(Job("t1_probe_prune", J + ["probe_prune"], d("sensitivity/prune_probe"), ["t1_calib_dense"], 0.3))
    out.append(Job("t1_select_p3", J + ["select_p3"], d("selection/p3"), ["t1_probe_prune"], 0.6))
    for s in cfg["p3"]["targets"]:
        out.append(cond(f"p3_s{int(round(s * 100))}", ["t1_select_p3"], 0.2))
    for b in cfg["bits"]:
        out.append(cond(f"q1_b{b}", [], 0.2))
        out.append(cond(f"q2_b{b}", ["t1_calib_dense"], 0.2))
    out.append(Job("t1_probe_quant", J + ["probe_quant"], d("sensitivity/quant_probe"), ["t1_calib_dense"], 0.4))
    out.append(Job("t1_select_q3", J + ["select_q3"], d("selection/q3"), ["t1_probe_quant"], 0.2))
    for b in cfg["q3"]["budgets"]:
        out.append(cond(f"q3_int{b}", ["t1_select_q3"], 0.2))
    out.append(Job("t1_resources", J + ["resources"], d("resources_exclusive"), ["t1_calib_dense"], 0.3,
                   exclusive=True))
    conds = [j.name for j in out if j.name.startswith(("t1_fp16", "t1_p", "t1_q")) and "probe" not in j.name
             and "select" not in j.name]
    out.append(Job("t1_summarize", ["-m", "task1_compress.summarize", "--config", cfg_path],
                   d("summary"), conds + ["t1_resources", "t1_select_p3", "t1_select_q3"], 0.1, gpu=False))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpus", default="0")
    ap.add_argument("--hours", type=float, default=11.3)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--only", default="")
    ap.add_argument("--redo", default="", help="re-run these finished jobs and their dependents")
    ap.add_argument("--redo-tag", default="", help="label for the archive; each tag is applied once")
    a = ap.parse_args()
    path = "configs/task1_smoke.yaml" if a.smoke else "configs/task1.yaml"
    cfg = load_config(path)
    status = run_jobs(jobs(path, cfg), a.gpus.split(","), a.hours, only=[x for x in a.only.split(",") if x],
                      redo=[x for x in a.redo.split(",") if x], redo_tag=a.redo_tag,
                      store=Store())
    left = [k for k, v in status.items() if v != "done"]
    print("REMAINING JOBS:", ", ".join(left) if left else "none")


if __name__ == "__main__":
    main()
