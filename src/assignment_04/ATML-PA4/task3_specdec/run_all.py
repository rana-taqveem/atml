"""Schedule every Task 3 job (resumable). Timing jobs run exclusively.

    python -m task3_specdec.run_all --gpus 0,1 --hours 11.3 [--smoke] [--only a,b] [--redo job --redo-tag label]
"""
from __future__ import annotations

import argparse

from common.runner import Job, run_jobs
from common.store import Store
from common.utils import load_config

from task1_compress.run_all import DATA_DONE

DRAFTS = ["original", "off_s6304", "off_s6305", "on_s6304", "on_s6305"]


def jobs(path: str, cfg: dict) -> list[Job]:
    R = cfg["results_root"]
    d = lambda p: f"{R}/{p}/DONE.json"
    m = lambda mod, *a: ["-m", f"task3_specdec.{mod}", "--config", path, *a]
    out = [Job("t3_data", ["-m", "common.setup_data_job", "--public"], DATA_DONE, [], 1.0, gpu=False),
           Job("t3_sampler", m("sampler_tests"), d("sampler"), ["t3_data"], 0.2)]
    for b, h in (("teacher", 0.5), ("original_draft", 0.3), ("exact_spec_original_gamma4", 0.5)):
        out.append(Job(f"t3_bank_{b}", m("banks", b), d(f"banks/{b}"), ["t3_sampler"], h))
    out.append(Job("t3_pool", m("distill", "pool"), d("pool"), ["t3_data"], 0.3))
    trains = []
    for meth in ("off", "on"):
        for s in cfg["distill"]["seeds"]:
            n = f"{meth}_s{s}"
            deps = ["t3_pool"] if meth == "off" else ["t3_data"]
            out.append(Job(f"t3_train_{n}", m("distill", "train", "--method", meth, "--seed", str(s)),
                           d(f"train/{n}"), deps, 0.4 if meth == "off" else 1.0))
            out.append(Job(f"t3_bank_student_{n}", m("banks", f"student_{n}"), d(f"banks/student_{n}"),
                           [f"t3_train_{n}"], 0.3))
            trains.append(f"t3_train_{n}")
    out.append(Job("t3_merge_check", m("distill", "merge_check"), d("merge_check"), trains, 0.1))
    banks = [j.name for j in out if j.name.startswith("t3_bank_")]
    out.append(Job("t3_align", m("align"), d("align"), banks, 0.4))
    for dr in DRAFTS:
        deps = ["t3_sampler"] + ([] if dr == "original" else [f"t3_train_{dr}"])
        out.append(Job(f"t3_spec_{dr}", m("spec_bench", dr), d(f"spec/{dr}"), deps, 0.8, exclusive=True))
    for mdl in ["target"] + DRAFTS:
        deps = ["t3_data"] + ([] if mdl in ("target", "original") else [f"t3_train_{mdl}"])
        out.append(Job(f"t3_quality_{mdl}", m("quality", mdl), d(f"quality/{mdl}"), deps, 0.2))
    out.append(Job("t3_summarize", m("summarize"), d("summary"),
                   [j.name for j in out if j.name not in ("t3_data",)], 0.1, gpu=False))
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
    path = "configs/task3_smoke.yaml" if a.smoke else "configs/task3.yaml"
    cfg = load_config(path)
    status = run_jobs(jobs(path, cfg), a.gpus.split(","), a.hours, only=[x for x in a.only.split(",") if x],
                      redo=[x for x in a.redo.split(",") if x], redo_tag=a.redo_tag,
                      store=Store())
    left = [k for k, v in status.items() if v != "done"]
    print("REMAINING JOBS:", ", ".join(left) if left else "none")


if __name__ == "__main__":
    main()
