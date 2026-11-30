"""Schedule every Task 2 job (resumable).

    python -m task2_attention.run_all --gpus 0,1 --hours 11.3 [--smoke] [--only a,b] [--redo job --redo-tag label]
"""
from __future__ import annotations

import argparse

from common.runner import Job, run_jobs
from common.store import Store
from common.utils import ROOT, load_config, read_json, rel


def b3_ready(cfg: dict) -> bool:
    """The author's B3 prediction is in the repository, so the gated B3 final test may run."""
    return (ROOT / cfg["mqar"]["b3_prediction_file"]).exists()


def jobs(path: str, cfg: dict) -> list[Job]:
    R = cfg["results_root"]
    d = lambda p: f"{R}/{p}/DONE.json"
    out = [Job("t2a_ops", ["-m", "task2_attention.bench_ops", "--config", path], d("ops"), [], 0.5, exclusive=True)]
    M = ["-m", "task2_attention.mqar_train", "--config", path]
    tests, b3_tests = [], []
    for arch, K, reg in cfg["mqar"]["runs"]:
        tag = f"{arch}_K{K}_{reg}"
        args = ["--arch", arch, "--k", str(K), "--regime", reg]
        if arch == "hybrid":   # B3: train now; final test only after the prediction file exists (gated job)
            out.append(Job(f"t2b_{tag}", M + ["group"] + args, d(f"mqar_group/{tag}_train"), [], 0.3))
            out.append(Job(f"t2b_{tag}_test", M + ["group_test"] + args, d(f"mqar_group/{tag}"), [f"t2b_{tag}"], 0.1))
            b3_tests.append(f"t2b_{tag}_test")
        else:
            out.append(Job(f"t2b_{tag}", M + ["group"] + args, d(f"mqar_group/{tag}"), [], 0.3))
            tests.append(f"t2b_{tag}")
    out.append(Job("t2b_sweep", M + ["sweep"], d("mqar_sweep"), [], 0.2, exclusive=True))
    K = ["-m", "task2_attention.kv_eval", "--config", path]
    out.append(Job("t2c_validate", K + ["validate"], d("kv_validate"), [], 0.2))
    out.append(Job("t2c_eval", K + ["eval"], d("kv_eval"), ["t2c_validate"], 1.0))
    out.append(Job("t2c_bench", ["-m", "task2_attention.kv_bench", "--config", path], d("kv_bench"),
                   ["t2c_validate"], 0.3, exclusive=True))
    out.append(Job("t2_summarize", ["-m", "task2_attention.summarize", "--config", path], d("summary"),
                   ["t2a_ops", "t2b_sweep", "t2c_eval", "t2c_bench"] + tests + (b3_tests if b3_ready(cfg) else []),
                   0.1, gpu=False))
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
    path = "configs/task2_smoke.yaml" if a.smoke else "configs/task2.yaml"
    cfg = load_config(path)
    st = Store()
    summary_done = f"{cfg['results_root']}/summary/DONE.json"
    if b3_ready(cfg) and st.exists(summary_done):
        # a summary built before the B3 test exists is stale once the prediction is in: rebuild it after B3
        flag = f"{cfg['results_root']}/summary/b3_included.json"
        included = st.pull(flag) and read_json(rel(flag)).get("b3_test_included", False)
        if not included:
            print("[run_all] summary predates the B3 test: it will be rebuilt after t2b_hybrid_*_test", flush=True)
            st.delete(summary_done)
    status = run_jobs(jobs(path, cfg), a.gpus.split(","), a.hours, only=[x for x in a.only.split(",") if x],
                      redo=[x for x in a.redo.split(",") if x], redo_tag=a.redo_tag,
                      store=st)
    left = [k for k, v in status.items() if v != "done"]
    print("REMAINING JOBS:", ", ".join(left) if left else "none")


if __name__ == "__main__":
    main()
