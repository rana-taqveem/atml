"""Materialize the course data once and mirror it through the run store.

    python -m common.setup_data_job --public        # Task 1 windows, HellaSwag, GSM8K (CPU + internet)
    python -m common.setup_data_job --prefix-banks  # Task 3 teacher/original-draft banks (CUDA GPU)

Runs the supplied `scripts/setup_data.py` inside the data repository clone; later sessions pull the
generated files (and the revision lock) from the store instead of re-downloading.
"""
from __future__ import annotations

import argparse
import subprocess
import sys

from .data import data_root
from .store import Store
from .utils import ROOT, done_marker

PUB = "data/public_locked"
BANK = "data/prefix_banks"
LOCK = "data/local_source_revisions.json"


def rel(p: str) -> str:
    return (data_root() / p).relative_to(ROOT).as_posix()


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--public", action="store_true")
    g.add_argument("--prefix-banks", action="store_true")
    ap.add_argument("--limit-prefix-prompts", type=int)
    a = ap.parse_args()
    st = Store()
    target = PUB if a.public else BANK
    marker = f"{rel(target)}/DONE.json"
    st.pull(rel(LOCK))
    if st.exists(marker):
        st.pull(rel(target))
        print(f"[data] pulled {target} from the run store")
        return
    # --force: anything present without a DONE marker is partial or a smoke (limited) bank
    cmd = [sys.executable, "scripts/setup_data.py", "--public" if a.public else "--prefix-banks", "--force"]
    if a.limit_prefix_prompts:
        cmd += ["--limit-prefix-prompts", str(a.limit_prefix_prompts)]
    print("[data] running", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=data_root(), check=True)
    if a.public:
        subprocess.run([sys.executable, "scripts/check_setup.py"], cwd=data_root(), check=True)
    st.push(rel(LOCK))
    if a.limit_prefix_prompts:  # smoke bank: marked DONE_LIMITED, so a full run always regenerates it
        done_marker(data_root() / target / "DONE_LIMITED.json", limit=a.limit_prefix_prompts)
        st.push(rel(target))
        return
    done_marker(data_root() / target / "DONE.json")
    st.push(rel(target))


if __name__ == "__main__":
    main()
