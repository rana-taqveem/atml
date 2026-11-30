"""Tiny dependency-aware job runner for Kaggle/Colab sessions (adapted from PA3).

Each job is a shell command with dependencies, an estimated duration and a "done" path in
the run store. Re-running the same notebook resumes: finished jobs are skipped, training
jobs resume from their latest recovery checkpoint. GPU jobs are placed on free GPUs
(one job per GPU, CUDA_VISIBLE_DEVICES); a job is not started if its estimate exceeds the
remaining session budget. Training jobs receive the remaining budget as --max-hours.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field

from .store import Store
from .utils import ROOT, ensure_dir


@dataclass
class Job:
    name: str
    cmd: list[str]
    done: str                       # store path whose existence marks completion
    deps: list[str] = field(default_factory=list)
    hours: float = 1.0              # rough estimate on a T4
    gpu: bool = True
    budget_flag: str | None = None  # e.g. "--max-hours": pass remaining time to the job
    exclusive: bool = False         # timing benchmark: run alone on the machine (no other jobs)


def redo_jobs(jobs: list[Job], names: list[str], store: Store, tag: str) -> list[str]:
    """Mark finished jobs for re-running: archive their outputs, then delete them so they run again.

    Every job that depends (directly or transitively) on a named job is redone too, so nothing
    downstream keeps results built from the old outputs. A job's outputs are the directory holding
    its DONE marker; they are copied to <results root>/_archive/<tag>/<same path> before deletion.
    The redo happens once per tag (marker <results root>/_archive/<tag>/REDO.json), so leaving
    REDO set in the notebook and resuming in a later session does not throw away new results.
    """
    import json
    import re

    if not tag or not re.fullmatch(r"[A-Za-z0-9._-]+", tag):
        raise SystemExit("[redo] give a short label (letters, digits, . _ -), e.g. REDO_TAG = 'q3-exact-bytes'")
    by_name = {j.name: j for j in jobs}
    unknown = [n for n in names if n not in by_name]
    if unknown:
        raise SystemExit(f"[redo] unknown job name(s): {', '.join(unknown)}")
    todo = set(names)
    while True:
        more = {j.name for j in jobs if j.name not in todo and any(d in todo for d in j.deps)}
        if not more:
            break
        todo |= more
    bad = [n for n in todo if not by_name[n].done.startswith("results")]
    if bad:
        raise SystemExit(f"[redo] refusing to redo non-result job(s): {', '.join(bad)}")
    order = [j for j in jobs if j.name in todo]
    results_root = order[0].done.split("/", 1)[0]
    marker = f"{results_root}/_archive/{tag}/REDO.json"
    if store.exists(marker):
        print(f"[redo] '{tag}' was already applied (found {marker}); running normally. "
              f"Clear REDO/REDO_TAG, or use a new tag to redo again.", flush=True)
        return []
    print(f"[redo] will re-run: {', '.join(j.name for j in order)} (old outputs -> _archive/{tag})", flush=True)
    for j in order:
        out = os.path.dirname(j.done)
        if not store.exists(j.done):
            continue
        root, rest = out.split("/", 1)
        dst = f"{root}/_archive/{tag}/{rest}"
        store.pull(out)
        shutil.copytree(ROOT / out, ROOT / dst, dirs_exist_ok=True)
        store.push(dst, message=f"archive {out} before redo")
        store.delete(out)
        print(f"[redo] archived {out} -> {dst}", flush=True)
    ensure_dir(os.path.dirname(marker))
    (ROOT / marker).write_text(json.dumps({"tag": tag, "requested": names, "redone": [j.name for j in order],
                                           "time": time.strftime("%Y-%m-%d %H:%M:%S")}, indent=1))
    store.push(marker, message=f"redo {tag}")
    return [j.name for j in order]


def run_jobs(jobs: list[Job], gpus: list[str], hours: float, margin: float = 0.4,
             only: list[str] | None = None, store: Store | None = None,
             redo: list[str] | None = None, redo_tag: str = "") -> dict:
    store = store or Store()
    if redo:
        redone = redo_jobs(jobs, redo, store, redo_tag)
        if only:  # keep an ONLY filter from hiding the dependents that must be rebuilt
            only = list(only) + [n for n in redone if n not in only]
    t_end = time.time() + hours * 3600
    logdir = ensure_dir("logs")
    status = {j.name: ("done" if store.exists(j.done) else "todo") for j in jobs}
    if only:
        for j in jobs:
            if j.name not in only and status[j.name] == "todo":
                status[j.name] = "skipped"
    by_name = {j.name: j for j in jobs}
    running: dict[str, tuple[subprocess.Popen, str | None, object]] = {}
    free = list(gpus)
    print("[runner] status:", {k: v for k, v in status.items()}, flush=True)

    def remaining():
        return (t_end - time.time()) / 3600

    while True:
        # reap finished jobs
        for name, (proc, gpu, fh) in list(running.items()):
            if proc.poll() is None:
                continue
            fh.close()
            ok = proc.returncode == 0 and store.exists(by_name[name].done)
            status[name] = "done" if ok else f"failed({proc.returncode})"
            print(f"[runner] {name} -> {status[name]} ({remaining():.2f} h left)", flush=True)
            if not ok:  # surface the error in the notebook log itself
                lines = _current_run(logdir / f"{name}.log")
                tail = [l for l in lines if l.strip() and "it/s]" not in l and "s/it]" not in l][-40:]
                print(f"[runner] ---- last lines of logs/{name}.log ----", flush=True)
                for l in tail:
                    print(f"[runner] | {l[-300:]}", flush=True)
            if gpu is not None:
                free.append(gpu)
            del running[name]
        # launch ready jobs
        launched = False
        for j in jobs:
            if status[j.name] != "todo":
                continue
            if any(status.get(d) != "done" for d in j.deps):
                if any(str(status.get(d, "")).startswith("failed") for d in j.deps):
                    status[j.name] = "blocked"
                continue
            # exclusive jobs (latency benchmarks) start only on an idle machine and block others
            if any(by_name[r].exclusive for r in running):
                break
            if j.exclusive and running:
                break  # drain: let running jobs finish, then start the exclusive job alone
            if j.gpu and not free:
                continue
            budget = remaining() - margin
            if j.budget_flag is None and j.hours > budget:
                continue
            if budget < 0.25:
                continue
            gpu = free.pop(0) if j.gpu else None
            env = dict(os.environ, PYTHONUNBUFFERED="1",
                       PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
                       USE_TF="0", USE_FLAX="0", TF_CPP_MIN_LOG_LEVEL="3")  # PyTorch only; quiet Colab's TF
            if gpu is not None:
                env["CUDA_VISIBLE_DEVICES"] = gpu
            cmd = [sys.executable, *j.cmd]
            if j.budget_flag:
                cmd += [j.budget_flag, f"{budget:.2f}"]
            fh = open(logdir / f"{j.name}.log", "a", encoding="utf-8")
            fh.write(f"{RUN_MARK} {time.strftime('%Y-%m-%d %H:%M:%S')} {' '.join(cmd[1:])}\n")
            fh.flush()   # logs are appended across runs: later readers only look below the last marker
            print(f"[runner] start {j.name} on gpu={gpu}: {' '.join(cmd[1:])}", flush=True)
            proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=fh, stderr=subprocess.STDOUT)
            running[j.name] = (proc, gpu, fh)
            status[j.name] = "running"
            launched = True
            if j.exclusive:
                break
        if not running and not launched:
            break
        time.sleep(int(os.environ.get("PA4_POLL", 30)))
        _tail(running, logdir)
    print("[runner] final status:", status, flush=True)
    return status


_last_print = {}
RUN_MARK = "===== [runner] start"


def _current_run(path) -> list[str]:
    """Lines written by the latest launch of a job (the log file also holds earlier runs, e.g. smoke)."""
    lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
    starts = [i for i, l in enumerate(lines) if l.startswith(RUN_MARK)]
    return lines[starts[-1] + 1:] if starts else lines


def _tail(running, logdir, every=600):
    """Print the last log line of each running job every ~10 minutes."""
    now = time.time()
    for name in running:
        if now - _last_print.get(name, 0) < every:
            continue
        _last_print[name] = now
        try:
            lines = _current_run(logdir / f"{name}.log")
            last = next((l for l in reversed(lines) if l.strip()), "(no output yet)")
            print(f"[runner] {name}: {last[-200:]}", flush=True)
        except FileNotFoundError:
            pass
