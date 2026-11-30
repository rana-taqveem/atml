"""Job lifecycle helpers: pull inputs from the run store, push outputs, then the DONE marker."""
from __future__ import annotations

import argparse
from pathlib import Path

from .store import Store
from .utils import done_marker, ensure_dir, rel


class Job:
    """`with Job("results/task1/conditions/p1_s50") as job:` ... outputs go to job.dir.

    On clean exit the directory is pushed to the store and DONE.json is pushed last, so an
    interrupted job is never mistaken for a finished one.
    """

    def __init__(self, outdir: str | Path, store: Store | None = None, pull: list[str] | None = None):
        self.store = store or Store()
        self.dir = ensure_dir(outdir)
        self.rel = Path(outdir).as_posix()
        for p in pull or []:
            self.pull(p)

    def pull(self, path: str) -> bool:
        # Always sync from the store when it is enabled: a local copy can be incomplete. The git clone
        # carries small result files (json/csv) of finished jobs but not git-ignored binaries such as
        # *.pt, so "the directory exists" does not mean "the inputs are here".
        if not self.store.enabled:
            return rel(path).exists()
        return self.store.pull(path) or rel(path).exists()

    def push(self, path: str | Path | None = None):
        self.store.push(path or self.rel)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        if exc_type is None:
            done_marker(self.dir / "DONE.json")
            self.store.push(self.rel)  # includes DONE.json; upload_folder is a single commit
        return False


def is_done(outdir: str | Path, store: Store | None = None) -> bool:
    store = store or Store()
    return store.exists(f"{Path(outdir).as_posix()}/DONE.json")


def base_parser(desc: str) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=desc)
    p.add_argument("--config", required=True)
    p.add_argument("--smoke", action="store_true")
    return p
