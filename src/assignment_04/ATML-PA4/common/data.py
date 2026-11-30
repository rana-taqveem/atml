"""Access to the course data repository (github.com/AbDu11aHHH/atml-pa4-datasets).

The repository is cloned to `external/atml-pa4-datasets` (override with PA4_DATA_REPO).
`python scripts/setup_data.py --public` / `--prefix-banks` inside that clone materializes the
locked files read below; the generated `data/public_locked`, `data/prefix_banks` and
`data/local_source_revisions.json` are mirrored to the run store under `external/...`.
"""
from __future__ import annotations

import gzip
import json
import os
import sys
from pathlib import Path

from .utils import ROOT

DATA_REPO_URL = "https://github.com/AbDu11aHHH/atml-pa4-datasets.git"


def data_root() -> Path:
    return Path(os.environ.get("PA4_DATA_REPO", ROOT / "external" / "atml-pa4-datasets"))


def _records(path: Path) -> list[dict]:
    op = gzip.open if path.suffix == ".gz" else open
    with op(path, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load(name: str) -> list[dict]:
    """Load a dataset file by short name (see FILES)."""
    path = data_root() / FILES[name]
    if not path.exists() and "public_locked" in FILES[name]:
        _pull_generated()            # new session: generated files live in the run store
    if not path.exists():
        raise FileNotFoundError(f"{path} missing - run `python scripts/setup_data.py` in {data_root()}")
    return _records(path)


def _pull_generated():
    from .store import Store
    from .utils import ROOT

    try:
        rel_root = data_root().resolve().relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        return
    st = Store()
    st.pull(f"{rel_root}/data/public_locked")
    st.pull(f"{rel_root}/data/local_source_revisions.json")


FILES = {
    # Task 1
    "c4_calibration": "data/public_locked/c4_calibration_locked.jsonl.gz",
    "c4_development": "data/public_locked/c4_development_locked.jsonl.gz",
    "wikitext2_test": "data/public_locked/wikitext2_test_windows_locked.jsonl.gz",
    "c4_validation": "data/public_locked/c4_validation_windows_locked.jsonl.gz",
    "hellaswag": "data/public_locked/hellaswag_val_locked.jsonl.gz",
    # Task 2
    "mqar_test": "data/mqar/mqar_test.jsonl.gz",
    "mqar_dev": "data/mqar/mqar_development.jsonl.gz",
    "kv_cases": "data/kv_retrieval/kv_retrieval_cases.jsonl.gz",
    # Task 3
    "gsm8k_train": "data/public_locked/gsm8k_train_locked.jsonl.gz",
    "gsm8k_test": "data/public_locked/gsm8k_test_locked.jsonl.gz",
    "short_train": "data/short_form/short_train.jsonl",
    "short_test": "data/short_form/short_test.jsonl",
    "prefix_banks": "data/prefix_banks/prefix_banks_locked.jsonl.gz",
}

# generated files mirrored through the run store (paths relative to the project root)
GENERATED = ["external/atml-pa4-datasets/data/public_locked",
             "external/atml-pa4-datasets/data/prefix_banks",
             "external/atml-pa4-datasets/data/local_source_revisions.json"]


def revisions() -> dict:
    p = data_root() / "data" / "local_source_revisions.json"
    if not p.exists():
        try:
            _pull_generated()
        except Exception:
            pass
    return json.loads(p.read_text()) if p.exists() else {}


def mqar_generator():
    """Import the supplied deterministic MQAR generator module."""
    scripts = str(data_root() / "scripts")
    if scripts not in sys.path:
        sys.path.insert(0, scripts)
    import mqar_generator  # noqa: E402

    return mqar_generator
