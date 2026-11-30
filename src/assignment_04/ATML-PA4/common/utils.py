"""Shared helpers: config loading, seeding, JSON I/O, environment capture."""
from __future__ import annotations

import gzip
import json
import os
import platform
import random
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
SEED = 6304


def load_config(path: str | Path) -> dict:
    """Load a YAML config. `inherit: other.yaml` deep-merges this file over its parent."""
    path = Path(path)
    if not path.is_absolute():
        path = ROOT / path
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    if "inherit" in cfg:
        parent = load_config(path.parent / cfg.pop("inherit"))
        cfg = deep_merge(parent, cfg)
    return cfg


def deep_merge(a: dict, b: dict) -> dict:
    out = dict(a)
    for k, v in b.items():
        out[k] = deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def seed_everything(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def rel(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else ROOT / p


def ensure_dir(path: str | Path) -> Path:
    p = rel(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def write_json(obj, path: str | Path, indent: int = 2) -> None:
    p = rel(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=indent, ensure_ascii=False, default=_json_default)
    os.replace(tmp, p)


def read_json(path: str | Path):
    with open(rel(path), encoding="utf-8") as f:
        return json.load(f)


def append_jsonl(obj, path: str | Path) -> None:
    p = rel(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False, default=_json_default) + "\n")


def write_jsonl(rows, path: str | Path) -> None:
    p = rel(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    op = gzip.open if p.suffix == ".gz" else open
    tmp = p.with_name(p.name + ".tmp")
    with op(tmp, "wt", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, default=_json_default) + "\n")
    os.replace(tmp, p)


def read_jsonl(path: str | Path) -> list[dict]:
    p = rel(path)
    if not p.exists():
        return []
    op = gzip.open if p.suffix == ".gz" else open
    with op(p, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _json_default(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    try:
        import torch

        if isinstance(o, torch.Tensor):
            return o.detach().cpu().tolist()
    except ImportError:
        pass
    raise TypeError(f"not JSON serialisable: {type(o)}")


@contextmanager
def wall_timer(store: dict, key: str):
    t0 = time.perf_counter()
    yield
    store[key] = store.get(key, 0.0) + time.perf_counter() - t0


def gpu_memory() -> dict:
    try:
        import torch

        if not torch.cuda.is_available():
            return {}
        return {
            "peak_allocated_gb": torch.cuda.max_memory_allocated() / 1024**3,
            "peak_reserved_gb": torch.cuda.max_memory_reserved() / 1024**3,
        }
    except ImportError:
        return {}


def env_info() -> dict:
    """Versions, device and backend facts recorded next to every result."""
    info = {"python": platform.python_version(), "platform": platform.platform()}
    for mod in ["torch", "transformers", "huggingface_hub", "peft", "datasets", "numpy", "scipy"]:
        try:
            info[mod] = __import__(mod).__version__
        except Exception:
            pass
    try:
        import torch

        info["cuda_available"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            info["cuda"] = torch.version.cuda
            info["device"] = torch.cuda.get_device_name()
            info["capability"] = ".".join(map(str, torch.cuda.get_device_capability()))
            info["cudnn"] = torch.backends.cudnn.version()
            info["sdpa_flags"] = {
                "flash": torch.backends.cuda.flash_sdp_enabled(),
                "mem_efficient": torch.backends.cuda.mem_efficient_sdp_enabled(),
                "math": torch.backends.cuda.math_sdp_enabled(),
                "cudnn": getattr(torch.backends.cuda, "cudnn_sdp_enabled", lambda: None)(),
            }
    except ImportError:
        pass
    return info


def done_marker(path: str | Path, **extra) -> None:
    """Write DONE.json (pushed last by jobs so half-finished outputs are never trusted)."""
    write_json({"finished": time.strftime("%Y-%m-%d %H:%M:%S"), **extra, "env": env_info()}, path)


def model_revision(repo_id: str) -> str | None:
    """Commit hash of a HF model from the dataset lock file if present, else resolved online."""
    from .data import revisions

    rev = revisions()
    for k, v in rev.get("repos", {}).items():
        if v == repo_id:
            return rev["revisions"][k]
    try:
        from huggingface_hub import HfApi

        return HfApi().model_info(repo_id).sha
    except Exception:
        return None
