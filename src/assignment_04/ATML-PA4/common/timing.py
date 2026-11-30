"""CUDA-synchronized timing helpers (warm-up, fixed shapes, repetitions, explicit units)."""
from __future__ import annotations

import time
from contextlib import contextmanager

import numpy as np
import torch


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def time_fn(fn, warmup: int = 3, reps: int = 10) -> dict:
    """Run `fn()` warmup+reps times; return per-repetition wall times in milliseconds.

    Each repetition is bracketed by torch.cuda.synchronize() so asynchronous kernels are counted.
    """
    for _ in range(warmup):
        fn()
    sync()
    times = []
    for _ in range(reps):
        sync()
        t0 = time.perf_counter()
        fn()
        sync()
        times.append((time.perf_counter() - t0) * 1e3)
    a = np.asarray(times)
    return {"unit": "ms", "reps": reps, "warmup": warmup, "mean": float(a.mean()),
            "median": float(np.median(a)), "std": float(a.std(ddof=1)) if reps > 1 else 0.0,
            "min": float(a.min()), "times": a.round(4).tolist()}


class Stopwatch:
    """Accumulates synchronized wall time per named phase (used inside decoding loops)."""

    def __init__(self, enabled: bool = True):
        self.enabled = enabled
        self.totals: dict[str, float] = {}
        self.counts: dict[str, int] = {}

    @contextmanager
    def phase(self, name: str):
        if not self.enabled:
            yield
            return
        sync()
        t0 = time.perf_counter()
        yield
        sync()
        self.totals[name] = self.totals.get(name, 0.0) + (time.perf_counter() - t0)
        self.counts[name] = self.counts.get(name, 0) + 1

    def ms(self) -> dict:
        return {k: v * 1e3 for k, v in self.totals.items()}


def reset_peak():
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def peak_mb() -> dict:
    if not torch.cuda.is_available():
        return {"peak_allocated_mb": None, "peak_reserved_mb": None}
    return {"peak_allocated_mb": torch.cuda.max_memory_allocated() / 2**20,
            "peak_reserved_mb": torch.cuda.max_memory_reserved() / 2**20}
