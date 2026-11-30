"""Measured resources for Task 1: prefill latency (512 / 2,048 tokens), 64-token decode latency and
peak allocated GPU memory. All compressed variants execute as dense FP16 (no sparse/low-bit kernel on
the T4); these measurements document that execution, not a hypothetical accelerated model."""
from __future__ import annotations

import torch

from common.timing import peak_mb, reset_peak, time_fn


@torch.no_grad()
def measure(model, token_pool: torch.Tensor, prefill_lens=(512, 2048), decode_tokens: int = 64,
            decode_prompt: int = 512, warmup: int = 2, reps: int = 5) -> dict:
    dev = next(model.parameters()).device
    out = {"batch_size": 1, "dtype": str(next(model.parameters()).dtype), "kernel": "dense FP16 (torch SDPA)"}
    flat = token_pool.reshape(-1)
    for L in prefill_lens:
        ids = flat[:L].unsqueeze(0).to(dev)
        reset_peak()
        t = time_fn(lambda: model(input_ids=ids, use_cache=False, logits_to_keep=1), warmup, reps)
        out[f"prefill_{L}"] = {**t, **peak_mb()}
    ids = flat[:decode_prompt].unsqueeze(0).to(dev)

    def decode():
        o = model(input_ids=ids, use_cache=True, logits_to_keep=1)
        pkv = o.past_key_values
        nxt = o.logits[:, -1].argmax(-1, keepdim=True)
        torch.cuda.synchronize() if torch.cuda.is_available() else None
        import time
        t0 = time.perf_counter()
        for _ in range(decode_tokens):
            o = model(input_ids=nxt, past_key_values=pkv, use_cache=True)
            pkv = o.past_key_values
            nxt = o.logits[:, -1].argmax(-1, keepdim=True)
        torch.cuda.synchronize() if torch.cuda.is_available() else None
        return (time.perf_counter() - t0) * 1e3

    for _ in range(warmup):
        decode()
    reset_peak()
    ts = [decode() for _ in range(reps)]
    import numpy as np
    a = np.asarray(ts)
    out[f"decode_{decode_tokens}"] = {"unit": "ms (decode only, prefill excluded)", "reps": reps,
                                      "warmup": warmup, "prompt_tokens": decode_prompt, "mean": float(a.mean()),
                                      "std": float(a.std(ddof=1)), "ms_per_token": float(a.mean() / decode_tokens),
                                      "times": a.round(3).tolist(), **peak_mb()}
    return out
