"""Task 2A job: correctness, latency and memory of dense / tiled / SDPA causal attention.

Grid: B=2, H=4, d=64, L in {256, ..., 8192}, dtype in {fp32, fp16}; fixed-seed Q, K, V, dO.
Reference: FP32 dense where it fits in memory, else FP32 tiled-recompute (exact); recorded per row.
For every implementation: forward output error, backward gradient errors (dQ, dK, dV), forward-only
latency, forward+backward latency (10 warmed, synchronized repetitions), peak allocated/reserved
memory for each; OOM and unsupported backends are recorded, not skipped silently.
"""
from __future__ import annotations

import argparse

import torch

from common.jobs import Job
from common.timing import peak_mb, reset_peak, time_fn
from common.utils import env_info, load_config, write_json, write_jsonl

from . import attn_ops as A

IMPLS = ["dense", "tiled_recompute", "tiled_autograd", "sdpa_default"] + [f"sdpa_{b}" for b in A.SDPA_BACKENDS]


def fn_of(name, bq, bk):
    if name == "dense":
        return lambda q, k, v: A.dense_attention(q, k, v)
    if name == "tiled_recompute":
        return lambda q, k, v: A.tiled_attention(q, k, v, bq, bk)
    if name == "tiled_autograd":
        return lambda q, k, v: A.tiled_attention_autograd(q, k, v, bq, bk)
    if name == "sdpa_default":
        return lambda q, k, v: A.sdpa(q, k, v)
    return lambda q, k, v, b=name.split("_", 1)[1]: A.sdpa(q, k, v, b)


def make_inputs(L, dtype, dev, cfg, seed=6304):
    g = torch.Generator(device="cpu").manual_seed(seed + L)
    shp = (cfg["B"], cfg["H"], L, cfg["d"])
    q, k, v, do = (torch.randn(shp, generator=g) for _ in range(4))
    return [t.to(dev, dtype) for t in (q, k, v, do)]


def fwd_bwd(fn, q, k, v, do):
    q, k, v = (t.detach().requires_grad_(True) for t in (q, k, v))
    o = fn(q, k, v)
    o.backward(do)
    return o.detach(), q.grad, k.grad, v.grad


def err(a, b):
    a, b = a.float(), b.float()
    return {"max_abs": (a - b).abs().max().item(), "mean_abs": (a - b).abs().mean().item(),
            "rel_fro": ((a - b).norm() / b.norm().clamp(min=1e-30)).item()}


def reference(L, cfg, dev):
    q, k, v, do = make_inputs(L, torch.float32, dev, cfg)
    try:
        if L > cfg["dense_ref_max_L"]:
            raise torch.cuda.OutOfMemoryError("dense reference skipped (L above dense_ref_max_L)")
        return fwd_bwd(lambda a, b, c: A.dense_attention(a, b, c), q, k, v, do), "dense_fp32"
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        return fwd_bwd(lambda a, b, c: A.tiled_attention(a, b, c, cfg["bq"], cfg["bk"]), q, k, v, do), "tiled_fp32"


def edge_cases(dev) -> dict:
    """Causality, all-masked rows and extreme scores (small shapes, all implementations that apply)."""
    out = {}
    g = torch.Generator(device="cpu").manual_seed(1)
    q, k, v = (torch.randn(1, 2, 64, 16, generator=g).to(dev) for _ in range(3))
    impls = {"dense": lambda a, b, c: A.dense_attention(a, b, c),
             "tiled_recompute": lambda a, b, c: A.tiled_attention(a, b, c, 16, 16),
             "sdpa_default": lambda a, b, c: A.sdpa(a, b, c)}
    for name, f in impls.items():
        base = f(q, k, v)
        k2, v2 = k.clone(), v.clone()
        k2[:, :, 40:] += 5 * torch.randn_like(k2[:, :, 40:])
        v2[:, :, 40:] += 5 * torch.randn_like(v2[:, :, 40:])
        pert = f(q, k2, v2)
        out[f"causality_{name}_max_abs_change_before_40"] = (pert[:, :, :40] - base[:, :, :40]).abs().max().item()
        qx = q * 1e3                                  # extreme logits (|s| ~ 1e4)
        ref = A.dense_attention(qx.double(), k.double(), v.double())
        y = f(qx, k, v)
        out[f"extreme_{name}_finite"] = bool(torch.isfinite(y).all())
        out[f"extreme_{name}_max_abs_vs_fp64"] = (y.double() - ref).abs().max().item()
    m = torch.ones(64, 64, dtype=torch.bool, device=dev)
    m[5] = False                                      # query row 5 sees nothing
    yd = A.dense_attention(q, k, v, causal=False, mask=m)
    out["all_masked_row_dense_output"] = "zeros" if yd[:, :, 5].abs().max().item() == 0 else "nonzero"
    ys = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=m)
    out["all_masked_row_sdpa_output"] = "nan" if torch.isnan(ys[:, :, 5]).any() else \
        ("zeros" if ys[:, :, 5].abs().max().item() == 0 else "finite_nonzero")
    for bq, bk in ((8, 8), (16, 32), (64, 16), (13, 7)):
        y = A.tiled_attention(q, k, v, bq, bk)
        out[f"tile_{bq}x{bk}_max_abs_vs_dense"] = (y - A.dense_attention(q, k, v)).abs().max().item()
    return out


def job(cfg):
    c = cfg["ops"]
    R = cfg["results_root"]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    with Job(f"{R}/ops") as jb:
        rows = []
        backends = {}
        for L in c["lengths"]:
            (o_ref, dq_ref, dk_ref, dv_ref), ref_name = reference(L, c, dev)
            for dt in c["dtypes"]:
                dtype = {"fp32": torch.float32, "fp16": torch.float16}[dt]
                q, k, v, do = make_inputs(L, dtype, dev, c)
                if dev == "cuda" and dt not in backends:
                    backends[dt] = {"default_kernels": A.default_backend_kernels(q[:, :, :256], k[:, :, :256],
                                                                               v[:, :, :256])}
                for impl in IMPLS:
                    if impl.startswith("tiled") and L > c["tiled_max_L"]:
                        continue
                    row = {"L": L, "dtype": dt, "impl": impl, "reference": ref_name}
                    f = fn_of(impl, c["bq"], c["bk"])
                    try:
                        torch.cuda.empty_cache() if dev == "cuda" else None
                        reset_peak()
                        with torch.no_grad():
                            o = f(q, k, v)
                        row["fwd_peak"] = peak_mb()
                        row["out_err"] = err(o, o_ref)
                        del o
                        reset_peak()
                        _, dq, dk, dv = fwd_bwd(f, q, k, v, do)
                        row["fwdbwd_peak"] = peak_mb()
                        row["dq_err"], row["dk_err"], row["dv_err"] = err(dq, dq_ref), err(dk, dk_ref), err(dv, dv_ref)
                        del dq, dk, dv

                        def fwd():
                            with torch.no_grad():
                                f(q, k, v)
                        row["fwd_ms"] = time_fn(fwd, c["warmup"], c["reps"])
                        row["fwdbwd_ms"] = time_fn(lambda: fwd_bwd(f, q, k, v, do), c["warmup"], c["reps"])
                        row["status"] = "ok"
                    except torch.cuda.OutOfMemoryError as e:
                        row["status"] = "oom"
                        row["error"] = str(e)[:200]
                    except RuntimeError as e:
                        row["status"] = "unsupported" if "kernel" in str(e).lower() or "no available" in str(e).lower() \
                            else "error"
                        row["error"] = str(e)[:300]
                    torch.cuda.empty_cache() if dev == "cuda" else None
                    rows.append(row)
                    print(L, dt, impl, row["status"], row.get("fwd_ms", {}).get("mean"), flush=True)
            del o_ref, dq_ref, dk_ref, dv_ref
        write_jsonl(rows, jb.dir / "ops.jsonl")
        write_json({"backends": backends, "edge_cases": edge_cases(dev), "env": env_info(),
                    "config": c}, jb.dir / "summary.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    a = ap.parse_args()
    job(load_config(a.config))


if __name__ == "__main__":
    main()
