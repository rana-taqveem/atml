"""Task 2C/C5: independent packed-cache encode/decode benchmark (INT4 channel-K / token-V).

For each context length class (one real prompt per class, ~2k and ~4k tokens) and batch size B in
{1, 8} (the prompt's cache replicated B times): packing time (quantize + bit-pack all layers), unpacking
time (unpack + dequantize to FP16), serialized bytes, and one decode step with (a) the FP16 cache and
(b) the packed cache unpacked to FP16 before ordinary SDPA, at matched shapes; >= 10 warmed,
CUDA-synchronized repetitions; peak allocated memory for each path.
"""
from __future__ import annotations

import argparse

import torch

from common.bitpack import unpack_last
from common.data import load
from common.jobs import Job
from common.models import load_model, load_tokenizer
from common.timing import peak_mb, reset_peak, time_fn
from common.utils import load_config, write_json

from . import kv_cache as KV
from .kv_eval import prepare

G = KV.G


def pack_full(K, V, b=4):
    """Pack complete groups (channel-wise K, token-wise V) + FP16 residual. K,V [B,H,L,D]."""
    L = K.shape[2]
    nq = (L // G) * G
    k = KV.quant_channelwise(K[:, :, :nq], b, pack=True)["packed"]
    v = KV.quant_tokenwise(V[:, :, :nq], b, pack=True)["packed"]
    return {"k": k, "v": v, "k_res": K[:, :, nq:].contiguous(), "v_res": V[:, :, nq:].contiguous(), "nq": nq, "b": b}


def unpack_full(p, D: int):
    b, nq = p["b"], p["nq"]
    kc = unpack_last(p["k"]["codes"], b, G).float()                  # [B,H,L/64,D,64]
    k = (p["k"]["offset"].float().transpose(3, 4) + p["k"]["scale"].float().transpose(3, 4) * kc)
    B, H = k.shape[:2]
    k = k.transpose(3, 4).reshape(B, H, nq, D).half()
    vc = unpack_last(p["v"]["codes"], b, G).float()                  # [B,H,L,D/64,64]
    v = (p["v"]["offset"].float() + p["v"]["scale"].float() * vc).reshape(B, H, nq, D).half()
    return torch.cat([k, p["k_res"]], 2), torch.cat([v, p["v_res"]], 2)


def nbytes(p) -> int:
    return (KV.packed_nbytes(p["k"]) + KV.packed_nbytes(p["v"]) + p["k_res"].numel() * 2 + p["v_res"].numel() * 2)


@torch.no_grad()
def bench(model, Ks, Vs, B: int, reps: int, warmup: int) -> dict:
    from transformers import DynamicCache

    dev = Ks[0].device
    Kb = [k.expand(B, -1, -1, -1).contiguous() for k in Ks]
    Vb = [v.expand(B, -1, -1, -1).contiguous() for v in Vs]
    L, D = Kb[0].shape[2], Kb[0].shape[3]
    g = KV.geo_of(model)
    out = {"B": B, "L": L}
    packed = [pack_full(k, v) for k, v in zip(Kb, Vb)]
    out["serialized_bytes"] = sum(nbytes(p) for p in packed)
    out["formula_bytes_M4"] = B * KV.M_b(L, 4, g)
    out["fp16_bytes"] = B * KV.M_16(L, g)
    # correctness of the packed round trip vs the fake-quant path used in kv_eval
    k0, v0 = unpack_full(packed[0], D)
    kd, vd, _ = KV.quantize_kv(Kb[0][:, :, : packed[0]["nq"]], Vb[0][:, :, : packed[0]["nq"]], 4, "channel_k")
    out["roundtrip_max_abs_vs_fakequant"] = max((k0[:, :, : packed[0]["nq"]] - kd).abs().max().item(),
                                                (v0[:, :, : packed[0]["nq"]] - vd).abs().max().item())
    reset_peak()
    out["pack_ms"] = time_fn(lambda: [pack_full(k, v) for k, v in zip(Kb, Vb)], warmup, reps)
    out["pack_peak"] = peak_mb()
    reset_peak()
    out["unpack_ms"] = time_fn(lambda: [unpack_full(p, D) for p in packed], warmup, reps)
    out["unpack_peak"] = peak_mb()
    tokn = torch.full((B, 1), 220, device=dev)

    def step_with(keys, vals):
        c = DynamicCache(config=model.config)
        for li, (k, v) in enumerate(zip(keys, vals)):
            c.update(k, v, li)
        return model(input_ids=tokn, past_key_values=c, use_cache=True,
                     position_ids=torch.full((B, 1), L, device=dev), cache_position=torch.tensor([L], device=dev))

    reset_peak()
    out["decode_step_fp16_ms"] = time_fn(lambda: step_with(Kb, Vb), warmup, reps)
    out["decode_fp16_peak"] = peak_mb()

    def packed_step():
        kv = [unpack_full(p, D) for p in packed]
        return step_with([a for a, _ in kv], [b for _, b in kv])

    del Kb, Vb
    torch.cuda.empty_cache() if torch.cuda.is_available() else None
    reset_peak()
    out["decode_step_packed_ms"] = time_fn(packed_step, warmup, reps)
    out["decode_packed_peak"] = peak_mb()
    return out


def job_bench(cfg):
    R = cfg["results_root"]
    c = cfg["kv"]
    with Job(f"{R}/kv_bench") as job:
        from transformers import DynamicCache

        model = load_model(c["model"])
        tok = load_tokenizer(c["model"])
        dev = next(model.parameters()).device
        cases = load("kv_cases")
        res = []
        for T in (2048, 4096):
            case = next(x for x in cases if x["target_tokens"] == T)
            prep = prepare(tok, case)
            cache = DynamicCache(config=model.config)
            with torch.no_grad():
                model(input_ids=torch.tensor(prep["ids"][: prep["Lc"]], device=dev).unsqueeze(0), past_key_values=cache,
                      use_cache=True)
            Ks = [lay.keys.clone() for lay in cache.layers]
            Vs = [lay.values.clone() for lay in cache.layers]
            del cache
            for B in c["bench_batches"]:
                try:
                    r = bench(model, Ks, Vs, B, c["bench_reps"], c["bench_warmup"])
                except torch.cuda.OutOfMemoryError as e:
                    r = {"B": B, "L": prep["Lc"], "oom": str(e)[:200]}
                    torch.cuda.empty_cache()
                r.update({"target_tokens": T, "case": case["id"]})
                res.append(r)
                print({k: (v["mean"] if isinstance(v, dict) and "mean" in v else v) for k, v in r.items()}, flush=True)
        write_json({"rows": res, "note": "Python/torch bit-packing (not a fused CUDA kernel); unpacked values feed "
                                         "ordinary SDPA, so allocated memory includes FP16 copies"},
                   job.dir / "bench.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    a = ap.parse_args()
    job_bench(load_config(a.config))


if __name__ == "__main__":
    main()
