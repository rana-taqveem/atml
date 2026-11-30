"""Task 1 jobs (one process each):

    python -m task1_compress.jobs --config configs/task1.yaml calib_dense
    python -m task1_compress.jobs --config configs/task1.yaml condition fp16 | p1_s50 | p2_24_s50 | q2_b4 | q3_int4 ...
    python -m task1_compress.jobs --config configs/task1.yaml probe_prune | probe_quant | select_p3 | select_q3

Every job starts from a fresh copy of the unchanged FP16 checkpoint.
"""
from __future__ import annotations

import argparse
import copy
import math
import re
import time

import numpy as np
import torch

from common.data import load
from common.jobs import Job
from common.models import load_model, load_tokenizer, model_record
from common.timing import peak_mb, reset_peak, sync
from common.utils import load_config, read_json, seed_everything, write_json, write_jsonl

from . import allocate as A
from .calib import StoredStats, calib_nll, dense_stats, load_token_seqs, sequential
from .evaluate import HELLASWAG_FORMAT, hellaswag_eval, ppl_summary, window_nll
from .model_utils import (PROJ, block_linears, blocks, eligible, n_eligible, non_eligible_bytes, nonzeros,
                          storage_dense, storage_sparse, ties)
from .prune import check_exact, outlier_ratio, prune_block, uniform_zero_counts
from .quant import (ALPHAS, AWQ_GROUPS, GROUP, apply_awq_scales_, awq_search_group, o_foldable,
                    packed_bytes_formula, quantize_block_)
from .resources import measure

R = "results/task1"
CAL = f"{R}/calib_dense"


def set_root(cfg):
    global R, CAL
    R = cfg.get("results_root", "results/task1")
    CAL = f"{R}/calib_dense"


# ----------------------------------------------------------------------------- data
class Data:
    def __init__(self, cfg):
        lim = cfg.get("limits", {})
        self.calib = load_token_seqs(load("c4_calibration")[: lim.get("n_calib", 128)])
        self.dev = load_token_seqs(load("c4_development")[: lim.get("n_dev", 32)])
        self.cfg = cfg

    def windows(self, suite):
        w = load(suite)
        n = self.cfg.get("limits", {}).get("n_windows")
        return w[:n] if n else w

    def hellaswag(self, full: bool):
        ex = sorted(load("hellaswag"), key=lambda r: r["order"])
        n = self.cfg.get("limits", {}).get("n_hellaswag_full" if full else "n_hellaswag_subset")
        n = n or (len(ex) if full else self.cfg["hellaswag_subset"])
        return ex[:n]


def parse_condition(name: str) -> dict:
    if name == "fp16":
        return {"kind": "fp16"}
    m = re.fullmatch(r"(p1|p2|p3)(_24)?_s(\d+)", name)
    if m:
        return {"kind": m.group(1), "structure": "2:4" if m.group(2) else "unstructured",
                "sparsity": int(m.group(3)) / 100}
    m = re.fullmatch(r"(q1|q2)_b(\d)", name)
    if m:
        return {"kind": m.group(1), "bits": int(m.group(2))}
    m = re.fullmatch(r"q3_int(\d)", name)
    if m:
        return {"kind": "q3", "budget_bits": int(m.group(1))}
    raise ValueError(name)


# ----------------------------------------------------------------------------- helpers
def evaluate_all(model, tok, data: Data, full_hs: bool, cfg) -> dict:
    out = {}
    for suite in ("wikitext2_test", "c4_validation"):
        r = window_nll(model, data.windows(suite), cfg["eval_batch"])
        out[suite] = {**ppl_summary(r), "nll_sum": r["nll_sum"].tolist(), "n_tokens": r["n_tokens"].tolist()}
    hs = hellaswag_eval(model, tok, data.hellaswag(full_hs), cfg["hs_batch"])
    out["hellaswag"] = hs
    return out


def quant_storage(model, block_bits: list[int], explicit_scale_bytes: int, measured: list[dict] | None) -> dict:
    if measured is not None:
        elig = sum(v["total"] for rec in measured for v in rec["quant"].values())
        parts = {k: sum(v[k] for rec in measured for v in rec["quant"].values()) for k in ("codes", "zeros", "scales")}
    else:
        elig, parts = 0, {"codes": 0, "zeros": 0, "scales": 0}
        for layer, b in zip(blocks(model), block_bits):
            for m in block_linears(layer).values():
                f = packed_bytes_formula(*m.weight.shape, b)
                elig += sum(f.values())
                for k in parts:
                    parts[k] += f[k]
    ne = non_eligible_bytes(model)
    n = n_eligible(model)
    nominal = sum(sum(m.weight.numel() for m in block_linears(l).values()) * b
                  for l, b in zip(blocks(model), block_bits)) / n
    return {"format": f"packed b-bit codes + b-bit zero-points + FP16 scales per {GROUP}-group",
            "eligible_bytes": elig, "parts": parts, "awq_explicit_scale_bytes": explicit_scale_bytes,
            "non_eligible_bytes": ne, "total_bytes": elig + explicit_scale_bytes + ne,
            "nominal_bits_per_eligible_weight": nominal,
            "bits_per_eligible_weight_incl_metadata": 8 * (elig + explicit_scale_bytes) / n}


def block_bytes_table(model, bits=(2, 3, 4, 8)) -> np.ndarray:
    return np.array([[sum(sum(packed_bytes_formula(*m.weight.shape, b).values())
                          for m in block_linears(layer).values()) for b in bits] for layer in blocks(model)])


def load_awq(device="cpu"):
    return torch.load(f"{CAL}/awq_scales.pt", map_location=device)


def apply_awq_model(model, awq, block_bits: list[int]) -> int:
    explicit = 0
    for i, (layer, b) in enumerate(zip(blocks(model), block_bits)):
        explicit += apply_awq_scales_(layer, awq[b][i])["explicit_scale_bytes"]
    return explicit


@torch.no_grad()
def fp_equivalence(model, seqs, fn) -> dict:
    """Last hidden state before/after a function-preserving transform `fn` (AWQ rescaling)."""
    dev = next(model.parameters()).device
    ids = seqs.to(dev)
    h0 = model.model(input_ids=ids).last_hidden_state.float()
    nll0 = calib_nll(model, seqs, batch_size=ids.shape[0])
    ret = fn()
    h1 = model.model(input_ids=ids).last_hidden_state.float()
    nll1 = calib_nll(model, seqs, batch_size=ids.shape[0])
    rel = ((h1 - h0).norm() / h0.norm()).item()
    return {"rel_hidden_err": rel, "max_abs_hidden_err": (h1 - h0).abs().max().item(),
            "nll_before": nll0, "nll_after": nll1, "n_seqs": ids.shape[0], "return": ret}


# ----------------------------------------------------------------------------- jobs
def job_calib_dense(cfg):
    """Dense sequential pass: Wanda norms (for isolated probes), OWL outlier ratios, AWQ scales for 2/3/4/8 bits."""
    data = Data(cfg)
    with Job(CAL) as job:
        model = load_model(cfg["model"])
        bits = cfg["q3"]["bits"]
        xnorm, owl, awq, awq_log = [], [], {b: [] for b in bits}, []
        reset_peak()
        sync(); t0 = time.perf_counter()

        def per_block(i, layer, st):
            lin = block_linears(layer)
            xnorm.append({p: st.norms(p).cpu() for p in lin})
            owl.append(outlier_ratio(layer, st, cfg["p3"]["owl_M"]))
            per_b = {b: {} for b in bits}
            for g, projs in AWQ_GROUPS.items():
                res = awq_search_group(st.inputs(projs[0]), [lin[p].weight for p in projs], st.mean_abs(projs[0]),
                                       bits, ALPHAS)
                for b in bits:
                    per_b[b][g] = res[b]["scale"]
                    awq_log.append({"block": i, "group": g, "bits": b, "alpha": res[b]["alpha"],
                                    "rel_err_best": res[b]["rel_err_best"], "rel_err_alpha0": res[b]["rel_err_alpha0"],
                                    "loss_curve": res[b]["loss"], "search_s": res[b]["search_s"]})
            for b in bits:
                awq[b].append(per_b[b])
            if i % 7 == 0:
                print(f"[calib_dense] block {i}", flush=True)

        keep = [AWQ_GROUPS[g][0] for g in AWQ_GROUPS]
        dense_stats(model, data.calib, per_block, cfg["calib_chunk"], keep_inputs=keep)
        sync()
        total = time.perf_counter() - t0
        torch.save({"xnorm": xnorm}, job.dir / "wanda_dense_norms.pt")
        torch.save(awq, job.dir / "awq_scales.pt")
        write_jsonl(awq_log, job.dir / "awq_search.jsonl")
        search_s = {b: sum(r["search_s"] for r in awq_log if r["bits"] == b) for b in bits}
        write_json({"owl_outlier_ratio": owl, "owl_M": cfg["p3"]["owl_M"], "alphas": ALPHAS,
                    "o_proj_foldable": o_foldable(blocks(model)[0]), "pass_seconds": total,
                    "awq_search_seconds_by_bits": search_s, **peak_mb(), "n_calib": int(data.calib.shape[0]),
                    "model": model_record(cfg["model"], model)}, job.dir / "summary.json")


def job_condition(cfg, name: str):
    spec = parse_condition(name)
    data = Data(cfg)
    out = f"{R}/conditions/{name}"
    pulls = []
    if spec["kind"] in ("q2", "q3"):
        pulls.append(CAL)
    if spec["kind"] == "p3":
        pulls.append(f"{R}/selection/p3")
    if spec["kind"] == "q3":
        pulls.append(f"{R}/selection/q3")
    with Job(out, pull=pulls) as job:
        seed_everything(cfg["seed"])
        model = load_model(cfg["model"])
        tok = load_tokenizer(cfg["model"])
        N = n_eligible(model)
        info = {"condition": name, "spec": spec, "model": model_record(cfg["model"], model), "ties": ties(model),
                "n_eligible_matrices": len(eligible(model)), "n_eligible_weights": N}
        reset_peak()
        sync(); t0 = time.perf_counter()
        records, extra = None, {}
        k = spec["kind"]
        if k in ("p1", "p2", "p3"):
            method = "magnitude" if k == "p1" else "wanda"
            if k == "p3":
                choice = read_json(f"{R}/selection/p3/choice.json")[str(spec["sparsity"])]
                counts = choice["zero_counts"]
                extra["p3_choice"] = {kk: v for kk, v in choice.items() if kk != "zero_counts"}
            else:
                counts = [uniform_zero_counts(l, spec["sparsity"]) for l in blocks(model)]
            if spec["structure"] == "2:4":
                fn = lambda i, layer, st: {"prune": prune_block(layer, st, method, None, structure="2:4")}
            else:
                fn = lambda i, layer, st: {"prune": prune_block(layer, st, method, None, zero_counts=counts[i],
                                                                 keep_scores=(k == "p2"))}
            records = sequential(model, data.calib, fn, cfg["calib_chunk"])
            nz = nonzeros(model)
            extra["sparsity_check"] = check_exact(nz["eligible"] - nz["nonzero"], N, spec["sparsity"])
            extra["storage"] = storage_sparse(model)
        elif k == "q1":
            b = spec["bits"]
            records = sequential(model, data.calib, lambda i, layer, st: {"quant": quantize_block_(layer, b)},
                                 cfg["calib_chunk"])
            extra["storage"] = quant_storage(model, [b] * len(blocks(model)), 0, records)
        elif k in ("q2", "q3"):
            awq = load_awq(next(model.parameters()).device)
            if k == "q2":
                bb = [spec["bits"]] * len(blocks(model))
            else:
                ch = read_json(f"{R}/selection/q3/choice.json")[str(spec["budget_bits"])]
                bb = ch["block_bits"]
                extra["q3_choice"] = ch
            fold = fp_equivalence(model, data.calib[: cfg["calib_chunk"]], lambda: apply_awq_model(model, awq, bb))
            explicit = fold.pop("return")
            extra["awq_fp_rescaling_check"] = fold
            records = sequential(model, data.calib, lambda i, layer, st: {"quant": quantize_block_(layer, bb[i])},
                                 cfg["calib_chunk"])
            extra["storage"] = quant_storage(model, bb, explicit, records)
            extra["block_bits"] = bb
        else:
            extra["storage"] = storage_dense(model)
        sync()
        info["compress_wall_s"] = time.perf_counter() - t0
        info["compress_peak"] = peak_mb()
        if records is not None:
            info["phase_seconds"] = {kk: sum(r[kk] for r in records) for kk in ("t_stats_s", "t_compress_s", "t_output_s")}
            write_jsonl([{"block": r["block"], "proj": p, "rel_err": e}
                         for r in records for p, e in r["output_rel_err"].items()], job.dir / "layer_errors.jsonl")
            detail = [{"block": r["block"], **{kk: v for kk, v in r.items() if kk in ("prune", "quant")}} for r in records]
            write_json(detail, job.dir / "block_detail.json")
        info.update(extra)
        full = name in cfg["hellaswag_full"]
        ev = evaluate_all(model, tok, data, full, cfg)
        info["quality"] = {s: {kk: v for kk, v in ev[s].items() if kk not in ("nll_sum", "n_tokens", "per_example")}
                           for s in ev}
        info["quality"]["hellaswag"]["subset"] = ("full_" if full else "first_") + str(len(ev["hellaswag"]["per_example"]))
        info["hellaswag_format"] = HELLASWAG_FORMAT
        write_json({s: {"nll_sum": ev[s]["nll_sum"], "n_tokens": ev[s]["n_tokens"]}
                    for s in ("wikitext2_test", "c4_validation")}, job.dir / "ppl_windows.json")
        write_jsonl(ev["hellaswag"]["per_example"], job.dir / "hellaswag_per_example.jsonl")
        pool = torch.tensor([t for w in data.windows("wikitext2_test")[:8] for t in w["token_ids"]])
        if pool.numel() < 2048:
            pool = pool.repeat(math.ceil(2048 / pool.numel()))
        rcfg = cfg["resources"]
        info["resources"] = measure(model, pool, tuple(rcfg["prefill_lens"]), rcfg["decode_tokens"],
                                    rcfg["decode_prompt"], rcfg["warmup"], rcfg["reps"])
        write_json(info, job.dir / "summary.json")
        print({s: info["quality"][s] for s in info["quality"]}, flush=True)


def job_resources(cfg):
    """Exclusive (machine otherwise idle) latency/memory for each execution path of the compressed models.

    Every condition runs as dense FP16 matmuls; the paths differ only in weight values (zeros,
    fake-quantized values) and, for AWQ, an FP16 input-scale multiply before o_proj. Calibration-free
    representatives: FP16, magnitude 50%, Q1-INT4, Q2-INT4 (scales from calib_dense).
    """
    data = Data(cfg)
    out = f"{R}/resources_exclusive"
    with Job(out, pull=[CAL]) as job:
        pool = torch.tensor([t for w in data.windows("wikitext2_test")[:8] for t in w["token_ids"]])
        if pool.numel() < 2048:
            pool = pool.repeat(math.ceil(2048 / pool.numel()))
        rc = cfg["resources"]
        res = {}
        for name in ("fp16", "p1_s50", "q1_b4", "q2_b4"):
            model = load_model(cfg["model"])
            if name == "p1_s50":
                for layer in blocks(model):
                    prune_block(layer, None, "magnitude", 0.5)
            elif name == "q1_b4":
                for layer in blocks(model):
                    quantize_block_(layer, 4, pack=False)
            elif name == "q2_b4":
                apply_awq_model(model, load_awq(next(model.parameters()).device), [4] * len(blocks(model)))
                for layer in blocks(model):
                    quantize_block_(layer, 4, pack=False)
            res[name] = measure(model, pool, tuple(rc["prefill_lens"]), rc["decode_tokens"], rc["decode_prompt"],
                                rc["warmup"], max(rc["reps"], 10))
            del model
            torch.cuda.empty_cache() if torch.cuda.is_available() else None
            print(name, {k: v.get("mean") for k, v in res[name].items() if isinstance(v, dict)}, flush=True)
        write_json(res, job.dir / "resources.json")


def _restore(model, cpu_weights):
    for (i, p, m), w in zip(eligible(model), cpu_weights):
        m.weight.data.copy_(w.to(m.weight.device))


def job_probe_prune(cfg):
    data = Data(cfg)
    out = f"{R}/sensitivity/prune_probe"
    with Job(out, pull=[CAL]) as job:
        model = load_model(cfg["model"])
        dev = next(model.parameters()).device
        norms = torch.load(f"{CAL}/wanda_dense_norms.pt")["xnorm"]
        base = calib_nll(model, data.calib, cfg["eval_batch"])
        rows = []
        t0 = time.perf_counter()
        for s in cfg["p3"]["targets"]:
            for i, layer in enumerate(blocks(model)):
                backup = {p: m.weight.detach().clone() for p, m in block_linears(layer).items()}
                prune_block(layer, StoredStats(norms[i], dev), "wanda", s)
                nll = calib_nll(model, data.calib, cfg["eval_batch"])
                for p, m in block_linears(layer).items():
                    m.weight.data.copy_(backup[p])
                rows.append({"sparsity": s, "block": i, "nll": nll, "delta_nll": nll - base})
                print(rows[-1], flush=True)
        write_json({"base_nll": base, "rows": rows, "seconds": time.perf_counter() - t0,
                    "probe": "Wanda-prune one block alone (dense-model calibration norms), mean NLL on the 128 "
                             "calibration sequences"}, job.dir / "probe.json")


def job_probe_quant(cfg):
    data = Data(cfg)
    out = f"{R}/sensitivity/quant_probe"
    with Job(out, pull=[CAL]) as job:
        model = load_model(cfg["model"])
        awq = load_awq(next(model.parameters()).device)
        base = calib_nll(model, data.calib, cfg["eval_batch"])
        rows = []
        t0 = time.perf_counter()
        for b in cfg["q3"]["bits"]:
            for i in range(len(blocks(model))):
                orig = blocks(model)[i]
                trial = copy.deepcopy(orig)
                apply_awq_scales_(trial, awq[b][i])
                quantize_block_(trial, b, pack=False)
                blocks(model)[i] = trial
                nll = calib_nll(model, data.calib, cfg["eval_batch"])
                blocks(model)[i] = orig
                del trial
                rows.append({"bits": b, "block": i, "nll": nll, "delta_nll": nll - base})
                print(rows[-1], flush=True)
        write_json({"base_nll": base, "rows": rows, "seconds": time.perf_counter() - t0,
                    "probe": "AWQ-scale + quantize one block alone at b bits, mean NLL on the 128 calibration "
                             "sequences"}, job.dir / "probe.json")


def p3_sensitivity(cfg, measure_name: str, target: float, n_blocks: int) -> np.ndarray:
    if measure_name == "probe":
        pr = read_json(f"{R}/sensitivity/prune_probe/probe.json")
        d = np.array([r["delta_nll"] for r in pr["rows"] if r["sparsity"] == target])
        return np.log(np.maximum(d, 1e-6))
    if measure_name == "owl":
        return np.array(read_json(f"{CAL}/summary.json")["owl_outlier_ratio"])
    raise ValueError(measure_name)


def job_select_p3(cfg):
    data = Data(cfg)
    out = f"{R}/selection/p3"
    with Job(out, pull=[CAL, f"{R}/sensitivity/prune_probe"]) as job:
        model = load_model(cfg["model"])
        cpu_w = [m.weight.detach().cpu().clone() for _, _, m in eligible(model)]
        shapes = [{p: tuple(m.weight.shape) for p, m in block_linears(l).items()} for l in blocks(model)]
        n_blk = [sum(a * b for a, b in s.values()) for s in shapes]
        c = cfg["p3"]
        rows, choice = [], {}
        t0 = time.perf_counter()
        for target in c["targets"]:
            cands = [("uniform", 0.0)] + [(m, lam) for m in c["measures"] for lam in c["lambdas"]]
            best = None
            for meas, lam in cands:
                sens = np.zeros(len(n_blk)) if meas == "uniform" else p3_sensitivity(cfg, meas, target, len(n_blk))
                s_blk = A.block_sparsities(sens, n_blk, target, lam, c["s_min"], c["s_max"])
                counts = A.integer_zero_counts(s_blk, shapes, target, c["s_min"], c["s_max"])
                _restore(model, cpu_w)
                sequential(model, data.calib,
                           lambda i, layer, st: prune_block(layer, st, "wanda", None, zero_counts=counts[i]) and None,
                           cfg["calib_chunk"], log=None)
                dev_nll = calib_nll(model, data.dev, cfg["eval_batch"])
                z = sum(sum(cc.values()) for cc in counts)
                row = {"target": target, "measure": meas, "lambda": lam, "dev_nll": dev_nll,
                       "block_sparsity": s_blk.tolist(), "zeros": z, "exact": z == round(target * sum(n_blk)),
                       "min_s": float(s_blk.min()), "max_s": float(s_blk.max())}
                rows.append(row)
                print({k: v for k, v in row.items() if k != "block_sparsity"}, flush=True)
                if meas != "uniform" and (best is None or dev_nll < best[0]["dev_nll"]):
                    best = (row, counts, sens)
            r, counts, sens = best
            choice[str(target)] = {"measure": r["measure"], "lambda": r["lambda"], "dev_nll": r["dev_nll"],
                                   "block_sparsity": r["block_sparsity"], "sensitivity": sens.tolist(),
                                   "zero_counts": counts, "rule": "min dev NLL over measure x lambda (32 dev seqs)"}
        write_jsonl(rows, job.dir / "candidates.jsonl")
        write_json(choice, job.dir / "choice.json")
        write_json({"seconds": time.perf_counter() - t0, "n_candidates": len(rows)}, job.dir / "summary.json")


def job_select_q3(cfg):
    data = Data(cfg)
    out = f"{R}/selection/q3"
    with Job(out, pull=[CAL, f"{R}/sensitivity/quant_probe"]) as job:
        bits = cfg["q3"]["bits"]
        model = load_model(cfg["model"])
        costs = block_bytes_table(model, bits)
        L = costs.shape[0]
        probe = read_json(f"{R}/sensitivity/quant_probe/probe.json")
        sens = {"probe": np.array([[next(r["delta_nll"] for r in probe["rows"] if r["block"] == i and r["bits"] == b)
                                    for b in bits] for i in range(L)])}
        log = {}
        import json
        with open(f"{CAL}/awq_search.jsonl", encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                log[(r["block"], r["bits"], r["group"])] = r["rel_err_best"]
        sens["proxy"] = np.array([[sum(log[(i, b, g)] for g in AWQ_GROUPS) for b in bits] for i in range(L)])
        del model
        rows, choice = [], {}
        t0 = time.perf_counter()
        for bb in cfg["q3"]["budgets"]:
            budget = int(costs[:, bits.index(bb)].sum())   # Q2 uniform eligible packed bytes; fixed parts identical
            best = None
            for meas in cfg["q3"]["measures"]:
                sel, kinfo = A.knapsack(costs, sens[meas], budget)
                block_bits = [bits[j] for j in sel]
                model = load_model(cfg["model"])
                awq = load_awq(next(model.parameters()).device)
                apply_awq_model(model, awq, block_bits)
                for i, layer in enumerate(blocks(model)):
                    quantize_block_(layer, block_bits[i], pack=False)
                dev_nll = calib_nll(model, data.dev, cfg["eval_batch"])
                del model
                torch.cuda.empty_cache() if torch.cuda.is_available() else None
                row = {"budget_bits": bb, "measure": meas, "block_bits": block_bits, "dev_nll": dev_nll, **kinfo}
                rows.append(row)
                print(row, flush=True)
                if best is None or dev_nll < best["dev_nll"]:
                    best = row
            choice[str(bb)] = {**best, "sensitivity": sens[best["measure"]].tolist(), "bits_options": bits,
                               "rule": "exact knapsack on packed bytes (DP unit = gcd of block byte costs); "
                                       "measure chosen by min dev NLL (32 dev seqs)"}
        write_jsonl(rows, job.dir / "candidates.jsonl")
        write_json(choice, job.dir / "choice.json")
        write_json({"seconds": time.perf_counter() - t0, "block_bytes": costs.tolist(), "bits": bits},
                   job.dir / "summary.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("job")
    ap.add_argument("name", nargs="?")
    a = ap.parse_args()
    cfg = load_config(a.config)
    set_root(cfg)
    seed_everything(cfg["seed"])
    {"calib_dense": lambda: job_calib_dense(cfg), "condition": lambda: job_condition(cfg, a.name),
     "probe_prune": lambda: job_probe_prune(cfg), "probe_quant": lambda: job_probe_quant(cfg),
     "select_p3": lambda: job_select_p3(cfg), "select_q3": lambda: job_select_q3(cfg),
     "resources": lambda: job_resources(cfg)}[a.job]()


if __name__ == "__main__":
    main()
