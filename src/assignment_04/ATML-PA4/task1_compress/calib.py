"""Sequential block-wise calibration engine (the Wanda / AutoAWQ "catcher" pattern).

1. Embed the calibration sequences and capture the inputs + keyword arguments of block 0.
2. For each block: run it with forward hooks on its eligible linears (statistics pass), let the
   caller compress the block, then run it again (output pass) to (a) measure each projection's
   relative output error against its pre-compression weights on the inputs it actually receives
   and (b) produce the inputs of the next block. Later blocks therefore see earlier compressed
   blocks, as in the published Wanda procedure.

Activations stay on the GPU in FP16 (128 x 512 x 1536 x 2 B ~= 200 MB per buffer).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .model_utils import block_linears, blocks


class _Stop(Exception):
    pass


@torch.no_grad()
def capture_block0(model, seqs: torch.Tensor, chunk: int = 8):
    """Return (inputs [N,T,H] fp16 on device, kwargs for the decoder layer)."""
    dev = next(model.parameters()).device
    layer0 = blocks(model)[0]
    store = {}

    def hook(mod, args, kwargs):
        store.setdefault("h", []).append(args[0].detach())
        if "kw" not in store:
            store["kw"] = {k: v for k, v in kwargs.items() if k not in ("past_key_values", "past_key_value")}
        raise _Stop

    h = layer0.register_forward_pre_hook(hook, with_kwargs=True)
    try:
        for s in range(0, seqs.shape[0], chunk):
            try:
                model(input_ids=seqs[s:s + chunk].to(dev), use_cache=False)
            except _Stop:
                pass
    finally:
        h.remove()
    kw = store["kw"]
    kw["use_cache"] = False
    return torch.cat(store["h"], 0), kw


@torch.no_grad()
def run_block(layer, inps: torch.Tensor, kw: dict, chunk: int = 8) -> torch.Tensor:
    outs = torch.empty_like(inps)
    for s in range(0, inps.shape[0], chunk):
        o = layer(inps[s:s + chunk], **kw)
        outs[s:s + chunk] = o[0] if isinstance(o, tuple) else o
    return outs


class InputStats:
    """Forward hooks collecting per-input-channel statistics of each eligible linear.

    sq[name]   = sum_t x_tj^2      (Wanda: ||X_j||_2 = sqrt(sq))
    absum[name]= sum_t |x_tj|       (AWQ activation scale: mean |x_j|)
    keep: names of linears whose raw inputs are stored (for the AWQ grid search); True = all.
    """

    def __init__(self, layer, keep=False):
        self.lin = block_linears(layer)
        self.sq, self.absum, self.n, self.x = {}, {}, {}, {}
        self.keep = keep
        self.handles = [m.register_forward_hook(self._hook(p)) for p, m in self.lin.items()]

    def _hook(self, name):
        def f(mod, inp, out):
            x = inp[0].detach().reshape(-1, inp[0].shape[-1])
            xf = x.float()
            if name not in self.sq:
                self.sq[name] = torch.zeros(x.shape[1], device=x.device, dtype=torch.float64)
                self.absum[name] = torch.zeros_like(self.sq[name])
                self.n[name] = 0
                self.x[name] = []
            self.sq[name] += xf.pow(2).sum(0).double()
            self.absum[name] += xf.abs().sum(0).double()
            self.n[name] += x.shape[0]
            if self.keep is True or (self.keep and name in self.keep):
                self.x[name].append(x)
        return f

    def norms(self, name) -> torch.Tensor:
        return self.sq[name].sqrt().float()

    def mean_abs(self, name) -> torch.Tensor:
        return (self.absum[name] / self.n[name]).float()

    def inputs(self, name) -> torch.Tensor:
        return torch.cat(self.x[name], 0)

    def remove(self):
        for h in self.handles:
            h.remove()


class OutputError:
    """Relative output error ||Y - Y_hat||^2 / ||Y||^2 of each linear vs. its reference weights."""

    def __init__(self, layer, ref_weights: dict[str, torch.Tensor], ref_bias: dict | None = None):
        self.lin = block_linears(layer)
        self.ref = ref_weights
        self.bias = ref_bias or {}
        self.num = {p: 0.0 for p in self.lin}
        self.den = {p: 0.0 for p in self.lin}
        self.handles = [m.register_forward_hook(self._hook(p)) for p, m in self.lin.items()]

    def _hook(self, name):
        def f(mod, inp, out):
            x = inp[0].reshape(-1, inp[0].shape[-1])
            y = out.reshape(-1, out.shape[-1]).float()
            yr = F.linear(x, self.ref[name], self.bias.get(name)).float()
            self.num[name] += (y - yr).pow(2).sum().item()
            self.den[name] += yr.pow(2).sum().item()
        return f

    def result(self) -> dict:
        return {p: self.num[p] / max(self.den[p], 1e-30) for p in self.lin}

    def remove(self):
        for h in self.handles:
            h.remove()


class StoredStats:
    """Stand-in for InputStats built from saved per-channel norms (isolated sensitivity probes)."""

    def __init__(self, xnorm: dict[str, torch.Tensor], device):
        self._n = {k: v.to(device) for k, v in xnorm.items()}

    def norms(self, name):
        return self._n[name]


@torch.no_grad()
def sequential(model, seqs: torch.Tensor, compress_block, chunk: int = 8, keep_inputs: bool = False,
               log=print) -> list[dict]:
    """Run the sequential calibration loop.

    compress_block(i, layer, stats: InputStats) is called after the statistics pass and must modify
    the layer in place; it may return a dict of extra per-block info. Returns per-block records with
    the projection output errors (vs. weights before compress_block) and any returned info.
    """
    import time

    from common.timing import sync

    assert seqs.shape[0] % chunk == 0, "calibration count must be a multiple of the chunk size"
    inps, kw = capture_block0(model, seqs, chunk)
    records = []
    for i, layer in enumerate(blocks(model)):
        sync(); t0 = time.perf_counter()
        st = InputStats(layer, keep=keep_inputs)
        run_block(layer, inps, kw, chunk)
        st.remove()
        lin = block_linears(layer)
        ref = {p: m.weight.detach().clone() for p, m in lin.items()}
        refb = {p: (m.bias.detach().clone() if m.bias is not None else None) for p, m in lin.items()}
        sync(); t1 = time.perf_counter()
        info = compress_block(i, layer, st) or {}
        sync(); t2 = time.perf_counter()
        del st
        oe = OutputError(layer, ref, refb)
        inps = run_block(layer, inps, kw, chunk)
        oe.remove()
        sync(); t3 = time.perf_counter()
        records.append({"block": i, "output_rel_err": oe.result(), "t_stats_s": t1 - t0,
                        "t_compress_s": t2 - t1, "t_output_s": t3 - t2, **info})
        del ref, refb
        if log and (i % 7 == 0 or i == len(blocks(model)) - 1):
            log(f"[calib] block {i} done")
    del inps
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return records


@torch.no_grad()
def dense_stats(model, seqs: torch.Tensor, per_block, chunk: int = 8, keep_inputs: bool = False):
    """Sequential pass over the *unmodified* model; per_block(i, layer, stats) collects anything."""
    assert seqs.shape[0] % chunk == 0, "calibration count must be a multiple of the chunk size"
    inps, kw = capture_block0(model, seqs, chunk)
    out = []
    for i, layer in enumerate(blocks(model)):
        st = InputStats(layer, keep=keep_inputs)
        nxt = run_block(layer, inps, kw, chunk)
        st.remove()
        out.append(per_block(i, layer, st))
        del st
        inps = nxt
    return out


@torch.no_grad()
def calib_nll(model, seqs: torch.Tensor, batch_size: int = 8) -> float:
    """Mean next-token NLL over all positions 1..T-1 of the given sequences (dev/probe criterion)."""
    from .evaluate import target_logprobs

    dev = next(model.parameters()).device
    tot, n = 0.0, 0
    for s in range(0, seqs.shape[0], batch_size):
        ids = seqs[s:s + batch_size].to(dev)
        lp = target_logprobs(model, ids, torch.ones_like(ids))
        tot += -lp.double().sum().item()
        n += lp.numel()
    return tot / n


def load_token_seqs(rows: list[dict]) -> torch.Tensor:
    return torch.tensor([r["token_ids"] for r in rows], dtype=torch.long)


def layer_kind(p: str) -> str:
    return "attn" if p in ("q_proj", "k_proj", "v_proj", "o_proj") else "mlp"


def module_name(i: int, p: str) -> str:
    return f"model.layers.{i}.{'self_attn' if layer_kind(p) == 'attn' else 'mlp'}.{p}"


__all__ = ["capture_block0", "run_block", "InputStats", "OutputError", "sequential", "dense_stats",
           "calib_nll", "load_token_seqs", "module_name", "nn"]
