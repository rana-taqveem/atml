import itertools
import shutil
import subprocess
import sys

import numpy as np
import pytest
import torch

from conftest import ROOT, write_cfg


# ----------------------------------------------------------------------------- units
def test_quantizer_formula_and_packing():
    from task1_compress.quant import pack_bits, packed_bytes_formula, quantize_groups, unpack_bits

    torch.manual_seed(0)
    W = torch.randn(8, 256) * 0.02
    for b in (2, 3, 4, 8):
        q, z, s, deq = quantize_groups(W, b)
        assert q.max() <= 2 ** b - 1 and z.max() <= 2 ** b - 1
        # handout formula: w_hat = s [clip(round(w/s) + z, 0, 2^b-1) - z]
        Wg = W.reshape(8, 2, 128)
        sf = s.float().unsqueeze(-1)
        ref = sf * (torch.clamp(torch.round(Wg / sf) + z.float().unsqueeze(-1), 0, 2 ** b - 1) - z.float().unsqueeze(-1))
        assert torch.allclose(ref.reshape(8, 256), deq)
        err = (deq - W).abs().max() / (W.abs().max())
        assert err < {2: 0.6, 3: 0.3, 4: 0.15, 8: 0.01}[b]
        pk = pack_bits(q, b)
        assert torch.equal(unpack_bits(pk, b, q.numel()).to(torch.uint8), q.reshape(-1))
        f = packed_bytes_formula(8, 256, b)
        assert pk.numel() == f["codes"] and f["scales"] == 2 * 16


def test_row_masks_and_24():
    from task1_compress.prune import nm_mask, row_counts, row_mask

    torch.manual_seed(0)
    sc = torch.rand(6, 16)
    c = row_counts(6, 16, 50)
    assert c.sum() == 50 and c.max() - c.min() <= 1
    m = row_mask(sc, c)
    assert torch.equal(m.sum(1), c)
    for r in range(6):  # pruned entries are the lowest scores of the row
        assert sc[r][m[r]].max() <= sc[r][~m[r]].min()
    m24 = nm_mask(sc, 2, 4).reshape(6, 4, 4)
    assert (m24.sum(-1) == 2).all()


def test_p3_allocation_exact():
    from task1_compress.allocate import block_sparsities, integer_zero_counts

    shapes = [{"a": (64, 128), "b": (256, 128)} for _ in range(5)]
    n = [sum(o * k for o, k in s.values()) for s in shapes]
    sens = [3.0, 1.0, 0.5, 2.0, 0.1]
    for target in (0.5, 0.75):
        s = block_sparsities(sens, n, target, 0.2)
        assert (s >= 0.1 - 1e-9).all() and (s <= 0.85 + 1e-9).all()
        assert abs((s * n).sum() / sum(n) - target) < 1e-9
        assert np.argmin(s) == 0                    # most sensitive block pruned least
        counts = integer_zero_counts(s, shapes, target)
        assert sum(sum(c.values()) for c in counts) == round(target * sum(n))


def test_knapsack_matches_bruteforce():
    from task1_compress.allocate import knapsack

    rng = np.random.default_rng(0)
    costs = rng.integers(2000, 9000, size=(4, 3)).astype(float)
    vals = rng.random((4, 3))
    budget = int(costs.mean(1).sum())
    sel, info = knapsack(costs, vals, budget, unit=1)
    best = min((c for c in itertools.product(range(3), repeat=4) if costs[np.arange(4), c].sum() <= budget),
               key=lambda c: vals[np.arange(4), c].sum())
    assert abs(vals[np.arange(4), best].sum() - info["objective"]) < 1e-12


def test_knapsack_exact_budget_allows_uniform():
    """Real Qwen2.5-1.5B block byte costs (bits 2/3/4/8): the uniform allocation meets each Q2 budget
    exactly and must stay feasible (the KiB-rounded version forced one block down a bit width)."""
    from task1_compress.allocate import knapsack

    costs = np.array([[12520704, 18415488, 24310272, 47889408]] * 28)
    vals = np.tile([0.2, 0.03, 0.004, 0.0], (28, 1)) * np.linspace(1, 2, 28)[:, None]
    for j in (1, 2):                          # INT3 and INT4 budgets
        budget = int(costs[:, j].sum())
        sel, info = knapsack(costs, vals, budget)
        assert (sel == j).all() and info["bytes"] == budget and info["dp_unit_bytes"] == 45696


def test_hellaswag_preprocess():
    from task1_compress.evaluate import _preprocess, hellaswag_doc

    assert _preprocess("  Hi [title] there [step] now  ") == "Hi. there now"
    d = hellaswag_doc({"activity_label": "Cooking", "ctx_a": "A man cuts.", "ctx_b": "he then",
                       "endings": ["a", "b", "c", "d"], "label": "2"})
    assert d["query"] == "Cooking: A man cuts. He then" and d["gold"] == 2


def test_eligible_and_awq_fold(tiny_model):
    from task1_compress.model_utils import eligible, non_eligible_bytes, ties
    from task1_compress.quant import apply_awq_scales_, o_foldable
    from transformers import AutoModelForCausalLM

    m = AutoModelForCausalLM.from_pretrained(tiny_model, torch_dtype=torch.float32).eval()
    el = eligible(m)
    assert len(el) == 2 * 7 and {p for _, p, _ in el} == {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj",
                                                         "up_proj", "down_proj"}
    t = ties(m)
    assert t["tie_word_embeddings"] and t["lm_head_shares_embedding_storage"]
    emb = m.get_input_embeddings().weight.numel()
    assert non_eligible_bytes(m) < 2 * (emb + 10 ** 6)   # tied head counted once
    assert not o_foldable(m.model.layers[0])            # GQA: explicit o_proj scale path
    ids = torch.randint(0, 1000, (2, 20))
    with torch.no_grad():
        y0 = m(ids).logits
        g = torch.Generator().manual_seed(0)
        for layer in m.model.layers:
            sc = {k: torch.rand(n, generator=g) * 3 + 0.2 for k, n in
                  (("qkv", 128), ("gate_up", 128), ("down", 256), ("o", 128))}
            apply_awq_scales_(layer, sc)
        y1 = m(ids).logits
    assert torch.allclose(y0, y1, atol=1e-4, rtol=1e-4)


# ----------------------------------------------------------------------------- end to end
def run(cfg, *args):
    r = subprocess.run([sys.executable, "-m", "task1_compress.jobs", "--config", cfg, *args], cwd=ROOT,
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-6000:]
    return r


def test_task1_pipeline(tiny_model, data_root):
    out = ROOT / "results_test" / "task1"
    if out.exists():
        shutil.rmtree(out)
    cfg = write_cfg("task1_tiny.yaml", f"""
inherit: {ROOT / 'configs' / 'task1.yaml'}
results_root: results_test/task1
model: {tiny_model}
calib_chunk: 4
eval_batch: 4
hs_batch: 8
limits: {{n_calib: 8, n_dev: 4, n_windows: 6, n_hellaswag_full: 12, n_hellaswag_subset: 8}}
p3: {{lambdas: [0.1]}}
resources: {{prefill_lens: [32, 64], decode_tokens: 4, decode_prompt: 16, warmup: 1, reps: 2}}
""")
    for args in (["calib_dense"], ["condition", "fp16"], ["condition", "p1_s50"], ["condition", "p2_s25"],
                 ["condition", "p2_24_s50"], ["condition", "q1_b3"], ["condition", "q2_b4"], ["probe_prune"],
                 ["select_p3"], ["condition", "p3_s50"], ["probe_quant"], ["select_q3"], ["condition", "q3_int4"],
                 ["condition", "q3_int3"], ["resources"]):
        run(cfg, *args)
    from common.utils import read_json
    s = read_json(out / "conditions/p3_s50/summary.json")
    assert s["sparsity_check"]["ok"]
    s24 = read_json(out / "conditions/p2_24_s50/summary.json")
    assert abs(s24["storage"]["sparsity"] - 0.5) < 1e-9
    q2 = read_json(out / "conditions/q2_b4/summary.json")
    assert q2["awq_fp_rescaling_check"]["rel_hidden_err"] < 1e-4
    for bb in (4, 3):
        q3 = read_json(out / f"conditions/q3_int{bb}/summary.json")
        q2b = read_json(out / f"conditions/q2_b{bb}/summary.json") if (out / f"conditions/q2_b{bb}").exists() else None
        assert q3["storage"]["eligible_bytes"] <= q3["q3_choice"]["budget"]
        if q2b:
            assert q3["storage"]["total_bytes"] <= q2b["storage"]["total_bytes"]
    fp = read_json(out / "conditions/fp16/summary.json")
    assert fp["quality"]["wikitext2_test"]["N"] == 5 * 40 + 17
