import shutil
import subprocess
import sys

import numpy as np
import pytest
import torch

from conftest import ROOT, TEST_OUT, make_tiny, write_cfg


# ----------------------------------------------------------------------------- Part A
@pytest.mark.parametrize("bq,bk", [(16, 16), (32, 8), (13, 29)])
def test_tiled_matches_dense_fwd_bwd(bq, bk):
    from task2_attention.attn_ops import dense_attention, tiled_attention, tiled_attention_autograd

    g = torch.Generator().manual_seed(0)
    q, k, v, do = (torch.randn(2, 3, 70, 16, generator=g, dtype=torch.float64) for _ in range(4))

    def grads(f):
        qq, kk, vv = (t.clone().requires_grad_(True) for t in (q, k, v))
        o = f(qq, kk, vv)
        o.backward(do)
        return o.detach(), qq.grad, kk.grad, vv.grad

    ref = grads(lambda a, b, c: dense_attention(a, b, c))
    for f in (lambda a, b, c: tiled_attention(a, b, c, bq, bk), lambda a, b, c: tiled_attention_autograd(a, b, c, bq, bk)):
        for x, y in zip(grads(f), ref):
            assert torch.allclose(x, y, atol=1e-9), (x - y).abs().max()
    sd = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)
    assert torch.allclose(sd, ref[0], atol=1e-9)


def test_edge_cases_cpu():
    from task2_attention.bench_ops import edge_cases

    e = edge_cases("cpu")
    assert all(v < 1e-5 for k, v in e.items() if k.startswith("causality"))
    assert e["all_masked_row_dense_output"] == "zeros"
    assert all(e[k] for k in e if k.startswith("extreme") and k.endswith("finite"))
    assert all(v < 1e-5 for k, v in e.items() if k.startswith("tile_"))


# ----------------------------------------------------------------------------- Part B
def test_linear_forms_equal_and_masks():
    from task2_attention.mqar_model import (MQARModel, head_masks, linear_quadratic, linear_recurrent, n_params,
                                            pair_counts, state_bytes)

    g = torch.Generator().manual_seed(0)
    q, k, v = (torch.randn(2, 2, 300, 8, generator=g, dtype=torch.float64) for _ in range(3))
    assert torch.allclose(linear_quadratic(q, k, v), linear_recurrent(q, k, v, 64), atol=1e-10)
    m = head_masks("window", 256)
    assert m[0, 200].sum() == 64 and not m[0, 200, 136] and m[0, 200, 137]
    md = head_masks("local_dilated", 256)
    offs = (200 - torch.nonzero(md[2, 200]).flatten()).tolist()
    assert all(o % 4 == 0 for o in offs) and max(offs) == 200 and len(offs) == 51
    ps = {a: n_params(MQARModel(a)) for a in ("dense", "window", "linear", "local_dilated", "hybrid")}
    assert len(set(ps.values())) == 1
    assert state_bytes("hybrid")["state_bytes"] <= state_bytes("linear")["state_bytes"]
    assert pair_counts("dense")["pairs_per_layer"] == 4 * 256 * 257 // 2


def test_mqar_supplied_test_rows_valid(data_root):
    from common.data import load, mqar_generator

    gen = mqar_generator()
    rows = load("mqar_test")[:50]
    for r in rows:
        gen.validate(r)


def test_mqar_group_pipeline(data_root):
    out = ROOT / "results_test" / "task2"
    if out.exists():
        shutil.rmtree(out)
    cfg = write_cfg("task2_tiny.yaml", f"""
inherit: {ROOT / 'configs' / 'task2_smoke.yaml'}
results_root: results_test/task2
mqar: {{updates: 20, eval_at: [10, 20], log_every: 5, sweep_T: [256], b3_prediction_file: configs/task2_smoke.yaml}}
""")
    for args in (["group", "--arch", "local_dilated", "--k", "4", "--regime", "mixed"],
                 ["group", "--arch", "hybrid", "--k", "16", "--regime", "mixed"],
                 ["group_test", "--arch", "hybrid", "--k", "16", "--regime", "mixed"], ["sweep"]):
        r = subprocess.run([sys.executable, "-m", "task2_attention.mqar_train", "--config", cfg, *args], cwd=ROOT,
                           capture_output=True, text=True)
        assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-4000:]
    from common.utils import read_json
    t = read_json(out / "mqar_test/local_dilated_K4_mixed_s6304/test.json")
    assert len(t["cells"]) == 9 and 0 <= t["cells"]["K4_far"]["acc"] <= 1


# ----------------------------------------------------------------------------- Part C
def test_kv_budget_and_packing():
    from task2_attention import kv_cache as KV

    g = KV.Geo(3, 2, 128)
    torch.manual_seed(0)
    Lc = 64 * 30 + 17   # realistic length: 72 protected FP16 positions must fit the INT4 budget
    Ks = [torch.randn(1, 2, Lc, 128) for _ in range(3)]
    Vs = [torch.randn(1, 2, Lc, 128) for _ in range(3)]
    B4 = KV.M_b(Lc, 4, g)
    for lay in ("token", "channel_k"):
        c = KV.uniform_quant(Ks, Vs, Lc, 4, lay, g)
        assert c.bytes["total"] == B4 == c.bytes["formula_M_b"]
        e = KV.reconstruction_error(Ks, Vs, c)
        assert 0 < e["k_rel_err"] < 0.2
    sc = torch.rand(Lc)
    for c in (KV.sink_recent(Ks, Vs, Lc, B4, g), KV.question_aware(Ks, Vs, Lc, B4, g, sc),
              KV.hybrid(Ks, Vs, Lc, B4, g, sc)):
        assert c.bytes["total"] <= B4
        assert set(range(8)) <= set(c.fp16_positions.tolist())
        assert set(range(Lc - 64, Lc)) <= set(c.fp16_positions.tolist())
    h = KV.hybrid(Ks, Vs, Lc, B4, g, sc)
    assert h.keys[0].shape[2] == Lc and torch.equal(h.positions, torch.arange(Lc))
    # one more FP16 position would exceed the budget
    n = len(h.fp16_positions)
    assert KV.hybrid_bytes(n + 1, Lc - n - 1, g)["total"] > B4


def test_kv_end_to_end(data_root):
    tiny = make_tiny(TEST_OUT / "tiny_qwen2_kv", hidden=256, heads=4, kv=2, inter=512, layers=2, seed=2)
    out = ROOT / "results_test" / "task2kv"
    if out.exists():
        shutil.rmtree(out)
    cfg = write_cfg("task2_kv_tiny.yaml", f"""
inherit: {ROOT / 'configs' / 'task2_smoke.yaml'}
results_root: results_test/task2kv
kv: {{model: {tiny}, n_prompts: 2, n_validate: 2, max_new_tokens: 6, bench_batches: [1, 2], bench_reps: 1,
      bench_warmup: 0, qualitative_ids: [KV-2048-start-0-00]}}
""")
    for mod, args in (("task2_attention.kv_eval", ["validate"]), ("task2_attention.kv_eval", ["eval"]),
                      ("task2_attention.kv_bench", [])):
        r = subprocess.run([sys.executable, "-m", mod, "--config", cfg, *args], cwd=ROOT, capture_output=True, text=True)
        assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-5000:]
    from common.utils import read_json, read_jsonl
    v = read_json(out / "kv_validate/validation.json")
    assert v["all_finite"] and v["all_full_retention_equal"] and v["max_split_vs_full_abs"] < 1e-3
    for c in v["cases"]:
        assert c.get("rope_evicted_vs_masked_full_max_abs", 0) < 1e-3, c
    rows = read_jsonl(out / "kv_eval/per_prompt.jsonl")
    assert {r["method"] for r in rows} == {"full_fp16", "evict_sink_recent", "evict_question_aware", "int4_token",
                                           "int4_channel_k", "hybrid_fp16_int2"}
    assert all(r["ctx_bytes"] <= r["budget_bytes"] for r in rows if r["method"] != "full_fp16")
    b = read_json(out / "kv_bench/bench.json")["rows"]
    assert all(r["serialized_bytes"] == r["formula_bytes_M4"] for r in b)
    assert all(r["roundtrip_max_abs_vs_fakequant"] < 1e-2 for r in b)
