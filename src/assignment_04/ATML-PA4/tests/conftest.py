"""CPU test fixtures: tiny random Qwen2 models (real Qwen tokenizer) and synthetic data files in the
course schema. Nothing here touches the real datasets or the HF run store."""
from __future__ import annotations

import gzip
import json
import os
import random
import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ["PA4_STORE_DISABLE"] = "1"
os.environ.pop("HF_TOKEN", None)
TEST_OUT = ROOT / "outputs" / "test"


def _write(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    op = gzip.open if path.suffix == ".gz" else open
    with op(path, "wt", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def make_tiny(path: Path, hidden=128, layers=2, heads=4, kv=2, inter=256, seed=0):
    import torch
    from transformers import AutoTokenizer, Qwen2Config, Qwen2ForCausalLM

    if (path / "config.json").exists():
        return path
    torch.manual_seed(seed)
    cfg = Qwen2Config(vocab_size=151936, hidden_size=hidden, intermediate_size=inter, num_hidden_layers=layers,
                      num_attention_heads=heads, num_key_value_heads=kv, max_position_embeddings=8192,
                      tie_word_embeddings=True, rope_theta=10000.0, torch_dtype="float32",
                      eos_token_id=151645, bos_token_id=151643)
    m = Qwen2ForCausalLM(cfg)
    with torch.no_grad():  # larger-than-default init so logits are not uniform
        for p in m.parameters():
            if p.dim() == 2:
                p.normal_(0, 0.05)
    m.save_pretrained(path)
    AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct").save_pretrained(path)
    return path


@pytest.fixture(scope="session")
def tiny_model():
    return str(make_tiny(TEST_OUT / "tiny_qwen2"))


@pytest.fixture(scope="session")
def tiny_draft():
    return str(make_tiny(TEST_OUT / "tiny_qwen2_draft", hidden=128, layers=1, seed=1))


@pytest.fixture(scope="session")
def data_root():
    """Synthetic course data repository (same file names and fields as the real one)."""
    root = TEST_OUT / "data_repo"
    if root.exists():
        shutil.rmtree(root)
    rng = random.Random(0)
    pub = root / "data" / "public_locked"
    toks = lambda n: [rng.randrange(100, 30000) for _ in range(n)]
    _write(pub / "c4_calibration_locked.jsonl.gz", [{"source_row": i, "token_ids": toks(64)} for i in range(16)])
    _write(pub / "c4_development_locked.jsonl.gz", [{"source_row": i, "token_ids": toks(64)} for i in range(8)])
    for name in ("wikitext2_test_windows_locked", "c4_validation_windows_locked"):
        rows = []
        for i in range(6):
            n = 40 if i < 5 else 17
            rows.append({"token_ids": toks(n + 1), "score_target_offsets": [1, n + 1], "scored_tokens": n})
        _write(pub / f"{name}.jsonl.gz", rows)
    words = "the man walks his dog in the park while a woman reads a book and children play".split()
    sent = lambda k: " ".join(rng.choice(words) for _ in range(k))
    _write(pub / "hellaswag_val_locked.jsonl.gz", [
        {"order": i, "source_row_index": i, "example": {
            "activity_label": "Walking", "ctx_a": sent(8) + ".", "ctx_b": sent(4),
            "endings": [sent(rng.randrange(4, 9)) + " [title] x." for _ in range(4)], "label": str(i % 4)}}
        for i in range(24)])
    # Task 2/3 bundled files are copied from the real clone (small) when present
    real = ROOT / "external" / "atml-pa4-datasets"
    for sub in ("data/mqar", "data/kv_retrieval", "data/short_form", "scripts"):
        if (real / sub).exists():
            shutil.copytree(real / sub, root / sub, dirs_exist_ok=True)
    gsm = [{"order": i, "source_row_index": i, "example": {
        "question": f"Tom has {i + 2} apples and buys {i + 3} more. How many apples does he have?",
        "answer": f"He has {i + 2} + {i + 3} = {2 * i + 5}.\n#### {2 * i + 5}"}} for i in range(12)]
    _write(pub / "gsm8k_train_locked.jsonl.gz", gsm[:8])
    _write(pub / "gsm8k_test_locked.jsonl.gz", gsm[8:])
    (root / "data" / "local_source_revisions.json").write_text(json.dumps({"repos": {}, "revisions": {}}))
    os.environ["PA4_DATA_REPO"] = str(root)
    return root


def write_cfg(name: str, text: str) -> str:
    p = TEST_OUT / "configs" / name
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text)
    return str(p)
