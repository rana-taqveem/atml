"""Task 3 shared pieces: prompts, answer extraction, cached-LM wrappers, sampling, draft loading.

Prompt format (identical for target, drafts, training, banks and evaluation; same as the course's
prefix-bank script): Qwen chat template with the default system prompt and one user turn whose
content is the raw GSM8K question / short-form input; add_generation_prompt=True.
EOS set: {<|im_end|>, <|endoftext|>} for both models. Sampling: temperature 1, top-p 1, no top-k,
over the full 151,936-entry vocabulary.
"""
from __future__ import annotations

import os
import re

import torch
import torch.nn.functional as F

from common.data import load

TARGET = os.environ.get("PA4_T3_TARGET", "Qwen/Qwen2.5-1.5B-Instruct")   # env override only for CPU tests
DRAFT = os.environ.get("PA4_T3_DRAFT", "Qwen/Qwen2.5-0.5B-Instruct")


# ----------------------------------------------------------------------------- prompts
def eos_ids(tok) -> set[int]:
    return {tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|endoftext|>")}


def chat_ids(tok, text: str) -> list[int]:
    return tok.apply_chat_template([{"role": "user", "content": text}], tokenize=True, add_generation_prompt=True)


def test_prompts() -> list[dict]:
    """120 held-out prompts with the same IDs as the course prefix banks."""
    out = []
    for r in sorted(load("gsm8k_test"), key=lambda x: x["order"]):
        ex = r["example"]
        out.append({"id": f"GSM8K-{r['order']:04d}", "text": ex["question"], "domain": "math",
                    "workload": "math", "answer": gsm_answer(ex["answer"])})
    for r in load("short_test"):
        out.append({"id": r["id"], "text": r["input"], "domain": "short", "workload": r["split"],
                    "answer": r["answer"], "family": r["family"]})
    return out


def train_prompts() -> dict[str, list[dict]]:
    math = [{"id": f"GSM8K-train-{r['order']:04d}", "text": r["example"]["question"], "cat": "math"}
            for r in sorted(load("gsm8k_train"), key=lambda x: x["order"])]
    short = [{"id": r["id"], "text": r["input"], "cat": "short", "family": r["family"]} for r in load("short_train")]
    return {"math": math, "short": short}


# ----------------------------------------------------------------------------- answers
def gsm_answer(sol: str) -> str:
    return sol.split("####")[-1].strip().replace(",", "")


_num = re.compile(r"-?\d[\d,]*\.?\d*")


def extract_math(text: str) -> str | None:
    m = re.search(r"\\boxed\{([^}]*)\}", text)
    cand = m.group(1) if m else None
    nums = _num.findall(cand if cand else text)
    if not nums:
        return None
    v = nums[-1].replace(",", "").rstrip(".")
    try:
        f = float(v)
        return str(int(f)) if f == int(f) else str(f)
    except ValueError:
        return None


def math_correct(text: str, gold: str) -> int:
    p = extract_math(text)
    try:
        return int(p is not None and abs(float(p) - float(gold)) < 1e-6)
    except ValueError:
        return 0


def norm_short(s: str) -> str:
    return s.strip().strip("\"'`.").strip().lower()


def short_eval(text: str, gold: str) -> dict:
    first = text.strip().splitlines()[0] if text.strip() else ""
    ext = norm_short(first)
    return {"correct": int(ext == norm_short(gold)), "format_compliant": int(norm_short(text) == ext and len(ext) > 0),
            "extracted": ext}


# ----------------------------------------------------------------------------- cached LM wrappers
class HFLM:
    """Stateful wrapper: feed(tokens) appends to the KV cache and returns FP32 logits for each fed token."""

    def __init__(self, model):
        self.model = model
        self.dev = next(model.parameters()).device
        self.reset()

    def reset(self):
        from transformers import DynamicCache

        cfg = self.model.config if hasattr(self.model, "config") else self.model.base_model.config
        self.cache = DynamicCache(config=cfg)
        self.n = 0

    @torch.no_grad()
    def feed(self, toks: list[int]) -> torch.Tensor:
        ids = torch.tensor(toks, device=self.dev).unsqueeze(0)
        out = self.model(input_ids=ids, past_key_values=self.cache, use_cache=True,
                         cache_position=torch.arange(self.n, self.n + len(toks), device=self.dev))
        self.n += len(toks)
        return out.logits[0].float()

    def crop(self, n: int):
        self.cache.crop(n)
        self.n = n


def probs_of(logits: torch.Tensor, temperature: float = 1.0) -> torch.Tensor:
    return F.softmax(logits.float() / temperature, -1)


def sample(p: torch.Tensor, gen: torch.Generator) -> int:
    return int(torch.multinomial(p, 1, generator=gen).item())


@torch.no_grad()
def sample_sequence(lm: HFLM, prompt: list[int], max_new: int, eos: set[int], gen: torch.Generator,
                    ignore_eos: bool = False) -> list[int]:
    """Plain ancestral sampling (target-only reference / bank generation), batch 1."""
    lm.reset()
    logits = lm.feed(prompt)[-1]
    out = []
    for _ in range(max_new):
        t = sample(probs_of(logits), gen)
        out.append(t)
        if t in eos and not ignore_eos:
            break
        if len(out) == max_new:
            break
        logits = lm.feed([t])[-1]
    return out


@torch.no_grad()
def batched_sample(model, prompts: list[list[int]], max_new: int, eos: set[int], gen: torch.Generator,
                   pad_id: int) -> list[list[int]]:
    """Left-padded batched ancestral sampling (answer-quality runs). One generator per batch."""
    from transformers import DynamicCache

    dev = next(model.parameters()).device
    B = len(prompts)
    L = max(len(p) for p in prompts)
    ids = torch.full((B, L), pad_id, dtype=torch.long, device=dev)
    att = torch.zeros(B, L, dtype=torch.long, device=dev)
    for i, p in enumerate(prompts):
        ids[i, L - len(p):] = torch.tensor(p, device=dev)
        att[i, L - len(p):] = 1
    pos = (att.cumsum(1) - 1).clamp(min=0)
    cache = DynamicCache(config=model.config)
    out = model(input_ids=ids, attention_mask=att, position_ids=pos, past_key_values=cache, use_cache=True)
    logits = out.logits[:, -1].float()
    done = torch.zeros(B, dtype=torch.bool, device=dev)
    res = [[] for _ in range(B)]
    cur_pos = pos[:, -1]
    eos_t = torch.tensor(sorted(eos), device=dev)
    for _ in range(max_new):
        nxt = torch.multinomial(F.softmax(logits, -1), 1, generator=gen).squeeze(1)
        nxt = torch.where(done, torch.full_like(nxt, pad_id), nxt)
        for i in range(B):
            if not done[i]:
                res[i].append(int(nxt[i]))
        done = done | torch.isin(nxt, eos_t)
        if done.all():
            break
        att = torch.cat([att, torch.ones(B, 1, dtype=att.dtype, device=dev)], 1)
        cur_pos = cur_pos + 1
        out = model(input_ids=nxt.unsqueeze(1), attention_mask=att, position_ids=cur_pos.unsqueeze(1),
                    past_key_values=cache, use_cache=True)
        logits = out.logits[:, -1].float()
    return res


# ----------------------------------------------------------------------------- drafts
DRAFT_NAMES = ["original", "off_s6304", "off_s6305", "on_s6304", "on_s6305"]


def adapter_dir(R: str, name: str) -> str:
    method, seed = name.split("_s")
    return f"{R}/train/{method}_s{seed}/adapter"


def load_draft(name: str, R: str, merged: bool = True, dtype=None):
    """Original 0.5B, or a fresh FP16 0.5B backbone with the trained LoRA adapter merged (or wrapped)."""
    from common.models import load_model

    m = load_model(DRAFT, dtype=dtype)
    if name == "original":
        return m
    from peft import PeftModel

    pm = PeftModel.from_pretrained(m, adapter_dir(R, name))
    pm.eval()
    return pm.merge_and_unload() if merged else pm
