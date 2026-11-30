"""Model / tokenizer loading with recorded revisions (FP16, SDPA attention)."""
from __future__ import annotations

import torch

from .data import revisions

_KEYS = {"Qwen/Qwen2.5-1.5B": "model_base", "Qwen/Qwen2.5-1.5B-Instruct": "model_target",
         "Qwen/Qwen2.5-0.5B-Instruct": "model_draft"}


def revision_for(repo: str) -> str | None:
    """Pinned commit from the dataset lock file (same snapshot as the prefix banks), if present."""
    rev = revisions().get("revisions", {})
    return rev.get(_KEYS.get(repo, ""), None)


def device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def default_dtype():
    return torch.float16 if torch.cuda.is_available() else torch.float32


def load_tokenizer(repo: str):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(repo, revision=revision_for(repo))


def load_model(repo: str, dtype=None, dev: str | None = None, attn: str = "sdpa"):
    from transformers import AutoModelForCausalLM

    dtype = dtype or default_dtype()
    m = AutoModelForCausalLM.from_pretrained(repo, revision=revision_for(repo), torch_dtype=dtype,
                                             attn_implementation=attn)
    return m.to(dev or device()).eval()


def model_record(repo: str, model=None) -> dict:
    rev = revision_for(repo)
    if rev is None and "/" in repo and not repo.startswith((".", "/")) and ":" not in repo:
        try:  # not in the dataset lock: record the commit actually resolved from the Hub
            from huggingface_hub import HfApi

            rev = HfApi().model_info(repo).sha
        except Exception:
            pass
    out = {"repo": repo, "revision": rev}
    if model is not None:
        out["dtype"] = str(next(model.parameters()).dtype)
        out["attn_implementation"] = getattr(model.config, "_attn_implementation", None)
        out["n_params"] = sum(p.numel() for p in model.parameters())
        out["n_params_unique"] = sum(p.numel() for p in {id(p): p for p in model.parameters()}.values())
    return out
