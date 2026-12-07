"""Load Gemma 4 E4B (optionally with a LoRA adapter) and generate extractions.

Used by the evaluation runner and the served demo. Needs the training environment
(unsloth, torch); nothing here is imported by the data pipeline.
"""
from __future__ import annotations

import os
import shutil
import tempfile

from . import storage

BASE_MODEL = "unsloth/gemma-4-E4B-it"
MAX_SEQ_LENGTH = 6144
MAX_NEW_TOKENS = 160


def local_adapter(adapter: str | None) -> str | None:
    """Return a local directory for the adapter, downloading it from gs:// if needed."""
    if not adapter or not storage.is_remote(adapter):
        return adapter
    dest = os.path.join(tempfile.gettempdir(), "ere-adapters", adapter.rstrip("/").split("/")[-1])
    if not os.path.exists(os.path.join(dest, "adapter_config.json")):
        shutil.rmtree(dest, ignore_errors=True)
        storage.get_dir(adapter, dest)
    return dest


def load(base: str = BASE_MODEL, adapter: str | None = None, max_seq_length: int = MAX_SEQ_LENGTH):
    """Model in 4-bit (the same quantization it was trained with) plus its tokenizer."""
    from unsloth import FastModel
    from unsloth.chat_templates import get_chat_template

    path = local_adapter(adapter) or base
    model, tokenizer = FastModel.from_pretrained(model_name=path, max_seq_length=max_seq_length,
                                                 load_in_4bit=True, full_finetuning=False)
    tokenizer = get_chat_template(tokenizer, chat_template="gemma-4")
    FastModel.for_inference(model)
    return model, tokenizer


def _text_tokenizer(tokenizer):
    return getattr(tokenizer, "tokenizer", tokenizer)


def chat_prompt(tokenizer, prompt: str) -> str:
    return tokenizer.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                         add_generation_prompt=True, enable_thinking=False)


def generate(model, tokenizer, prompts: list[str], max_new_tokens: int = MAX_NEW_TOKENS) -> list[str]:
    """Greedy decoding (deterministic), left-padded batch. Returns only the new text."""
    import torch

    tok = _text_tokenizer(tokenizer)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    texts = [chat_prompt(tokenizer, p) for p in prompts]
    enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
    with torch.inference_mode():
        out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, use_cache=True,
                             pad_token_id=tok.pad_token_id)
    new = out[:, enc["input_ids"].shape[1]:]
    return tok.batch_decode(new, skip_special_tokens=True)
