"""Gradio app for GAAP earnings-release extraction (Gemma 4 E4B + lora-16k).

Uses plain `transformers` + `peft` (no Unsloth) so it runs on standard Space hardware.
Loads the base model once and toggles the LoRA adapter via `model.disable_adapter()`
to show the fine-tuned (`lora-16k`) and base (`gemma-4-E4B-it`) JSON outputs side by side
without doubling GPU memory.
"""
from __future__ import annotations

import json
import os
import re
import sys
import tempfile
import time
from pathlib import Path

# Reuse the repo's prompt-building, HTML parsing, and JSON parsing modules (vendored in space/ere_min/
# and checked against src/ere/ by tests/test_space_sync.py).
_SPACE_DIR = Path(__file__).resolve().parent
if str(_SPACE_DIR) not in sys.path:
    sys.path.insert(0, str(_SPACE_DIR))

from ere_min.parse_releases import DEFAULT_BUDGET_CHARS, html_to_text, trim_release
from ere_min.scoring import parse_output
from ere_min.split import prompt as build_training_prompt

BASE_MODEL = os.environ.get("BASE_MODEL", "unsloth/gemma-4-E4B-it")
ADAPTER_SOURCE = os.environ.get(
    "ADAPTER_SOURCE",
    "gs://jw-ere-dsa508/ere/models/lora-16k/adapter/",
)
MAX_NEW_TOKENS = int(os.environ.get("MAX_NEW_TOKENS", "160"))

_HTML_TAG = re.compile(r"<(?:html|body|table|tr|td|div|p|span)\b", re.IGNORECASE)
_CACHE: dict[str, object] = {}


def prepare_prompt(raw_text: str) -> str:
    """Convert raw HTML or pasted plain text into the exact training prompt format."""
    text = (raw_text or "").strip()
    if not text:
        return ""
    if _HTML_TAG.search(text):
        text = html_to_text(text)
    # Pipe-delimited releases use the exact pipeline trimmer; plain prose pastes without
    # markdown/pipe tables keep up to DEFAULT_BUDGET_CHARS so tables pasted as spaces aren't cut at 1500 chars.
    has_pipe_table = any(ln.startswith("|") for ln in text.splitlines())
    if has_pipe_table:
        if len(text) > DEFAULT_BUDGET_CHARS:
            text, _ = trim_release(text, DEFAULT_BUDGET_CHARS)
    else:
        text = text[:DEFAULT_BUDGET_CHARS]
    return build_training_prompt(text)


def resolve_adapter_path(source: str = ADAPTER_SOURCE) -> str:
    """Return a local path to the LoRA adapter (downloads gs:// into a fresh temp dir)."""
    if os.path.isdir(source):
        return source
    if source.startswith("gs://"):
        import gcsfs

        dest = tempfile.mkdtemp(prefix="ere-space-adapter-")
        # Default to anonymous read ("anon") for public GCS bucket on Spaces; set GCS_TOKEN="" to use ADC.
        token = os.environ.get("GCS_TOKEN", "anon")
        fs = gcsfs.GCSFileSystem(token=token) if token else gcsfs.GCSFileSystem()
        src_path = source.removeprefix("gs://").rstrip("/")
        fs.get(src_path + "/", dest.rstrip("/") + "/", recursive=True)
        return dest
    # Hugging Face Hub repo ID
    return source


def load_model(base_model: str = BASE_MODEL, adapter_source: str = ADAPTER_SOURCE):
    """Load base model + PEFT LoRA adapter once using plain transformers + peft."""
    key = f"{base_model}::{adapter_source}"
    if key in _CACHE:
        return _CACHE[key]

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoProcessor, AutoTokenizer

    adapter_path = resolve_adapter_path(adapter_source)
    has_cuda = torch.cuda.is_available()
    dtype = torch.bfloat16 if (has_cuda and torch.cuda.is_bf16_supported()) else torch.float32

    # Load tokenizer/processor from the saved adapter dir so the exact Gemma 4 chat template is preserved.
    try:
        tokenizer = AutoProcessor.from_pretrained(adapter_path)
    except Exception:
        tokenizer = AutoTokenizer.from_pretrained(adapter_path)

    model = AutoModelForCausalLM.from_pretrained(base_model, dtype=dtype)
    if has_cuda:
        model = model.to("cuda")
    model = PeftModel.from_pretrained(model, adapter_path)
    model.eval()

    _CACHE[key] = (model, tokenizer)
    return model, tokenizer


def _text_tokenizer(tok):
    return getattr(tok, "tokenizer", tok)


def _generate_one(model, tokenizer, user_prompt: str, max_new_tokens: int = MAX_NEW_TOKENS) -> tuple[str, float]:
    import torch

    text_tok = _text_tokenizer(tokenizer)
    if text_tok.pad_token is None:
        text_tok.pad_token = text_tok.eos_token

    chat_text = tokenizer.apply_chat_template(
        [{"role": "user", "content": user_prompt}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    enc = text_tok(chat_text, return_tensors="pt", add_special_tokens=False)
    device = next(model.parameters()).device
    enc = {k: v.to(device) for k, v in enc.items()}

    t0 = time.perf_counter()
    with torch.inference_mode():
        out = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            use_cache=True,
            pad_token_id=text_tok.pad_token_id,
        )
    elapsed = time.perf_counter() - t0
    new_tokens = out[0, enc["input_ids"].shape[1]:]
    raw = text_tok.decode(new_tokens, skip_special_tokens=True).strip()
    return raw, elapsed


def _format_json(raw: str) -> str:
    parsed = parse_output(raw)
    if parsed is not None:
        return json.dumps(parsed, indent=2)
    return raw


def extract_side_by_side(
    release_text: str,
    include_base: bool = True,
    base_model: str = BASE_MODEL,
    adapter_source: str = ADAPTER_SOURCE,
) -> tuple[str, str, str]:
    """Run lora-16k (and optionally base-e4b via disable_adapter) on pasted release text."""
    user_prompt = prepare_prompt(release_text)
    if not user_prompt:
        return "{}", "{}", "Paste an earnings release first."

    model, tokenizer = load_model(base_model=base_model, adapter_source=adapter_source)
    lora_raw, lora_sec = _generate_one(model, tokenizer, user_prompt)
    lora_pretty = _format_json(lora_raw)

    if include_base:
        with model.disable_adapter():
            base_raw, base_sec = _generate_one(model, tokenizer, user_prompt)
        base_pretty = _format_json(base_raw)
        status = f"lora-16k: {lora_sec:.2f}s | base-e4b: {base_sec:.2f}s | prompt chars: {len(user_prompt):,}"
    else:
        base_pretty = "(base comparison disabled)"
        status = f"lora-16k: {lora_sec:.2f}s | prompt chars: {len(user_prompt):,}"

    return lora_pretty, base_pretty, status


def build_demo():
    import gradio as gr

    try:
        import spaces  # Hugging Face ZeroGPU decorator when deployed on ZeroGPU
        run_fn = spaces.GPU(duration=90)(extract_side_by_side)
    except ImportError:
        run_fn = extract_side_by_side

    with gr.Blocks(title="Earnings Release GAAP Extractor (Gemma 4 E4B + LoRA)") as demo:
        gr.Markdown(
            "# Earnings Release GAAP Extractor\n"
            "Paste an SEC Item 2.02 earnings press release (plain text or HTML) to extract the most "
            "recent quarter's six GAAP fields (`period_end`, `fiscal_period`, `currency`, `revenue`, "
            "`net_income`, `diluted_eps`) in whole units. Compares the fine-tuned **lora-16k** adapter "
            "side by side with the base **Gemma 4 E4B-it** model."
        )
        release_in = gr.Textbox(
            label="Earnings Release Text (plain text or HTML)",
            placeholder="Paste press release text or HTML here...",
            lines=14,
        )
        with gr.Row():
            compare_base = gr.Checkbox(label="Compare with base model side by side", value=True)
            run_btn = gr.Button("Extract GAAP JSON", variant="primary")
        with gr.Row():
            lora_out = gr.Code(label="Fine-Tuned Model (lora-16k)", language="json")
            base_out = gr.Code(label="Base Model (Gemma 4 E4B-it)", language="json")
        status_out = gr.Textbox(label="Latency & Diagnostics", interactive=False)

        run_btn.click(
            fn=lambda txt, cmp: run_fn(txt, include_base=cmp),
            inputs=[release_in, compare_base],
            outputs=[lora_out, base_out, status_out],
        )
    return demo


if __name__ == "__main__":
    demo = build_demo()
    demo.launch(server_name="0.0.0.0", server_port=int(os.environ.get("PORT", "7860")))
