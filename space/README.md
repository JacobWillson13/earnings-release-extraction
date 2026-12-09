---
title: Earnings Release GAAP Extractor
emoji: 📊
colorFrom: blue
colorTo: green
sdk: gradio
sdk_version: 5.23.0
app_file: app.py
suggested_hardware: zero-a10g
pinned: false
---

# Earnings Release GAAP Extractor (Gemma 4 E4B + LoRA)

Extracts the most recent quarter's six GAAP fields (`period_end`, `fiscal_period`, `currency`, `revenue`, `net_income`, `diluted_eps`) in whole units from an SEC Item 2.02 earnings press release, comparing the fine-tuned **`lora-16k`** adapter (94.8% test record accuracy) side by side with the base **`Gemma 4 E4B-it`** model (51.7% test record accuracy).

Runs in **bf16** (`unsloth/gemma-4-E4B-it`, no `bitsandbytes`) on **Hugging Face ZeroGPU**, loading the base model once and toggling `lora-16k` via `model.disable_adapter()`.

## Configuration (Environment Variables)
- `BASE_MODEL`: Base model ID (default: `unsloth/gemma-4-E4B-it`).
- `ADAPTER_SOURCE`: Local path, GCS prefix (default: `gs://jw-ere-dsa508/ere/models/lora-16k/adapter/`), or Hugging Face Hub repo ID.
- `GCS_TOKEN`: Defaults to `anon` for public-read GCS on Spaces; set `GCS_TOKEN=""` locally to use Application Default Credentials.
- `MAX_NEW_TOKENS`: Generation cap (default: `160`).

## Local Run
Download the adapter into a fresh local folder first:
```bash
gcloud storage cp -r "gs://jw-ere-dsa508/ere/models/lora-16k/adapter/*" /tmp/lora-16k-adapter/
ADAPTER_SOURCE=/tmp/lora-16k-adapter python space/app.py
```
