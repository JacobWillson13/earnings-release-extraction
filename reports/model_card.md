---
language:
- en
license: apache-2.0
library_name: peft
base_model: google/gemma-4-E4B-it
pipeline_tag: text-generation
tags:
- gemma4
- lora
- qlora
- finance
- sec-edgar
- information-extraction
- json
---

# Gemma 4 E4B LoRA — SEC Earnings Release GAAP Extractor (`lora-16k`)

A LoRA adapter for **`google/gemma-4-E4B-it`** (trained via QLoRA on `unsloth/gemma-4-E4B-it`) that extracts the most recent quarter's six GAAP financial fields from SEC Form 8-K (Item 2.02) earnings press releases into strict JSON with amounts resolved to whole USD units.

## Base Model & License

- **Base model:** [`google/gemma-4-E4B-it`](https://huggingface.co/google/gemma-4-E4B-it) (trained starting from Unsloth's mirror [`unsloth/gemma-4-E4B-it`](https://huggingface.co/unsloth/gemma-4-E4B-it)).
- **License:** **Apache 2.0** (per the official [Gemma 4 license](https://ai.google.dev/gemma/docs/gemma_4_license) listed on `google/gemma-4-E4B-it` and `unsloth/gemma-4-E4B-it`). This adapter is released under Apache 2.0 subject to the base model's Apache 2.0 terms.

## Task & Prompt Format

Given a trimmed earnings press release (headline narrative + pipe-delimited financial tables preserving scale-note headers such as `"(in thousands, except per share data)"`), the model returns a single JSON object:

```json
{
  "period_end": "YYYY-MM-DD",
  "fiscal_period": "Q1|Q2|Q3|Q4",
  "currency": "USD",
  "revenue": 1035400000,
  "net_income": 79200000,
  "diluted_eps": 0.53
}
```

Exact prompt template used during training and evaluation (chat template with `enable_thinking=False`):

```text
Extract the most recent quarter's GAAP results from this earnings release. Return only JSON with keys period_end (YYYY-MM-DD), fiscal_period (Q1, Q2, Q3 or Q4), currency, revenue, net_income and diluted_eps. Report amounts in whole units, not thousands or millions. Use null for anything the release does not report.

<release>
{trimmed_release_text}
</release>
```

## Training Data & Splits

- **Source:** Public SEC EDGAR Form 8-K Item 2.02 press releases (exhibit EX-99.1, or 8-K body fallback) paired with ground-truth GAAP values from each company's subsequent Form 10-Q or 10-K XBRL `companyfacts` filing within 120 days.
- **Date range:** `2020-01-02` to `2026-12-03`.
- **Curation funnel (PySpark):** 124,055 raw Item 2.02 8-Ks → **62,679** curated releases across 3,874 non-financial companies (excluding SIC 6000–6999 banks/insurers/REITs, amendments, exact/near duplicates, broken parses, unlabeled filings, unverified values, and over-budget texts).
- **Zero-leakage split (company- and time-grouped):**
  - **Train split:** 53,259 releases across 3,298 companies (`2020-01-02` – `2026-12-03`). `lora-16k` trained on a deterministic seeded subset (`seed = 13`) of 16,000 examples (15,999 kept ≤ 6,144 tokens; 1 dropped as too long), with a fixed 200-example validation block held out after the 16k slice.
  - **Test split:** **1,316** releases across **381** completely unseen companies from the most recent 365 days (`2025-12-04` – `2026-12-03`). Older releases of test companies (8,104 filings) were dropped from both splits. **0** accession overlap and **0** company (`cik`) overlap between train and test.
- **Trimmed input length (Gemma 4 tokenizer):**
  - Train sample (n = 5,000, `seed = 13`): mean 3,067 tokens, median 3,302, p95 4,463, max 6,052.
  - Test (all n = 1,316): mean 3,205 tokens, median 3,418, p95 4,532, max 5,351.

## Training Configuration (`lora-16k`)

- **Method:** QLoRA (4-bit base quantization during training, bf16 compute; verified bit-identical record accuracy in bf16 inference with no `bitsandbytes`).
- **LoRA hyperparameters:** `r = 16`, `lora_alpha = 16`, `lora_dropout = 0`, `bias = "none"`, language attention + MLP modules (vision layers frozen), response-only loss masking.
- **Optimization:** 1 epoch (`1,000` optimizer steps), effective batch size `16` (`batch_size = 2`, `grad_accum = 8`), `lr = 2e-4` (linear schedule, 3% warmup), `adamw_8bit`, `weight_decay = 0.001`, `max_seq = 6144`, `seed = 13`.
- **Training metrics:** 398.5 min on 1× RTX 3090; final `train_loss = 0.0206`, `eval_loss = 0.0127`.

## Evaluation Metric & Results

Evaluated under a metric frozen before training (`METRIC.md`, greedy decoding `do_sample=False`, `max_new_tokens=160`):
- **`period_end`:** exact `YYYY-MM-DD` match.
- **`revenue` & `net_income`:** within ±0.5% of the XBRL label, OR equal to the label rounded at standard press-release print scales (thousands; millions with 0–2 decimals; billions with 1–2 decimals); sign must match.
- **`diluted_eps`:** within ±\$0.01 (not scored for derived Q4 records where XBRL lacks standalone Q4 EPS).
- **Record accuracy (primary metric):** all scored fields simultaneously correct, with valid JSON containing all six keys.

### Test Set Results (n = 1,316, 381 unseen companies)

| System | Record Accuracy | Record-Level 95% CI (2k reps) | Company-Clustered 95% CI (10k reps, 381 CIKs) | Valid JSON | Period End | Revenue | Net Income | Diluted EPS | Fiscal Period |
|---|---:|---|---|---:|---:|---:|---:|---:|---:|
| `regex-v2` (baseline) | 32.7% | [30.2, 35.3] | [28.6, 36.8] | 100.0% | 58.4% | 75.4% | 69.7% | 91.1% | 98.8% |
| `base-e4b` (zero-shot) | 51.7% | [49.2, 54.5] | [48.0, 55.4] | 100.0% | 99.4% | 63.3% | 58.9% | 88.7% | 99.2% |
| `lora-1k` | 89.5% | [87.8, 91.1] | [86.9, 92.0] | 99.8% | 99.8% | 95.7% | 93.1% | 98.9% | 99.8% |
| `lora-4k` | 94.2% | [92.9, 95.4] | [92.2, 96.0] | 100.0% | 99.8% | 97.3% | 97.3% | 99.1% | 99.9% |
| **`lora-16k`** | **94.8%** | **[93.5, 95.9]** | **[92.8, 96.5]** | **100.0%** | **99.8%** | **97.6%** | **97.2%** | **99.5%** | **100.0%** |

**Paired differences (record accuracy):**
- `base-e4b -> lora-16k`: **+43.0 pp** (record CI `[+40.3, +45.7]`; company-clustered CI `[+39.2, +46.9]`)
- `lora-1k -> lora-4k`: **+4.7 pp** (record CI `[+3.3, +6.2]`; company-clustered CI `[+2.8, +6.7]`)
- `lora-4k -> lora-16k`: **+0.5 pp** (record CI `[-0.4, +1.6]`; company-clustered CI `[-0.6, +1.8]`)

**bf16 vs. 4-bit inference parity (first 50 test records, plain `transformers` + `peft`):** `92.0%` vs `92.0%` (`+0.0 pp`, 0 disagreements out of 50; ~3.56 s/record and ~16.2 GiB peak allocated VRAM on an RTX 3090).

## Label-Noise Caveat & Known Limitations

- **Measured label-noise rate (`curated/facts` check):** Cross-checking `curated/releases` against `curated/facts` for the same filing and period shows that although `RevenueFromContractWithCustomerExcludingAssessedTax` is used as the label on ~72% of records (`concept usage, not error rate`: 72.16% train / 71.88% test), it equals consolidated revenue for most filers; only **2.32%** of train records (1,234 / 53,259; 3.21% of ASC 606 labels) and **1.90%** of test records (25 / 1,316; 2.64% of ASC 606 labels) also have a `Revenues` fact differing by >0.5%. Similarly, `ProfitLoss` is selected only when `NetIncomeLoss` is absent (0 / 2,238 train and 0 / 55 test have `NetIncomeLoss`; `ProfitLoss` concept usage is 4.20% train / 4.18% test vs. `NetIncomeLoss` 95.13% / 95.29%), and **1.39%** of train records (740 / 53,259; 33.1% of `ProfitLoss`) and **1.22%** of test records (16 / 1,316; 29.1% of `ProfitLoss`) have a `NetIncomeLossAvailableToCommonStockholdersBasic` fact differing by >0.5%.
- **Error analysis caveat:** Among `lora-16k`'s 69 test failures, scale errors and sign errors are 0/68. A post-hoc manual audit by a single non-blind reviewer estimated 20/69 failures as clear XBRL label/revision discrepancies (error analysis estimate: 96.3%) and 17/69 as `ProfitLoss`-fallback parent-vs-consolidated splits (error analysis estimate: 97.6%), with 3 Q4-absent releases and 29 clear model errors. The frozen **94.8%** score remains the official reported metric.
- **Domain scope & limitations:**
  - Trained exclusively on **USD-reporting, non-financial US SEC filers** (SIC 6000–6999 banks, insurers, and REITs were excluded by design).
  - Assumes the input release reports standalone quarterly GAAP results; full-year-only press releases without Q4 tables may elicit full-year figures or fallback guesses rather than `null`.
  - When a company reports both consolidated `Net income` and `Net income attributable to common stockholders`, the model strongly prefers the attributable-to-common convention learned from `NetIncomeLoss`.
  - Input HTML should be preprocessed into pipe-delimited tables with scale notes preserved (matching `ere.parse_releases`) for best accuracy; very long un-trimmed filings beyond 6,144 tokens are out of training distribution.

## Intended Use & Out-of-Scope Uses

- **Intended use:** Research, educational demonstration, and assisted structured-data extraction of headline quarterly GAAP metrics from US non-financial SEC earnings press releases, with human or XBRL verification.
- **Out-of-scope:** Automated trading, investment advice, regulatory/audit sign-off without human review, financial-sector issuers (banks/insurers/REITs), non-USD / IFRS filings, or non-GAAP metric extraction.

## Quick Usage (`transformers` + `peft`, bf16)

```python
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoProcessor

BASE_MODEL = "unsloth/gemma-4-E4B-it"  # Apache 2.0 (mirror of google/gemma-4-E4B-it)
ADAPTER = "<HF_USERNAME>/<REPO_NAME>"  # or local path to downloaded adapter

processor = AutoProcessor.from_pretrained(ADAPTER)
tokenizer = getattr(processor, "tokenizer", processor)

base = AutoModelForCausalLM.from_pretrained(BASE_MODEL, dtype=torch.bfloat16).to("cuda")
model = PeftModel.from_pretrained(base, ADAPTER).eval()

instruction = (
    "Extract the most recent quarter's GAAP results from this earnings release. "
    "Return only JSON with keys period_end (YYYY-MM-DD), fiscal_period (Q1, Q2, Q3 or Q4), currency, "
    "revenue, net_income and diluted_eps. Report amounts in whole units, not thousands or millions. "
    "Use null for anything the release does not report."
)
prompt = f"{instruction}\n\n<release>\n{trimmed_release_text}\n</release>"
chat = processor.apply_chat_template(
    [{"role": "user", "content": prompt}],
    tokenize=False,
    add_generation_prompt=True,
    enable_thinking=False,
)
enc = tokenizer(chat, return_tensors="pt", add_special_tokens=False).to("cuda")
with torch.inference_mode():
    out = model.generate(**enc, max_new_tokens=160, do_sample=False, pad_token_id=tokenizer.pad_token_id)
print(tokenizer.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True))
```
