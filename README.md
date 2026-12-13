# Earnings Release GAAP Extractor (`earnings-release-extraction`)

This project fine-tunes Gemma 4 E4B with QLoRA to extract six structured GAAP fields (`period_end`, `fiscal_period`, `currency`, `revenue`, `net_income`, `diluted_eps`) in whole USD units from SEC Form 8-K (Item 2.02) earnings press releases, verified against ground-truth values filed later in each company's Form 10-Q or 10-K XBRL `companyfacts`. Using a PySpark curation pipeline over 124,055 SEC filings (2020–2026) and a company- and time-grouped split with zero company overlap, QLoRA fine-tuning raises test-set record accuracy on 1,316 unseen releases (381 companies) from **51.7%** (base Gemma 4 E4B) and **32.7%** (regex baseline) to **94.8%**, eliminating scale-multiplier errors and serving the resulting adapter live on Hugging Face ZeroGPU. *(DSA 508 Project 2 — Big Data Platforms and Analytics, SUNY Polytechnic Institute.)*

## Key Links

- **Live Demo (ZeroGPU Space):** https://huggingface.co/spaces/Jakewillson/earnings-release-extractor ([direct app URL](https://jakewillson-earnings-release-extractor.hf.space))
- **Fine-Tuned LoRA Adapter (`lora-16k`):** https://huggingface.co/Jakewillson/ere-gemma4-e4b-lora16k ([model card](reports/model_card.md))
- **Public Data & Artifacts Bucket (GCS, public-read):** `gs://jw-ere-dsa508/ere` — e.g. [evaluation report (`eval/report.md`)](https://storage.googleapis.com/jw-ere-dsa508/ere/eval/report.md), [curation report (`curated/curation_report.md`)](https://storage.googleapis.com/jw-ere-dsa508/ere/curated/curation_report.md), and [adapter config (`models/lora-16k/adapter/adapter_config.json`)](https://storage.googleapis.com/jw-ere-dsa508/ere/models/lora-16k/adapter/adapter_config.json).


**Live demo:** on a release printed in thousands, the base model drops the scale and the adapter gets it right.

![Live Space on the Wiley release](reports/figures/space_live_wiley.png)

## Test Set Results (`n = 1,316`, 381 Unseen Companies)

Evaluated under the frozen metric in [METRIC.md](METRIC.md) (greedy decoding, `do_sample=False`). Record-level 95% CIs use 2,000 resamples over records (`src/ere/scoring.py`); supplementary company-clustered 95% CIs resample the 381 test companies (`cik`) with replacement across 10,000 resamples (`seed=0`).

| System | Record Accuracy | Record 95% CI (2k) | Company-Clustered 95% CI (10k) | Valid JSON | Period End | Revenue | Net Income | Diluted EPS | Fiscal Period |
|---|---:|---|---|---:|---:|---:|---:|---:|---:|
| `regex-v2` (baseline) | 32.7% | [30.2, 35.3] | [28.6, 36.8] | 100.0% | 58.4% | 75.4% | 69.7% | 91.1% | 98.8% |
| `base-e4b` (zero-shot) | 51.7% | [49.2, 54.5] | [48.0, 55.4] | 100.0% | 99.4% | 63.3% | 58.9% | 88.7% | 99.2% |
| `lora-1k` | 89.5% | [87.8, 91.1] | [86.9, 92.0] | 99.8% | 99.8% | 95.7% | 93.1% | 98.9% | 99.8% |
| `lora-4k` | 94.2% | [92.9, 95.4] | [92.2, 96.0] | 100.0% | 99.8% | 97.3% | 97.3% | 99.1% | 99.9% |
| **`lora-16k`** | **94.8%** | **[93.5, 95.9]** | **[92.8, 96.5]** | **100.0%** | **99.8%** | **97.6%** | **97.2%** | **99.5%** | **100.0%** |

- **Primary paired gain (`base-e4b -> lora-16k`):** **+43.0 pp** (record 95% CI `[+40.3, +45.7]`; company-clustered `[+39.2, +46.9]`).


![Record accuracy by system with 95% intervals](reports/figures/eval_learning_curve.png)

## Pipeline Overview

| Step | What Happens | Command (`RUNBOOK.md`) | Notebook |
|---|---|---|---|
| **1. Land** | Download SEC bulk `submissions.zip` & `companyfacts.zip`, build Item 2.02 index (`2020-01-02`–`2026-12-03`), crawl EX-99.1 / 8-K bodies, pack raw shards | `uv run ere-land-bulk`<br>`uv run ere-release-index`<br>`uv run ere-crawl`<br>`uv run ere-pack-raw` | [01_land.ipynb](notebooks/DSA508_Project2_Notebook.ipynb) |
| **2. Curate** | PySpark: flatten XBRL facts (`ere-flatten-facts`), parse & trim HTML tables with scale notes, apply 8 filters (`124,055` → `62,679`), profile splits | `uv run --extra spark ere-flatten-facts`<br>`uv run ere-curate` | [02_curate.ipynb](notebooks/DSA508_Project2_Notebook.ipynb) |
| **3. Split** | Deterministic company (`cik`) + last-365-days split (`53,259` train / `1,316` test; `8,104` older test-company filings dropped; 0 leakage) | `uv run ere-split` | [03_split.ipynb](notebooks/DSA508_Project2_Notebook.ipynb) |
| **4. Fine-tune** | Unsloth QLoRA (`r=16`, `lr=2e-4`, `max_seq=6144`, 1 epoch) on Gemma 4 E4B at nested 1k / 4k / 16k slices | `ere-train --n 16000 --name lora-16k` | [04_finetune.ipynb](notebooks/DSA508_Project2_Notebook.ipynb) |
| **5. Evaluate** | Greedy inference on test split, frozen `METRIC.md` scorer, company-clustered bootstrap, error taxonomy, label-noise audit | `ere-eval predict --system hf --name lora-16k --adapter <local_dir>`<br>`ere-eval score base-e4b lora-1k lora-4k lora-16k regex-v2` | [05_evaluate.ipynb](notebooks/DSA508_Project2_Notebook.ipynb) |
| **6. Serve** | Gradio 6.33.0 app (`space/app.py`) in bf16 (no `bitsandbytes`) on HF ZeroGPU, loading `lora-16k` anonymously from GCS | `ADAPTER_SOURCE=<local_dir> python space/app.py` | [06_serve.ipynb](notebooks/DSA508_Project2_Notebook.ipynb) |


![Records removed by each curation filter](reports/figures/filter_funnel.png)

![Training and validation loss for the 1k, 4k and 16k adapters](reports/figures/training_loss_curves.png)

## Notebooks & Reports

- [notebooks/DSA508_Project2_Notebook.ipynb](notebooks/DSA508_Project2_Notebook.ipynb) — Raw SEC archive sizes, release index counts, exhibit/body crawl manifests, packed Parquet shards.
- [notebooks/DSA508_Project2_Notebook.ipynb](notebooks/DSA508_Project2_Notebook.ipynb) — XBRL fact flattening, 8-filter curation funnel, PySpark profile tables & figures.
- [notebooks/DSA508_Project2_Notebook.ipynb](notebooks/DSA508_Project2_Notebook.ipynb) — Zero-leakage assertions, `SCALE_NOTE` coverage, train vs. test sector/period checks.
- [notebooks/DSA508_Project2_Notebook.ipynb](notebooks/DSA508_Project2_Notebook.ipynb) — QLoRA hyperparameters, token length stats, train/validation loss curves across 1k/4k/16k.
- [notebooks/DSA508_Project2_Notebook.ipynb](notebooks/DSA508_Project2_Notebook.ipynb) — Frozen test metrics, company-clustered CIs, 69-record error analysis, measured XBRL label noise.
- [notebooks/DSA508_Project2_Notebook.ipynb](notebooks/DSA508_Project2_Notebook.ipynb) — bf16 vs. 4-bit parity check, live ZeroGPU `gradio_client` tests & screenshots.
- [reports/error_analysis.md](reports/error_analysis.md) — Detailed breakdown of all 69 `lora-16k` failures, model-vs-label audit, and pipeline limitations.
- [reports/model_card.md](reports/model_card.md) — Model card for `Jakewillson/ere-gemma4-e4b-lora16k`.
- [reports/final_numbers.md](reports/final_numbers.md) — Single reference sheet of verified project metrics with exact source files/commands.

## Known Limitations

See [reports/error_analysis.md](reports/error_analysis.md) for full counts and examples:
- **XBRL concept-priority noise (documented, not fixed so the frozen test set stays unchanged):** `src/ere/labels.py` prioritizes `RevenueFromContractWithCustomerExcludingAssessedTax` ahead of `Revenues` (measured noise vs. differing `Revenues` fact: 2.32% of train, 1.90% / 25 records of test — matching 16 of 17 audited segment-tag misses) and falls back from `NetIncomeLoss` to `ProfitLoss` when `NetIncomeLoss` is absent (1.39% of train / 1.22% of test differing from `NetIncomeLossAvailableToCommonStockholdersBasic`).
- **Filter 7 leaks & post-release 10-K revisions:** `value_in_text(0)` always returns `True`, and single-digit million rounding can match unrelated digits in full-year-only releases (3 test records); post-release 10-K audit adjustments also create irreducible label discrepancies.
- **Scope:** Trained on USD-reporting, non-financial US SEC filers only (SIC 6000–6999 banks, insurers, and REITs excluded).

## Reproduction Notes & Traps

- **Environments:** Main data/evaluation pipeline uses `.venv` (`uv sync --extra spark --extra dev --extra notebooks`); GPU training and local Space serving use a separate `~/ere-train` venv (`uv pip install unsloth && uv pip install -e .`). Run `uv run pytest -q` (37 tests) to verify code and `space/ere_min/` sync.
- **`--work-dir` cache trap:** `ere.spark_utils.read_parquet(..., work_dir)` stages remote GCS Parquet into `<work_dir>/stage-<hash>` and **silently reuses that local folder if it already exists**, even after bucket data changes. **Do not pass `--work-dir` to `ere-curate` or `ere-split`** (let them default to a fresh `tempfile.mkdtemp()`).
- **`infer.py` remote adapter cache trap:** `ere.infer.local_adapter` downloads `gs://.../adapter` into `/tmp/ere-adapters/<last folder name>`, which collides on `/tmp/ere-adapters/adapter` across runs (`lora-1k`, `lora-4k`, `lora-16k`). Download each adapter into its own fresh local folder with `gcloud storage cp` and pass the local path to `--adapter`.
- **SEC fair-access policy:** Raw filings are public-domain SEC EDGAR data (`SEC_USER_AGENT` declared in `.env`, capped below 10 req/s via `SEC_MAX_RPS=8`). XBRL values are filer-provided and not guaranteed by the SEC.

See [RUNBOOK.md](RUNBOOK.md) for full step-by-step commands.
