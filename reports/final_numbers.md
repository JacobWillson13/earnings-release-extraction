# Final Verified Numbers Reference Sheet

Every figure below is taken directly from the pipeline artifacts in `gs://jw-ere-dsa508/ere`, the executed notebooks (`notebooks/01_land.ipynb`–`06_serve.ipynb`), or the committed evaluation/analysis reports. No numbers are extrapolated.

---

## 1. Raw Landing & Crawl Counts

*Source: [notebooks/01_land.ipynb](notebooks/01_land.ipynb) (reading `raw/*/dt=*/*.zip`, `index/release_index.parquet`, `raw/filings/manifest*.jsonl`, `raw/releases/*.parquet`).*

| Item | Value | Source |
|---|---:|---|
| Bulk `companyfacts.zip` (`dt=2026-12-06`) | 1.43 GB | `gs://jw-ere-dsa508/ere/raw/companyfacts/` |
| Bulk `submissions.zip` (`dt=2026-12-06`) | 1.58 GB | `gs://jw-ere-dsa508/ere/raw/submissions/` |
| Release index total (`2020-01-02` to `2026-12-04`) | **124,055** filings (**6,019** companies) | `index/release_index.parquet` |
| Forms in release index (`8-K` / `8-K/A`) | 123,012 `8-K` / 1,043 `8-K/A` | `index/release_index.parquet` |
| EX-99 exhibit crawl (`manifest.jsonl`) | `ok`: **120,837**; `no_ex99`: **2,175**; `skipped_amendment`: **1,043** | `raw/filings/manifest.jsonl` |
| 8-K body fallback crawl (`manifest_bodies.jsonl`) | `ok_body`: **2,175** | `raw/filings/manifest_bodies.jsonl` |
| Packed raw release Parquet shards | **62** files (**2.04 GB**) | `raw/releases/*.parquet` |

---

## 2. Curation Filter Funnel (`curated/releases` & `curated/removed`)

*Source: `curated/curation_report.json` & `profile/filter_funnel.csv` (`ere-curate` / [notebooks/02_curate.ipynb](notebooks/02_curate.ipynb)). Note: Filter 4 executes before Filter 3 in `src/ere/curate.py` so MinHash LSH skips empty/broken parses.*

| Step | Filter | Removed | Remaining | % of Start |
|---:|---|---:|---:|---:|
| 0 | Start (Item 2.02 8-Ks) | 0 | 124,055 | 100.00% |
| 1 | `1 document available` | 0 | 124,055 | 100.00% |
| 2 | `2 duplicates` (amendments + exact text) | 1,208 | 122,847 | 99.03% |
| 3 | `4 empty or broken` (< 1,500 chars) | 738 | 122,109 | 98.43% |
| 4 | `3 near-duplicates` (MinHash, Jaccard ≥ 0.9 within CIK) | 523 | 121,586 | 98.01% |
| 5 | `5 off-task` (SIC 6000–6999 or no financial table) | 36,065 | 85,521 | 68.94% |
| 6 | `6 no label` (no 10-Q/10-K XBRL within 120d) | 13,176 | 72,345 | 58.32% |
| 7 | `7 value not in text` | 9,644 | 62,701 | 50.54% |
| 8 | `8 over budget` (> 12,000 trimmed chars) | 22 | **62,679** | **50.53%** |

---

## 3. Split Counts & Zero-Leakage Checks

*Source: `splits/split_report.json`, [notebooks/03_split.ipynb](notebooks/03_split.ipynb), `profile/fiscal_period_mix.csv`.*

| Metric | Value | Source |
|---|---:|---|
| Curated releases | **62,679** (**3,874** companies, `2020-01-02`–`2026-12-03`) | `curated/releases` |
| Train split (`splits/train`) | **53,259** (**3,298** companies, `2020-01-02`–`2026-12-03`) | `splits/split_report.json` |
| Test split (`splits/test`, last 365 days) | **1,316** (**381** companies, `2025-12-04`–`2026-12-03`) | `splits/split_report.json` |
| Dropped older releases of test companies | **8,104** | `splits/split_report.json` |
| Test window cutoff (`filing_date >` cutoff) | `2025-12-03` | `splits/split_report.json` |
| Train ∩ Test accession overlap / CIK overlap | **0** / **0** | `notebooks/03_split.ipynb` |
| Train/Test accessions missing from `curated/releases` | **0** / **0** | `notebooks/03_split.ipynb` |
| `SCALE_NOTE` preserved in prompt (test / train) | **1,234 / 1,316 (93.8%)** / **49,891 / 53,259 (93.7%)** | `notebooks/03_split.ipynb` |
| Fiscal period mix (`test`) | Q1: 332 (25.23%), Q2: 339 (25.76%), Q3: 336 (25.53%), Q4: 309 (23.48%) | `profile/fiscal_period_mix.csv` |
| Fiscal period mix (`train`) | Q1: 13,706 (25.73%), Q2: 13,757 (25.83%), Q3: 13,851 (26.01%), Q4: 11,873 (22.29%), FY: 72 (0.14%) | `profile/fiscal_period_mix.csv` |

---

## 4. Data Profile Headline Stats (`profile/*.csv`)

*Source: `gs://jw-ere-dsa508/ere/profile/{text_length_distribution,filings_companies_by_year,sector_mix}.csv` and [notebooks/02_curate.ipynb](notebooks/02_curate.ipynb).*

### Text Length (Trimmed Release Body)
| Split | Chars Mean ± SD | Chars p25 / p50 / p75 / p95 / Max | Gemma 4 BPE Tokens Mean ± SD | Tokens p25 / p50 / p75 / p95 / Max | Sample |
|---|---|---|---|---|---|
| `curated` (62,679) | 7,417.5 ± 2,325.9 | 5,762 / 8,138 / 9,374 / 10,024 / 11,913 | — | — | Not tokenized separately |
| `train` (53,259) | 7,409.7 ± 2,333.1 | 5,756 / 8,135 / 9,371 / 10,020 / 11,913 | 3,066.5 ± 1,080.5 | 2,299 / 3,302 / 3,925 / 4,463 / 6,052 | 5,000-row sample (`seed=13`) |
| `test` (1,316) | 7,671.1 ± 2,175.3 | 6,318 / 8,254 / 9,480 / 10,085 / 11,101 | 3,204.6 ± 1,022.4 | 2,528 / 3,418 / 3,989 / 4,532 / 5,351 | All 1,316 test rows |

### Filings & Distinct Companies per Year (`profile/filings_companies_by_year.csv`)
| Year | Curated Filings (Companies) | Train Filings (Companies) | Test Filings (Companies) |
|---|---:|---:|---:|
| 2020 | 8,505 (2,582) | 7,196 (2,188) | — |
| 2021 | 9,126 (2,830) | 7,748 (2,411) | — |
| 2022 | 9,543 (2,871) | 8,133 (2,445) | — |
| 2023 | 9,318 (2,775) | 7,940 (2,359) | — |
| 2024 | 9,006 (2,665) | 7,670 (2,274) | — |
| 2025 | 8,765 (2,560) | 7,454 (2,179) | 18 (18) |
| 2026 | 8,416 (2,511) | 7,118 (2,130) | 1,298 (381) |

### Sector Mix by SIC Division (`profile/sector_mix.csv`)
| SIC Division | Curated (%) | Train (%) | Test (%) | Test Companies |
|---|---:|---:|---:|---:|
| Manufacturing (2000–3999) | 32,515 (51.88%) | 27,781 (52.16%) | 636 (48.33%) | 187 |
| Services (7000–8999) | 15,550 (24.81%) | 13,121 (24.64%) | 361 (27.43%) | 102 |
| Retail Trade (5200–5999) | 4,486 (7.16%) | 3,921 (7.36%) | 86 (6.53%) | 23 |
| Transport/Comms/Utilities (4000–4999) | 4,124 (6.58%) | 3,475 (6.52%) | 86 (6.53%) | 25 |
| Mining & Oil/Gas (1000–1499) | 2,513 (4.01%) | 2,040 (3.83%) | 64 (4.86%) | 18 |
| Wholesale Trade (5000–5199) | 1,974 (3.15%) | 1,694 (3.18%) | 36 (2.74%) | 10 |
| Construction (1500–1799) | 1,143 (1.82%) | 938 (1.76%) | 31 (2.36%) | 9 |
| Agriculture/Forestry/Fishing (0100–0999) | 369 (0.59%) | 289 (0.54%) | 15 (1.14%) | 6 |
| Public Admin / Other | 5 (0.01%) | 0 (0.00%) | 1 (0.08%) | 1 |

---

## 5. Test Evaluation Results (`n = 1,316`, Frozen Metric `METRIC.md`)

*Sources: `eval/report.json`, `eval/report.md` (record-level 2k-rep bootstrap via `src/ere/scoring.py`), and [notebooks/05_evaluate.ipynb](notebooks/05_evaluate.ipynb) / [reports/error_analysis.md](reports/error_analysis.md) (10k-rep company-clustered bootstrap over 381 CIKs, `seed=0`). Note: `diluted_eps` is scored on `n = 948` non-Q4 test records (`100%` of `1,316` minus `309` derived Q4s and any non-Q4 nulls).*

### All Five Systems: Accuracy, Per-Field Accuracy, and Both 95% CIs
*(For historical context, the v1 regex baseline `regex-v1` scored `20.3%` record accuracy before `SCALE_NOTE` preservation.)*

| System | Record Accuracy | Record 95% CI (2k) | Company-Clustered 95% CI (10k) | Valid JSON | Period End | Revenue | Net Income | Diluted EPS (`n=948`) | Fiscal Period *(unscored)* |
|---|---:|---|---|---:|---:|---:|---:|---:|---:|
| `regex-v2` | 32.7% | [30.2, 35.3] | [28.6, 36.8] | 100.0% | 58.4% | 75.4% | 69.7% | 91.1% | 98.8% |
| `base-e4b` | 51.7% | [49.2, 54.5] | [48.0, 55.4] | 100.0% | 99.4% | 63.3% | 58.9% | 88.7% | 99.2% |
| `lora-1k` | 89.5% | [87.8, 91.1] | [86.9, 92.0] | 99.8% | 99.8% | 95.7% | 93.1% | 98.9% | 99.8% |
| `lora-4k` | 94.2% | [92.9, 95.4] | [92.2, 96.0] | 100.0% | 99.8% | 97.3% | 97.3% | 99.1% | 99.9% |
| **`lora-16k`** | **94.8%** | **[93.5, 95.9]** | **[92.8, 96.5]** | **100.0%** | **99.8%** | **97.6%** | **97.2%** | **99.5%** | **100.0%** |

### All Paired Comparisons
| Comparison | Difference (pp) | Record 95% CI (2k) | Company-Clustered 95% CI (10k) | Only First Right | Only Second Right | Source |
|---|---:|---|---|---:|---:|---|
| `base-e4b -> lora-1k` | +37.8 | [+34.9, +40.6] | [+33.9, +41.8] | 34 | 531 | `eval/report.json` + `05_evaluate.ipynb` |
| `base-e4b -> lora-4k` | +42.5 | [+39.6, +45.2] | [+38.7, +46.3] | 15 | 574 | `eval/report.json` + `05_evaluate.ipynb` |
| `base-e4b -> lora-16k` | **+43.0** | **[+40.3, +45.7]** | **[+39.2, +46.9]** | 15 | 581 | `eval/report.json` + `05_evaluate.ipynb` |
| `lora-1k -> lora-4k` | +4.7 | [+3.3, +6.2] | [+2.8, +6.7] | 16 | 78 | `05_evaluate.ipynb` |
| `lora-4k -> lora-16k` | +0.5 | [-0.4, +1.6] | [-0.6, +1.8] | 18 | 25 | `05_evaluate.ipynb` |
| `base-e4b -> regex-v2` | -19.1 | [-22.6, -15.7] | — | 419 | 168 | `eval/report.json` |

---

## 6. Training Configuration & Runtimes (`models/*/run.json`)

*Source: `gs://jw-ere-dsa508/ere/models/{lora-1k,lora-4k,lora-16k}/run.json` and [notebooks/04_finetune.ipynb](notebooks/04_finetune.ipynb).*

- **Fixed settings across all runs:** base `unsloth/gemma-4-E4B-it`, 4-bit QLoRA (`r = 16`, `alpha = 16`), 1 epoch, `lr = 2e-4` (linear, 3% warmup), `batch_size = 2`, `grad_accum = 8` (effective batch `16`), `max_seq = 6144`, `seed = 13`, held-out validation block `val_n = 200` (`tokens_mean = 3,337.98`, `tokens_max = 4,940`), GPU: 1× RTX 3090 (24 GiB).

| Run | Requested `n` | Kept (`dropped_too_long`) | Prompt+Target Mean / Max Tokens | Steps | Train Time (min) | Final Train Loss | Final Val Loss |
|---|---:|---:|---|---:|---:|---:|---:|
| `lora-1k` | 1,000 | 1,000 (0) | 3,187.3 / 5,346 | 63 | 35.2 | 0.0540 | 0.0254 |
| `lora-4k` | 4,000 | 3,999 (1) | 3,227.4 / 6,219 | 250 | 115.0 | 0.0303 | 0.0150 |
| `lora-16k` | 16,000 | 15,999 (1) | 3,243.3 / 6,219 | 1,000 | 398.5 | 0.0206 | 0.0127 |

---

## 7. Label-Noise Rates & Error Taxonomy (`lora-16k`, 69 Failures)

*Sources: [reports/error_analysis.md](reports/error_analysis.md) and [notebooks/05_evaluate.ipynb](notebooks/05_evaluate.ipynb).*

### Measured Label-Noise Rates (`curated/facts` cross-check)
| Check | Train (n = 53,259) | Test (n = 1,316) |
|---|---:|---:|
| `RevenueFromContractWithCustomerExcludingAssessedTax` label has `Revenues` fact differing > 0.5% | **1,234 (2.32% of train; 3.21% of ASC 606)** | **25 (1.90% of test; 2.64% of ASC 606)** |
| `ProfitLoss` label has `NetIncomeLoss` in same filing/period | 0 / 2,238 (0.00%) | 0 / 55 (0.00%) |
| `ProfitLoss` label has `NetIncomeLossAvailableToCommonStockholdersBasic` differing > 0.5% | **740 (1.39% of train; 33.07% of `ProfitLoss`)** | **16 (1.22% of test; 29.09% of `ProfitLoss`)** |

### Error Taxonomy & Model-vs-Label Audit (`lora-16k`, 69 failed records / 75 field misses)
- **Correct / failed:** 1,247 correct (`94.8%`), **69** failed across **40 / 381** test companies (10 repeat companies account for **34 / 69**).
- **Failures by field:** `valid_json`: **0**, `fiscal_period` (unscored): **0**, `period_end`: **2**, `diluted_eps` (scored): **5**, `revenue`: **31**, `net_income`: **37** (`net_income` only: 31, `revenue` only: 25, `revenue+net_income`: 6, `diluted_eps` only: 5, `period_end` only: 2).
- **Overlap among `lora-16k` failures:** `base-e4b` right on **15**; `lora-4k` right on **18**; both right on **6**; neither right on **42**.
- **68 numeric misses (`revenue` 31 + `net_income` 37):** `scale` (1,000× / 1e6): **0**; `sign`: **0**; `rounding`: **1** (`net_income`); `wrong_column_period`: **6** (`revenue` 2, `net_income` 4); `label_likely_wrong` (clear): **19** (`revenue` 17, `net_income` 2); `other`: **42** (`revenue` 12, `net_income` 30).
- **Record-level audit verdict (n = 69; single non-blind reviewer, post-hoc):**
  - `model_right (label likely wrong — clear)`: **20** (29.0%) → error analysis estimate **96.3%** (1,267 / 1,316)
  - `label_concept_split (ProfitLoss fallback)`: **17** (24.6%) → combined error analysis estimate **97.6%** (1,284 / 1,316)
  - `unextractable_q4_absent (Filter-7 leak)`: **3** (4.3%)
  - `label_right (model wrong)`: **29** (42.0%)
  - *Official frozen metric score remains **94.8%**.*

---

## 8. Serving Parity & Live ZeroGPU Space Latency

*Sources: local RTX 3090 bf16 benchmark (50 records), manual UI screenshots (`reports/figures/space_live_*.png`), and `gradio_client` tests in [notebooks/06_serve.ipynb](notebooks/06_serve.ipynb).*

- **Local bf16 vs. 4-bit parity (first 50 test records, RTX 3090):**
  - Record accuracy: **92.0%** vs. **92.0%** (**+0.0 pp**, **0** disagreements out of 50).
  - Plain `transformers` + `peft` bf16 latency (batch=1): **3.56 s/rec mean** (**3.54 s** median, range `2.99–4.10 s/rec`).
  - Peak bf16 VRAM on RTX 3090: **16.22 GiB allocated / 18.40 GiB reserved**.
- **Live ZeroGPU Space (`gradio_client` to `https://jakewillson-earnings-release-extractor.hf.space`, `notebooks/06_serve.ipynb`):**
  - Call 1 — Skyworks Solutions (`0000004127-26-000005`): `24.44 s` wall (includes ZeroGPU cold start); internal `lora-16k: 6.39 s | base-e4b: 5.28 s` (both `record=True`).
  - Call 2 — John Wiley & Sons (`0000107140-25-000194`): `11.31 s` wall; internal `lora-16k: 5.97 s | base-e4b: 4.77 s` (`lora-16k` `record=True`, `base-e4b` `record=False` — missed `×1,000` scale).
  - Call 3 — Helmerich & Payne (`0000046765-26-000010`): `11.45 s` wall; internal `lora-16k: 5.99 s | base-e4b: 4.88 s` (`lora-16k` `record=False` — consolidated vs. Drilling Services tag; `base-e4b` `record=False` — missed `×1,000` scale).
- **Manual browser live Space UI runs (`reports/figures/space_live_skyworks.png`, `space_live_wiley.png`):**
  - Skyworks: `lora-16k 7.64 s | base-e4b 4.84 s` (both correct).
  - John Wiley: `lora-16k 6.93 s | base-e4b 4.73 s` (`lora-16k` correct, `base-e4b` missed `×1,000` scale).
