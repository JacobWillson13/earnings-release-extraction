# Error Analysis: `lora-16k` on Test Split (n = 1,316)

Under the frozen evaluation metric ([METRIC.md](file:///home/jake/earnings-release-extraction/METRIC.md)), `lora-16k` achieves **94.8% record accuracy** (1,247 / 1,316 correct; **69 failures**) across 381 unseen test companies, up **+43.0 pp** over `base-e4b` (51.7%) and **+62.1 pp** over `regex-v2` (32.7%).

## 1. Failure Counts by Field

Across the **69** failed records, there are **75** individual scored-field misses (6 records miss both `revenue` and `net_income`; 0 miss `valid_json` or unscored `fiscal_period`):

| Field | Failed Records | Field Accuracy | Notes |
|---|---:|---:|---|
| `valid_json` | 0 | 100.0% | Every output parsed cleanly with all 6 required keys |
| `fiscal_period` *(unscored)* | 0 | 100.0% | 1,316 / 1,316 exact match |
| `period_end` | 2 | 99.8% | Both 52/53-week fiscal-calendar guesses (2–5 days off calendar quarter end) |
| `diluted_eps` *(when scored)* | 5 | 99.5% | 3 `null` when printed; 1 `null` when EPS omitted (`label likely wrong`); 1 attributable vs consolidated |
| `revenue` | 31 | 97.6% | 25 revenue-only + 6 paired with `net_income` |
| `net_income` | 37 | 97.2% | 31 net-income-only + 6 paired with `revenue` |
| **Any scored field (`record == False`)** | **69** | **94.8%** | **69 failures concentrated in 40 of 381 test companies** |

**Mutually exclusive failure combinations (n = 69):**
- `net_income` only: **31**
- `revenue` only: **25**
- `revenue + net_income`: **6**
- `diluted_eps` only: **5**
- `period_end` only: **2**

## 2. Supplementary Company-Clustered Bootstrap (Record-Level vs. Clustered 95% CIs)

Because each test company contributes 1–4 quarterly filings, observations within a company are correlated (for example, 10 repeat companies account for 34 of `lora-16k`'s 69 failures). Alongside the frozen record-level bootstrap from `src/ere/scoring.py` (2,000 resamples over 1,316 records, `seed = 0`), we report supplementary **company-clustered bootstrap** 95% CIs resampling the **381 test companies (`cik`)** with replacement (**10,000 resamples**, `seed = 0`, ratio estimator $\sum_{c \in S} \text{correct}_c / \sum_{c \in S} n_c$):

| System | Record Accuracy | Record-Level 95% CI (2k reps) | Company-Clustered 95% CI (10k reps, 381 CIKs) |
|---|---:|---|---|
| `regex-v2` | 32.7% | [30.2%, 35.3%] | [28.6%, 36.8%] |
| `base-e4b` | 51.7% | [49.2%, 54.5%] | [48.0%, 55.4%] |
| `lora-1k` | 89.5% | [87.8%, 91.1%] | [86.9%, 92.0%] |
| `lora-4k` | 94.2% | [92.9%, 95.4%] | [92.2%, 96.0%] |
| `lora-16k` | **94.8%** | **[93.5%, 95.9%]** | **[92.8%, 96.5%]** |

| Paired Comparison | Difference | Record-Level 95% CI | Company-Clustered 95% CI | Only First Right | Only Second Right |
|---|---:|---|---|---:|---:|
| `base-e4b -> lora-1k` | +37.8 pp | [+34.9, +40.6] | [+33.9, +41.8] | 34 | 531 |
| `base-e4b -> lora-4k` | +42.5 pp | [+39.6, +45.2] | [+38.7, +46.3] | 15 | 574 |
| `base-e4b -> lora-16k` | **+43.0 pp** | **[+40.3, +45.7]** | **[+39.2, +46.9]** | 15 | 581 |
| `lora-1k -> lora-4k` | +4.7 pp | [+3.3, +6.2] | [+2.8, +6.7] | 16 | 78 |
| `lora-4k -> lora-16k` | +0.5 pp | [-0.4, +1.6] | [-0.6, +1.8] | 18 | 25 |

Clustering by company widens every interval by roughly 1.3–1.6× without changing any conclusion: fine-tuning gains (`base -> 1k/4k/16k`) and scaling from 1k to 4k (`+4.7 pp`) remain strongly positive under both methods, whereas `4k -> 16k` (`+0.5 pp`) spans zero under both.

## 3. Comparison with `base-e4b` and `lora-4k`

Out of the **69** records that `lora-16k` missed:
- **`base-e4b` got right:** **15** (21.7%)
- **`lora-4k` got right:** **18** (26.1%)
- **Both `base-e4b` and `lora-4k` got right:** **6** (8.7%)
- **Neither `base-e4b` nor `lora-4k` got right:** **42** (60.9%)

## 4. Model vs. Label Judgment (All 69 Failed Records)

Every one of the 69 failures was judged directly from the input release text and the XBRL `revenue_concept` / `net_income_concept` recorded in `curated/releases`:

| Verdict (Record Level, n = 69) | Records | Share of Failures | Summary |
|---|---:|---:|---|
| **Model right (`label likely wrong` — clear)** | **20** | 29.0% | 17 revenue where `labels.py` prioritized `RevenueFromContractWithCustomerExcludingAssessedTax` (segment/component) over consolidated `Revenues`; 1 post-release 10-K audit revision (`Blink Q4`); 1 continuing-ops vs headline GAAP net income (`Madison Air`); 1 omitted EPS where XBRL `0.0` leaked past Filter 7 (`Onar`) |
| **Label concept-fallback split (`ProfitLoss` vs `NetIncomeLoss`)** | **17** | 24.6% | `labels.py` fell back from `NetIncomeLoss` (parent/common, priority 0) to `ProfitLoss` (consolidated incl. NCI, priority 1); model extracted `attributable to common/members/parent`, matching the `NetIncomeLoss` convention used on 95.1% of training data |
| **Unextractable from release (Q4 absent; Filter-7 leak)** | **3** | 4.3% | Full-year-only press releases (`Alumis Q4`, `Lipocine Q4`, `Actelis Q4`) with no Q4 figures; XBRL derived Q4 leaked past Filter 7, and model emitted full-year/fallback values instead of `null` |
| **Label right (`model wrong`)** | **29** | 42.0% | Genuine model extraction or disambiguation errors where the release text supports the XBRL label |
| **Total** | **69** | **100.0%** | |

**Frozen result vs. error analysis estimates:** The official reported result remains **94.8%** (1,247 / 1,316) on the frozen metric. As **error analysis estimates**, excluding the 20 clear `label likely wrong` records corresponds to **96.3%** (1,267 / 1,316), and additionally harmonizing the 17 `ProfitLoss`-fallback NCI concept splits corresponds to **97.6%** (1,284 / 1,316). *Caveat: these error analysis estimates come from a single non-blind reviewer judging failures after inspecting model outputs, and should be treated as diagnostic upper bounds rather than a replacement for the frozen 94.8% score.*

## 5. Classification of Wrong `revenue` and `net_income` Values (n = 68)

Every wrong `revenue` (31) and `net_income` (37) prediction (68 field errors across 62 records) was verified against both the gold label and the prompt text:

| Category | `revenue` (n = 31) | `net_income` (n = 37) | Total (n = 68) | Share |
|---|---:|---:|---:|---:|
| **Scale** (off by 1,000× or 1e6) | 0 | 0 | **0** | 0.0% |
| **Sign error** | 0 | 0 | **0** | 0.0% |
| **Rounding** | 0 | 1 | **1** | 1.5% |
| **Wrong column / period** | 2 | 4 | **6** | 8.8% |
| **Label likely wrong (clear)** | 17 | 2 | **19** | 27.9% |
| **Other** *(detailed below)* | 12 | 30 | **42** | 61.8% |

- **`label likely wrong (clear)` — 19 numeric misses (+ 1 `diluted_eps` = 20 records):**
  - *Revenue (17):* Helmerich & Payne ×4 (`Drilling services`), Paychex ×4 (`Total service revenue`), Sarepta ×3 (`Products, net`), General Motors ×3 (`Automotive`), Oklahoma Gas & Electric ×1 (`Revenues from contracts with customers`), Intuitive Machines ×1 (`Service revenue`), Aligos Therapeutics ×1 (`$0` customer revenue vs `$27.78M` licensing revenue).
  - *Net income (2):* Blink Charging Q4 (release prints `$(32,733)`k verbatim; audited 10-K revised Q4 to `-30,633,000`), Madison Air Solutions (release headlines GAAP `Net income $70.5M` vs continuing-ops attributable `$69.2M`).
- **`other` — `revenue` (12):** 5 model component-vs-`Revenues`-total misses (Icahn ×3, SM Energy, CNX Resources); 1 specialty-lender gross vs net interest (Advanced Flower Capital); 3 pre-revenue biotech `Federal grants` predicted as `0` (Ensysce ×3); 1 Q4 absent from full-year-only release (`pred = 0`, Lipocine Q4); 2 fragmented HTML / wrong bullet (LifeMD share count, FiEE final).
- **`other` — `net_income` (30):** 17 `ProfitLoss`-fallback NCI concept splits (Qnity ×4, Sunoco LP Q1–Q3 ×3, Citius ×3, BridgeBio ×3, Getty Images ×2, Alarm.com, Restaurant Brands Intl LP); 8 `NetIncomeLoss` before-preferred-dividends vs attributable-to-common (CSP ×2, ContextLogic, Grown Rogue, LifeMD, Sunoco LP Q4, BillionToOne, Corcept); 1 consolidated vs HTML-split attributable row (Block); 1 Mexico JV EBITDA table (Petco Q4); 3 Q4-absent / ungrounded fallback (Lipocine Q4, Actelis Q4, Ensysce Q4).

## 6. Measured Label-Noise Rate in Training & Test Data (`curated/facts`)

Cross-checking each labeled record in `curated/releases` against `curated/facts` for the same filing/period (10-Q quarter or 10-K derived Q4):

| Label Concept Check (Same Filing & Period in `curated/facts`) | Train (n = 53,259) | Test (n = 1,316) |
|---|---:|---:|
| `RevenueFromContractWithCustomerExcludingAssessedTax` label used | 38,433 (72.16% concept usage) | 946 (71.88% concept usage) |
| ↳ Also has a `Revenues` fact in the same filing/period | 4,097 (10.66% of ASC 606) | 78 (8.25% of ASC 606) |
| ↳ **`Revenues` differs from label by > 0.5% (measured revenue label-noise rate)** | **1,234 (2.32% of train; 3.21% of ASC 606)** | **25 (1.90% of test; 2.64% of ASC 606)** |
| `ProfitLoss` label used (`NetIncomeLoss` absent in same filing/period) | 2,238 (4.20% concept usage) | 55 (4.18% concept usage) |
| ↳ Also has `NetIncomeLoss` in the same filing/period | 0 (0.00%) | 0 (0.00%) |
| ↳ Also has `NetIncomeLossAvailableToCommonStockholdersBasic` | 1,368 (61.13% of `ProfitLoss`) | 40 (72.73% of `ProfitLoss`) |
| ↳ **`AvailableToCommon` differs from `ProfitLoss` by > 0.5% (measured NCI-split rate)** | **740 (1.39% of train; 33.07% of `ProfitLoss`)** | **16 (1.22% of test; 29.09% of `ProfitLoss`)** |

**Sanity check:** In test, **25** `RevenueFromContractWithCustomerExcludingAssessedTax` records have a `Revenues` fact differing by >0.5% (including 16 of the 17 audited segment-tag `lora-16k` failures; the 17th, Aligos Therapeutics, had no `Revenues` fact). On net income, `ProfitLoss` is only chosen when `NetIncomeLoss` is absent (0 / 2,238 train and 0 / 55 test have `NetIncomeLoss`), and **16 / 55** test `ProfitLoss` records differ from `NetIncomeLossAvailableToCommonStockholdersBasic` by >0.5% (matching 13 of the 17 audited `ProfitLoss` failures; the other 4 are limited partnerships). Overall measured concept-priority noise is ~2.3% (revenue) and ~1.4% (net income NCI fallback) in train, closely matching test (1.9% and 1.2%).

<details>
<summary>Context only — XBRL concept usage, not error rate (curated/releases)</summary>

| Metric | XBRL Concept | Train Count (% usage) | Test Count (% usage) |
|---|---|---:|---:|
| `revenue_concept` | `RevenueFromContractWithCustomerExcludingAssessedTax` | 38,433 (72.16%) | 946 (71.88%) |
| `revenue_concept` | `Revenues` | 10,410 (19.55%) | 269 (20.44%) |
| `revenue_concept` | `RevenueFromContractWithCustomerIncludingAssessedTax` | 4,416 (8.29%) | 101 (7.67%) |
| `net_income_concept` | `NetIncomeLoss` | 50,663 (95.13%) | 1,254 (95.29%) |
| `net_income_concept` | `ProfitLoss` | 2,238 (4.20%) | 55 (4.18%) |
| `net_income_concept` | `NetIncomeLossAvailableToCommonStockholdersBasic` | 358 (0.67%) | 7 (0.53%) |

</details>

## 7. Known Pipeline Limitations (Documented, Not Fixed)

The following pipeline issues were uncovered during post-evaluation error analysis. **They are documented here and intentionally NOT fixed**, because changing label extraction or curation filters would alter the frozen test set and invalidate comparisons under `METRIC.md`:

1. **`src/ere/labels.py` XBRL concept priority:**
   - *Revenue:* `RevenueFromContractWithCustomerExcludingAssessedTax` is ranked ahead of `Revenues`, so multi-stream filers that tag both receive a component/segment label rather than consolidated total revenue (17 test failures).
   - *Net income:* When `NetIncomeLoss` (attributable to parent) is absent, `labels.py` falls back to `ProfitLoss` (consolidated including non-controlling interest), mixing two distinct GAAP definitions under one target field (17 test failures across 55 `ProfitLoss` test records).
2. **Filter 7 (`value_in_text`) leaks in `src/ere/parse_releases.py`:**
   - `value_in_text` short-circuits to `True` whenever `value == 0`, allowing `diluted_eps = 0.0` (or `revenue = 0`) to pass even when the field is never reported in the press release (e.g., Onar Holding).
   - `number_variants` includes 0-decimal millions (e.g., `"2"` for `$1,929,000`), which can match stray single digits or unrelated balance-sheet lines and let full-year-only releases with no Q4 figures slip through (3 test failures: Alumis, Lipocine, Actelis).
3. **Post-release 10-K audit revisions:** Because ground-truth labels come from the subsequent 10-Q/10-K filed up to 120 days after the Item 2.02 8-K press release, any audit adjustment or restatement between the earnings release and the 10-K creates an irreducible label mismatch (e.g., Blink Charging Q4).

## 8. Performance by SIC Sector

| SIC Division | Test n | Correct | Failed | Record Accuracy |
|---|---:|---:|---:|---:|
| Manufacturing (2000–3999) | 636 | 599 | 37 | 94.2% |
| Services (7000–8999) | 361 | 344 | 17 | 95.3% |
| Retail Trade (5200–5999) | 86 | 83 | 3 | 96.5% |
| Transport / Comms / Utilities (4000–4999) | 86 | 85 | 1 | 98.8% |
| Mining & Oil/Gas (1000–1499) | 64 | 56 | 8 | 87.5% |
| Wholesale Trade (5000–5199) | 36 | 35 | 1 | 97.2% |
| Construction (1500–1799) | 31 | 31 | 0 | 100.0% |
| Agriculture / Forestry / Fishing (0100–0999) | 15 | 14 | 1 | 93.3% |
| Public Admin / Other | 1 | 0 | 1 | 0.0% |

## 9. Representative Examples

### Example 1 — `label likely wrong` (Revenue: XBRL segment tag vs consolidated total; 17 of 31 `revenue` failures)
- **Record:** `0000046765-26-000025` — Helmerich & Payne, Inc. (Q2 `2026-03-31`); `base-e4b`: wrong, `lora-4k`: wrong | **Verdict:** Model right (`label likely wrong`)
- **Gold `revenue`:** `906,426,000` (`RevenueFromContractWithCustomerExcludingAssessedTax`) | **Predicted:** `932,362,000`
- **Prompt excerpt:**
  > `H&P announced consolidated revenue of $932 million...`
  > `| Drilling services | $906,426 | ... |` → Total operating revenues row: `| 932,362 | 1,017,026 | ... |`

### Example 2 — `ProfitLoss` concept-fallback split (Net income: consolidated vs attributable to common; 17 `ProfitLoss` + 8 `NetIncomeLoss` failures)
- **Record:** `0002058873-26-000013` — Qnity Electronics, Inc. (Q1 `2026-03-31`); `base-e4b`: right, `lora-4k`: wrong | **Verdict:** Label concept-fallback split (`ProfitLoss`)
- **Gold `net_income`:** `162,000,000` (`ProfitLoss`) | **Predicted:** `151,000,000`
- **Prompt excerpt:**
  > `| Net income | $162 | $199 |`
  > `| Net income available for Qnity common stockholders | $151 | $193 |`

### Example 3 — `wrong column/period` (9-month YTD instead of 3-month Q3)
- **Record:** `0001493152-26-050225` — Blink Charging Co. (Q3 `2026-09-30`); `base-e4b`: wrong, `lora-4k`: wrong | **Verdict:** Label right (`model wrong`)
- **Gold `net_income`:** `-6,701,000` | **Predicted:** `-24,303,000`
- **Prompt excerpt:**
  > `| Three Months Ended | Nine Months Ended |`
  > `| Net Loss | $(6,701) | $(332) | $(24,303) | $(50,652) |`

### Example 4 — `wrong column/period` + `unextractable Q4` (Full-year-only press release)
- **Record:** `0001847367-26-000004` — Alumis Inc. (Q4 `2025-12-31`); `base-e4b`: wrong, `lora-4k`: wrong | **Verdict:** Unextractable Q4 (Filter-7 leak)
- **Gold:** `revenue = 1,929,000`, `net_income = -92,931,000` | **Predicted:** `revenue = 17,389,000`, `net_income = -243,325,000`
- **Prompt excerpt:**
  > `| Year Ended December 31, | 2025 | 2024 |`
  > `| License revenue | $17,389 | $— |` / `| Net loss | $(243,325) | $(294,233) |`

### Example 5 — `rounding` (Prose-only rounded figure outside ±0.5% tolerance)
- **Record:** `0001193125-25-311910` — Gencor Industries Inc (Q4 `2025-09-30`); `base-e4b`: right, `lora-4k`: right | **Verdict:** Label right (`model wrong`)
- **Gold `net_income`:** `1,921,000` | **Predicted:** `1,906,000` (-0.78%)
- **Prompt excerpt:**
  > `Net income for the quarter ended September 30, 2025 was $1.9 million compared to $1.5 million for the quarter ended September 30, 2024.`

### Example 6 — `label likely wrong` (Post-release 10-K audit revision)
- **Record:** `0001493152-26-012950` — Blink Charging Co. (Q4 `2025-12-31`); `base-e4b`: wrong, `lora-4k`: wrong | **Verdict:** Model right (`label likely wrong`)
- **Gold `net_income`:** `-30,633,000` | **Predicted:** `-32,733,000`
- **Prompt excerpt:**
  > `| Three Months Ended | Year Ended |`
  > `| Net Loss | (32,733) | (76,697) | (83,385) | (201,318) |`

### Example 7 — `diluted_eps` & `period_end` edge cases
- **Record A (`diluted_eps`, `label likely wrong`):** `0001477932-26-007191` — Onar Holding Corp (Q3 `2026-09-30`); `base-e4b`: wrong, `lora-4k`: wrong. Release reports only revenue (`$1.06M`) and net loss (`$(1.36)M`) with no EPS; model rightly predicted `diluted_eps: null`, while XBRL `0.0` passed Filter 7 (`value_in_text(0)` always returns `True`).
- **Record B (`period_end`, `model wrong`):** `0001171843-26-001771` — Aebi Schmidt Holding AG (Q4 `2025-12-31`); `base-e4b`: right, `lora-4k`: wrong. Release says `Q4 2025` without a day-of-month; model predicted `2025-12-26` (all financial figures correct).
