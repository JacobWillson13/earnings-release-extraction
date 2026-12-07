# Evaluation metric (FROZEN 2026-12-07, before any training run)

Defined before training, per the assignment. Changes after the first training run must be
listed below with a reason.

## Output the model must produce

```json
{"period_end": "YYYY-MM-DD", "fiscal_period": "Q1|Q2|Q3|Q4", "currency": "USD",
 "revenue": 0, "net_income": 0, "diluted_eps": 0.0}
```

Amounts in whole currency units (the model resolves "in millions" headers). GAAP figures only.

## Labels

From the same company's next 10-Q or 10-K filed within 120 days whose period ends before the
8-K date: first-reported 3-month values from SEC company facts. Q4 revenue and net income are
derived as annual minus the first three quarters. Diluted EPS is not scored for derived Q4.

## Scores

Implemented in `src/ere/scoring.py`; every rule below has a unit test in `tests/test_scoring.py`.

- **Revenue and net income**: correct if within 0.5% of the label, or equal to the label
  rounded the way a release prints it (thousands; millions with 0, 1 or 2 decimals; billions
  with 1 or 2 decimals). The second rule exists because a release that says "$12 million" cannot
  yield the label's exact 12,412,000; it is the same set of scales filter 7 accepts. The sign
  must match (a net loss is negative).
- **Diluted EPS**: correct if within $0.01. Not scored when the label has none (derived Q4).
- **period_end**: exact match.
- **Record accuracy (primary metric)**: period_end, revenue, net income and (when scored)
  diluted EPS all correct.
- **Valid-JSON rate**: output contains a JSON object with all six keys.
- **fiscal_period** accuracy is reported but not part of the record score.

Output that does not parse, or is missing a key, counts as wrong on every field. A test record
with no prediction counts as wrong. Decoding is greedy (temperature 0) for every model.

95% intervals: bootstrap over test records (2,000 resamples). Systems are compared with a
paired bootstrap of the difference in record accuracy on the same records.

## Systems compared on the same test set

1. Regex and table-parsing baseline
2. Gemma 4 E4B base (4-bit, same quantization as training), same prompt
3. Gemma 4 E4B + LoRA at 1k, 4k and 16k training examples
4. Gemini (reference only; not part of the class comparison)

## Changes after freezing

None yet.
