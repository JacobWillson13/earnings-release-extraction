# Evaluation metric (DRAFT: freeze and commit before any training run)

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

- **Field accuracy** for revenue and net income: correct if within 0.5% of the label.
- **Field accuracy** for diluted EPS: correct if within $0.01.
- **Field accuracy** for period_end: exact match.
- **Record accuracy** (primary metric): every scored field in the record correct.
- **Valid-JSON rate**: output parses and has every key.

Unparseable output counts as wrong on every field. 95% intervals by bootstrap over test records.

## Systems compared on the same test set

1. Regex and table-parsing baseline
2. Gemma 4 E4B base, same prompt
3. Gemma 4 E4B + LoRA at 1k, 4k and 16k training examples
4. Gemini (reference only; not part of the class comparison)

## Changes after freezing

None yet.
