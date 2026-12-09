"""Score model outputs against the XBRL labels, exactly as METRIC.md defines.

A prediction is the raw text a system produced. Gold is the `target` JSON from the split.

Fields scored per record:
    period_end    exact match (YYYY-MM-DD)
    revenue       within 0.5% of the label, or equal to the label rounded the way a release
                  prints it (thousands, millions with 0-2 decimals, billions with 1-2 decimals)
    net_income    same rule as revenue; the sign must match (a loss is negative)
    diluted_eps   within $0.01; not scored when the label has none (derived Q4)
Record accuracy (primary) = every scored field correct. fiscal_period is reported, not scored.
Output that does not parse as a JSON object with every key counts as wrong on every field.
"""
from __future__ import annotations

import json
import math
import re
from decimal import Decimal, InvalidOperation

import numpy as np
import pandas as pd

KEYS = ("period_end", "fiscal_period", "currency", "revenue", "net_income", "diluted_eps")
SCORED = ("period_end", "revenue", "net_income", "diluted_eps")
REL_TOL = Decimal("0.005")
EPS_TOL = Decimal("0.01")
# (scale, decimals) a release may print a number at; same family filter 7 accepts.
PRINT_SCALES = [(Decimal(1_000), 0), (Decimal(1_000_000), 0), (Decimal(1_000_000), 1),
                (Decimal(1_000_000), 2), (Decimal(1_000_000_000), 1), (Decimal(1_000_000_000), 2)]

_FENCE = re.compile(r"```(?:json)?", re.IGNORECASE)


def parse_output(text: str | None) -> dict | None:
    """First JSON object in the text (tolerates code fences and stray reasoning), else None."""
    if not text:
        return None
    text = _FENCE.sub("", text)
    start = text.find("{")
    while start != -1:
        depth = 0
        for i in range(start, len(text)):
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
                if depth == 0:
                    try:
                        obj = json.loads(text[start:i + 1])
                    except json.JSONDecodeError:
                        break
                    return obj if isinstance(obj, dict) else None
        start = text.find("{", start + 1)
    return None


def _num(v) -> Decimal | None:
    if v is None or isinstance(v, bool):
        return None
    if isinstance(v, str):
        s = v.strip().replace(",", "").replace("$", "")
        if s.startswith("(") and s.endswith(")"):
            s = "-" + s[1:-1]
        v = s
    try:
        d = Decimal(str(v))
    except (InvalidOperation, ValueError):
        return None
    return d if d.is_finite() else None


def amount_correct(pred, gold) -> bool:
    p, g = _num(pred), _num(gold)
    if p is None or g is None:
        return False
    if g == 0:
        return p == 0
    if abs(p - g) <= REL_TOL * abs(g):
        return True
    for scale, decimals in PRINT_SCALES:
        if abs(g) < scale:
            continue
        q = Decimal(1).scaleb(-decimals)
        if p == (g / scale).quantize(q) * scale:
            return True
    return False


def eps_correct(pred, gold) -> bool:
    p, g = _num(pred), _num(gold)
    return p is not None and g is not None and abs(p - g) <= EPS_TOL + Decimal("1e-9")


def valid(pred: dict | None) -> bool:
    return pred is not None and all(k in pred for k in KEYS)


def score_one(output: str | None, target: str) -> dict:
    gold = json.loads(target)
    pred = parse_output(output)
    ok = valid(pred)
    p = pred if ok else {}
    row = {
        "valid_json": ok,
        "period_end": ok and str(p.get("period_end")) == str(gold["period_end"]),
        "fiscal_period": ok and str(p.get("fiscal_period")).upper() == str(gold["fiscal_period"]),
        "revenue": ok and amount_correct(p.get("revenue"), gold["revenue"]),
        "net_income": ok and amount_correct(p.get("net_income"), gold["net_income"]),
        "eps_scored": gold.get("diluted_eps") is not None,
    }
    row["diluted_eps"] = (ok and eps_correct(p.get("diluted_eps"), gold["diluted_eps"])) if row["eps_scored"] else None
    row["record"] = bool(row["period_end"] and row["revenue"] and row["net_income"]
                         and (row["diluted_eps"] if row["eps_scored"] else True))
    return row


def score_frame(preds: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    """preds: accession_number, output. test: accession_number, target (and any context columns).
    Every test record is scored; a missing prediction counts as invalid output."""
    df = test.merge(preds[["accession_number", "output"]], on="accession_number", how="left")
    scored = pd.DataFrame([score_one(o if isinstance(o, str) else None, t)
                           for o, t in zip(df["output"], df["target"])], index=df.index)
    # Context columns that share a name with a score column (the split's fiscal_period label)
    # are kept as label_<name>, so every score column name is unique.
    context = df.drop(columns=["prompt"], errors="ignore")
    context = context.rename(columns={c: f"label_{c}" for c in context.columns if c in scored.columns})
    return pd.concat([context, scored], axis=1)


def _bootstrap(values: np.ndarray, n_boot: int, seed: int) -> tuple[float, float]:
    if len(values) == 0:
        return (math.nan, math.nan)
    rng = np.random.default_rng(seed)
    means = values[rng.integers(0, len(values), size=(n_boot, len(values)))].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def summarize(scored: pd.DataFrame, n_boot: int = 2000, seed: int = 0) -> dict:
    out = {"n": int(len(scored))}
    for col in ("record", "valid_json", "period_end", "revenue", "net_income", "fiscal_period"):
        v = scored[col].astype(float).to_numpy()
        lo, hi = _bootstrap(v, n_boot, seed)
        out[col] = {"mean": float(v.mean()), "ci95": [lo, hi]}
    eps = scored.loc[scored["eps_scored"], "diluted_eps"].astype(float).to_numpy()
    lo, hi = _bootstrap(eps, n_boot, seed)
    out["diluted_eps"] = {"mean": float(eps.mean()) if len(eps) else math.nan, "ci95": [lo, hi], "n": int(len(eps))}
    return out


def compare(a: pd.DataFrame, b: pd.DataFrame, n_boot: int = 2000, seed: int = 0) -> dict:
    """Paired difference in record accuracy (b minus a) on the same accessions."""
    m = a[["accession_number", "record"]].merge(b[["accession_number", "record"]], on="accession_number",
                                                suffixes=("_a", "_b"))
    d = m["record_b"].astype(float).to_numpy() - m["record_a"].astype(float).to_numpy()
    lo, hi = _bootstrap(d, n_boot, seed)
    return {"n": int(len(d)), "diff": float(d.mean()), "ci95": [lo, hi],
            "b_only_correct": int(((m.record_b) & (~m.record_a)).sum()),
            "a_only_correct": int(((m.record_a) & (~m.record_b)).sum())}


def report_markdown(summaries: dict[str, dict], comparisons: dict[str, dict]) -> str:
    def pct(x):
        return f"{100 * x['mean']:.1f}% [{100 * x['ci95'][0]:.1f}, {100 * x['ci95'][1]:.1f}]"
    lines = ["| System | n | Record accuracy (95% CI) | Valid JSON | Period end | Revenue | Net income | Diluted EPS | Fiscal period |",
             "|---|---|---|---|---|---|---|---|---|"]
    for name, s in summaries.items():
        lines.append(f"| {name} | {s['n']:,} | {pct(s['record'])} | {100 * s['valid_json']['mean']:.1f}% | "
                     f"{100 * s['period_end']['mean']:.1f}% | {100 * s['revenue']['mean']:.1f}% | "
                     f"{100 * s['net_income']['mean']:.1f}% | {100 * s['diluted_eps']['mean']:.1f}% | "
                     f"{100 * s['fiscal_period']['mean']:.1f}% |")
    if comparisons:
        lines += ["", "| Comparison (paired, record accuracy) | Difference (95% CI) | Only first correct | Only second correct |",
                  "|---|---|---|---|"]
        for name, c in comparisons.items():
            lines.append(f"| {name} | {100 * c['diff']:+.1f} pp [{100 * c['ci95'][0]:+.1f}, {100 * c['ci95'][1]:+.1f}] | "
                         f"{c['a_only_correct']} | {c['b_only_correct']} |")
    return "\n".join(lines) + "\n"
