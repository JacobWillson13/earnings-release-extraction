"""Regex and table-parsing baseline: the non-ML system the fine-tuned model has to beat.

It reads the same trimmed text the model sees (the part of the prompt inside <release>).
Rules, in plain terms:
    scale        first "in thousands" / "in millions" / "in billions" note in the text, else whole units
    revenue      first table row labeled total revenue, revenue(s), net sales or sales; first number
    net_income   first row labeled net income / net loss / net earnings (not per-share, not margin)
    diluted_eps  first row whose label contains "diluted" and whose first number has a decimal
    period_end   first "quarter / three months / 13 weeks ended <Month> <day>, <year>"
    fiscal_period first "first|second|third|fourth quarter" or "Q1-Q4"
"""
from __future__ import annotations

import json
import re
from datetime import datetime
from decimal import Decimal, InvalidOperation

MONTHS = ("January|February|March|April|May|June|July|August|September|October|November|December|"
          "Jan\\.?|Feb\\.?|Mar\\.?|Apr\\.?|Jun\\.?|Jul\\.?|Aug\\.?|Sept?\\.?|Oct\\.?|Nov\\.?|Dec\\.?")
PERIOD_RE = re.compile(
    r"(?:quarter|three months|3 months|thirteen weeks|13 weeks|fourteen weeks|14 weeks|twelve weeks|12 weeks)"
    rf"\s+ended\s+({MONTHS})\s+(\d{{1,2}}),?\s+(\d{{4}})", re.IGNORECASE)
QUARTER_RE = re.compile(r"\b(first|second|third|fourth)[- ]quarter\b|\bQ([1-4])\b", re.IGNORECASE)
SCALE_RE = re.compile(r"in (thousands|millions|billions)|\((000s|000's|\$000)\)", re.IGNORECASE)
RELEASE_RE = re.compile(r"<release>\n?(.*?)\n?</release>", re.DOTALL)

REVENUE_LABELS = [re.compile(p) for p in (
    r"^total (net )?revenues?\b", r"^(net )?revenues?(, net)?\b", r"^total net sales\b",
    r"^net sales\b", r"^total sales\b", r"^sales\b")]
NET_INCOME_LABEL = re.compile(r"^net \(?(income|loss|earnings)")
NET_INCOME_EXCLUDE = re.compile(r"per (common |diluted |basic )?share|margin|%|noncontrolling|non-controlling|"
                                r"adjusted|non-gaap|from continuing|per unit")
ORDINAL = {"first": "Q1", "second": "Q2", "third": "Q3", "fourth": "Q4"}


def release_text(prompt: str) -> str:
    m = RELEASE_RE.search(prompt)
    return m.group(1) if m else prompt


def parse_number(cell: str) -> Decimal | None:
    s = cell.strip()
    if not s or "%" in s:
        return None
    neg = "(" in s and ")" in s
    s = re.sub(r"[$,()\s]", "", s)
    if s.startswith("-") or s.startswith("−"):
        neg, s = True, s[1:]
    if not re.fullmatch(r"\d+(\.\d+)?", s):
        return None
    try:
        v = Decimal(s)
    except InvalidOperation:
        return None
    return -v if neg else v


def _rows(text: str):
    """Yield (label, numbers, cells, header) for table rows that hold numbers. header is the
    most recent number-free row label in the same table (e.g. "Diluted earnings per share:")."""
    header = ""
    for line in text.splitlines():
        if not line.startswith("|"):
            header = ""
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        label = re.sub(r"\s+", " ", cells[0]).lower().strip(" :")
        nums = [n for n in (parse_number(c) for c in cells[1:]) if n is not None]
        if nums and len(cells) >= 2:
            yield label, nums, cells[1:], header
        elif label:
            header = label


def scale_of(text: str) -> Decimal:
    m = SCALE_RE.search(text)
    if not m:
        return Decimal(1)
    word = (m.group(1) or "thousands").lower()
    return {"thousands": Decimal(1_000), "millions": Decimal(1_000_000), "billions": Decimal(1_000_000_000)}[word]


def _period(text: str) -> str | None:
    m = PERIOD_RE.search(text)
    if not m:
        return None
    month = m.group(1).rstrip(".")[:3].title()
    try:
        return datetime.strptime(f"{month} {m.group(2)} {m.group(3)}", "%b %d %Y").date().isoformat()
    except ValueError:
        return None


def _fiscal(text: str) -> str | None:
    m = QUARTER_RE.search(text)
    if not m:
        return None
    return ORDINAL[m.group(1).lower()] if m.group(1) else f"Q{m.group(2)}"


def extract(prompt_or_text: str) -> dict:
    text = release_text(prompt_or_text)
    scale = scale_of(text)
    rows = list(_rows(text))
    revenue = net_income = eps = None
    for pattern in REVENUE_LABELS:
        hit = next((nums[0] for label, nums, _, _ in rows if pattern.search(label)), None)
        if hit is not None:
            revenue = hit * scale
            break
    hit = next((nums[0] for label, nums, _, _ in rows
                if NET_INCOME_LABEL.search(label) and not NET_INCOME_EXCLUDE.search(label)), None)
    if hit is not None:
        net_income = hit * scale
    for label, nums, cells, header in rows:
        context = f"{header} {label}"
        if "diluted" not in label or "weighted" in context or re.search(r"\bshares\b", context):
            continue
        first = next((c for c in cells if parse_number(c) is not None), "")
        if "." in first and abs(nums[0]) < 1000:
            eps = nums[0]
            break
    return {
        "period_end": _period(text),
        "fiscal_period": _fiscal(text),
        "currency": "USD",
        "revenue": int(revenue) if revenue is not None else None,
        "net_income": int(net_income) if net_income is not None else None,
        "diluted_eps": float(eps) if eps is not None else None,
    }


def predict(prompt: str) -> str:
    return json.dumps(extract(prompt))
