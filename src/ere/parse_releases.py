"""Turn an earnings-release HTML exhibit into compact text the model can read.

1. html_to_text: tables become pipe-delimited rows; EDGAR's split cells ("$" | "1,234" | ")")
   are merged so each number is one token.
2. trim_release: keep the headline narrative plus only the tables that mention revenue,
   net income or per-share results, up to a character budget. This cuts a typical release
   from tens of thousands of characters to a few thousand. Each kept table carries the
   scale note that applies to it ("(in thousands, except per share data)"), which often sits
   on its own line above the table rather than inside it.
3. value_in_text: does a labeled number appear in the text at any common reporting scale?
   Used by filter 7 so the model is never trained to extract a number that isn't there.
"""
from __future__ import annotations

import re
import warnings
from decimal import Decimal

from bs4 import BeautifulSoup, NavigableString, XMLParsedAsHTMLWarning

# Some releases are XHTML; lxml's HTML parser handles them fine, so the warning is just noise.
warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)

# Releases above this size are almost always embedded images or whole-filing dumps. Parsing one
# with lxml can take many times its size in memory, so they count as broken (filter 4).
MAX_RAW_BYTES = 5_000_000

KEYWORDS = re.compile(
    r"revenue|net sales|total sales|sales revenue|net income|net loss|net earnings|"
    r"per share|diluted|earnings \(loss\)", re.IGNORECASE)
HEADLINE_CHARS = 1500
# A line that states the unit of the numbers below it. Searched in short lines only, so a
# sentence that happens to contain "in millions" is not mistaken for a table caption.
SCALE_NOTE = re.compile(r"in\s+thousands|in\s+millions|in\s+billions|\(\s*thousands|\(\s*millions|"
                        r"\$\s*000|\b000'?s\b|\(000\)", re.IGNORECASE)
SCALE_NOTE_MAX_CHARS = 200
DEFAULT_BUDGET_CHARS = 10_000          # about 2,500 tokens
_WS = re.compile(r"[ \t   ]+")


def _cell_text(td) -> str:
    return _WS.sub(" ", td.get_text(" ", strip=True)).strip()


def _merge_cells(cells: list[str]) -> list[str]:
    """Join EDGAR's split currency/sign cells: ["$", "1,234", ")"] -> ["$1,234)"]."""
    out: list[str] = []
    for c in cells:
        if not c:
            continue
        if out and (out[-1] in ("$", "(", "$(", "($") or c in (")", "%", ")%", "%)")):
            out[-1] = out[-1] + c
        else:
            out.append(c)
    return out


def html_to_text(raw: bytes | str) -> str:
    if len(raw) > MAX_RAW_BYTES:
        return ""
    soup = BeautifulSoup(raw, "lxml")
    for tag in soup(["script", "style", "head"]):
        tag.decompose()
    for table in soup.find_all("table"):
        lines = []
        for tr in table.find_all("tr"):
            cells = _merge_cells([_cell_text(td) for td in tr.find_all(["td", "th"])])
            if cells:
                lines.append("| " + " | ".join(cells) + " |")
        table.replace_with(NavigableString("\n" + "\n".join(lines) + "\n") if lines else "")
    text = soup.get_text("\n")
    lines = [_WS.sub(" ", ln).strip() for ln in text.splitlines()]
    out, blank = [], False
    for ln in lines:
        if ln:
            out.append(ln)
            blank = False
        elif not blank:
            out.append("")
            blank = True
    return "\n".join(out).strip()


def _blocks(text: str) -> list[tuple[str, str]]:
    """Split text into ("prose"|"table", content) blocks in document order."""
    blocks: list[tuple[str, list[str]]] = []
    for ln in text.splitlines():
        kind = "table" if ln.startswith("|") else "prose"
        if blocks and blocks[-1][0] == kind:
            blocks[-1][1].append(ln)
        else:
            blocks.append((kind, [ln]))
    return [(k, "\n".join(v)) for k, v in blocks]


def trim_release(text: str, budget_chars: int = DEFAULT_BUDGET_CHARS) -> tuple[str, int]:
    """Headline prose plus financial tables, within budget. Returns (trimmed, tables_kept)."""
    blocks = _blocks(text)
    prose = "\n".join(c for k, c in blocks if k == "prose")
    headline = prose[:HEADLINE_CHARS]
    parts, used, kept = [headline], len(headline), 0
    last_note = None                    # most recent scale-note line seen so far in the release
    for kind, content in blocks:
        notes = [ln.strip() for ln in content.splitlines()
                 if len(ln) <= SCALE_NOTE_MAX_CHARS and SCALE_NOTE.search(ln)]
        if kind == "prose" or not KEYWORDS.search(content):
            last_note = notes[-1] if notes else last_note
            continue
        # The budget counts table text only, so adding a note never pushes a table out:
        # the same tables are kept as without notes, and the note lines come on top.
        table_chars = len(content)
        if notes:
            last_note = notes[-1]           # the table states its own scale; nothing to add
        elif last_note:
            content = f"{last_note}\n{content}"
        if used + table_chars > budget_chars and kept > 0:
            break
        parts.append(content)
        used += table_chars + 2
        kept += 1
    return "\n\n".join(parts).strip(), kept


def number_variants(value, kind: str) -> list[str]:
    """Strings a release might print for value. kind is 'amount' or 'eps'."""
    v = abs(Decimal(str(value)))
    if kind == "eps":
        variants = {f"{v:.2f}"}
        if v != v.quantize(Decimal("0.01")):
            variants.add(f"{v:.3f}")
        return sorted(variants)
    variants = {f"{v:,.0f}"}                                   # whole dollars
    for scale, decimals in ((Decimal(1_000), (0,)), (Decimal(1_000_000), (0, 1, 2))):
        x = v / scale
        if x >= 1:
            variants.update(f"{x:,.{d}f}" for d in decimals)
    return sorted(variants)


def _found(variant: str, text: str) -> bool:
    return re.search(r"(?<![\d.,])" + re.escape(variant) + r"(?![\d]|,\d|\.\d)", text) is not None


def value_in_text(value, text: str, kind: str = "amount") -> bool:
    if value is None:
        return True
    if Decimal(str(value)) == 0:
        return True
    if any(_found(s, text) for s in number_variants(value, kind)):
        return True
    if kind == "amount":                                       # "$2.5 billion" style headlines
        b = abs(Decimal(str(value))) / Decimal(1_000_000_000)
        if b >= 1:
            for d in (1, 2):
                if re.search(re.escape(f"{b:.{d}f}") + r"\s*billion", text, re.IGNORECASE):
                    return True
    return False
