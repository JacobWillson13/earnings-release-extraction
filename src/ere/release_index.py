"""Step 1 (Land): build the index of earnings releases from submissions.zip.

Keeps every 8-K and 8-K/A that lists Item 2.02 (Results of Operations and Financial
Condition) filed on or after START_DATE. Amendments stay in the index, flagged, so the
curation step can count them when it drops them (filter 2).

Usage:
    uv run ere-release-index                         # newest submissions.zip under DATA_ROOT
    uv run ere-release-index --zip /path/submissions.zip
"""
from __future__ import annotations

import argparse
import logging
import os
import re
import tempfile
import time
import zipfile
from typing import Iterator

import fsspec
import orjson
import pandas as pd

from . import storage
from .config import load_settings

MAIN_RE = re.compile(r"CIK(\d{10})\.json$")
EXTRA_RE = re.compile(r"CIK(\d{10})-submissions-\d+\.json$")
FORMS = {"8-K", "8-K/A"}
EARNINGS_ITEM = "2.02"

COLUMNS = [
    "cik", "name", "sic", "sic_description", "tickers", "exchanges", "fiscal_year_end",
    "entity_type", "accession_number", "form", "is_amendment", "filing_date", "report_date",
    "acceptance_datetime", "items", "primary_document",
]


def _company_meta(doc: dict) -> dict:
    return {
        "name": doc.get("name"),
        "sic": doc.get("sic") or None,
        "sic_description": doc.get("sicDescription") or None,
        "tickers": ",".join(doc.get("tickers") or []) or None,
        "exchanges": ",".join(x for x in (doc.get("exchanges") or []) if x) or None,
        "fiscal_year_end": doc.get("fiscalYearEnd") or None,
        "entity_type": doc.get("entityType") or None,
    }


def _filings_from_arrays(cik: str, arr: dict, start_date: str) -> Iterator[dict]:
    forms = arr.get("form") or []
    n = len(forms)

    def col(key):
        values = arr.get(key)
        return values if values is not None and len(values) == n else [None] * n

    acc, fdate, rdate = col("accessionNumber"), col("filingDate"), col("reportDate")
    accepted, items, primary = col("acceptanceDateTime"), col("items"), col("primaryDocument")
    for i in range(n):
        form = forms[i]
        if form not in FORMS:
            continue
        if not fdate[i] or fdate[i] < start_date:
            continue
        item_list = [x.strip() for x in (items[i] or "").split(",") if x.strip()]
        if EARNINGS_ITEM not in item_list:
            continue
        yield {
            "cik": cik,
            "accession_number": acc[i],
            "form": form,
            "is_amendment": form.endswith("/A"),
            "filing_date": fdate[i],
            "report_date": rdate[i] or None,
            "acceptance_datetime": accepted[i],
            "items": ",".join(item_list),
            "primary_document": primary[i],
        }


def build_index(zip_path: str, start_date: str, progress_every: int = 50_000) -> pd.DataFrame:
    rows: list[dict] = []
    meta: dict[str, dict] = {}
    need_meta: set[str] = set()
    t0 = time.time()
    with zipfile.ZipFile(zip_path) as zf:
        names = zf.namelist()
        for i, name in enumerate(names, 1):
            if i % progress_every == 0:
                logging.info("scanned %d/%d files, %d releases so far (%.0fs)",
                             i, len(names), len(rows), time.time() - t0)
            m_main, m_extra = MAIN_RE.search(name), EXTRA_RE.search(name)
            if not (m_main or m_extra):
                continue
            raw = zf.read(name)
            if b'"8-K' not in raw:        # cheap skip: most filers never file an 8-K
                continue
            doc = orjson.loads(raw)
            if m_main:
                cik = m_main.group(1)
                meta[cik] = _company_meta(doc)
                arrays = (doc.get("filings") or {}).get("recent") or {}
            else:
                cik = m_extra.group(1)
                arrays = doc
            found = list(_filings_from_arrays(cik, arrays, start_date))
            if found:
                rows.extend(found)
                need_meta.add(cik)

        # Companies whose only matching filings sit in overflow files may lack metadata
        # (their main file was skipped by the byte check). Read those main files now.
        for cik in need_meta - set(meta):
            name = f"CIK{cik}.json"
            if name in zf.NameToInfo:
                meta[cik] = _company_meta(orjson.loads(zf.read(name)))

    df = pd.DataFrame(rows)
    if df.empty:
        return pd.DataFrame(columns=COLUMNS)
    meta_df = pd.DataFrame.from_dict(meta, orient="index").rename_axis("cik").reset_index()
    df = df.merge(meta_df, on="cik", how="left")
    df = df.drop_duplicates("accession_number").sort_values(["filing_date", "cik"])
    return df[COLUMNS].reset_index(drop=True)


def latest_submissions(data_root: str) -> str:
    pattern = storage.join(data_root, "raw", "submissions", "dt=*", "submissions.zip")
    fs, path = fsspec.core.url_to_fs(pattern)
    matches = sorted(fs.glob(path))
    if not matches:
        raise SystemExit(f"No submissions.zip under {data_root}/raw/submissions; run ere-land-bulk first.")
    return fs.unstrip_protocol(matches[-1]) if storage.is_remote(data_root) else matches[-1]


def summarize(df: pd.DataFrame, max_rps: float) -> str:
    originals = df[~df["is_amendment"]]
    by_year = df.assign(year=df["filing_date"].str[:4]).groupby(["year", "form"]).size().unstack(fill_value=0)
    est_requests = 2 * len(originals)
    hours = est_requests / max_rps / 3600
    lines = [
        f"Earnings-release 8-Ks (Item 2.02): {len(df):,} total; {len(originals):,} originals, "
        f"{len(df) - len(originals):,} amendments; {df['cik'].nunique():,} companies.",
        "", "By filing year:", by_year.to_string(), "",
        f"Crawl estimate: about {est_requests:,} requests at {max_rps:g}/s, about {hours:.1f} hours.",
        "Raw-record bar for the class: 100,000. " + (
            "OK." if len(originals) >= 100_000 else "UNDER: lower START_DATE and rerun."),
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--zip", help="path or gs:// URL of submissions.zip (default: newest landed)")
    p.add_argument("--start-date", help="override START_DATE (YYYY-MM-DD)")
    args = p.parse_args(argv)

    s = load_settings(require_user_agent=False)
    src = args.zip or latest_submissions(s.data_root)
    start = args.start_date or s.start_date
    with tempfile.TemporaryDirectory() as tmp:
        local = storage.get_local(src, os.path.join(tmp, "submissions.zip"))
        logging.info("reading %s (filings since %s)", local, start)
        df = build_index(local, start)

    out = storage.join(s.data_root, "index", "release_index.parquet")
    with storage.open_write(out) as f:
        df.to_parquet(f, index=False)
    print(summarize(df, s.max_rps))
    print(f"\nWrote {len(df):,} rows to {out}")


if __name__ == "__main__":
    main()
