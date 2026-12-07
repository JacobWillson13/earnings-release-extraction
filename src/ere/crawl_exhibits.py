"""Step 1 (Land): fetch the EX-99 press-release exhibit for every earnings 8-K.

Two requests per filing: the filing index page, then the chosen exhibit. Exhibits land at
DATA_ROOT/raw/filings/8k/<cik>/<accession>/<filename>. Every outcome is appended to a local
checkpoint (STATE_DIR/manifest.jsonl), synced to DATA_ROOT/raw/filings/manifest.jsonl every
10 minutes and on exit. Rerunning skips everything already finished, so it is safe to stop
with Ctrl-C and start again.

Usage:
    uv run ere-crawl                 # everything in the release index
    uv run ere-crawl --limit 200     # smoke test first
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass

import pandas as pd
from bs4 import BeautifulSoup

from . import storage
from .config import load_settings
from .sec_client import NotFound, SecClient

SEC = "https://www.sec.gov"
EX99_RE = re.compile(r"^EX-99(?:\.(\d+))?$", re.IGNORECASE)
TEXT_EXT = (".htm", ".html", ".txt")
# Outcomes that are final. "error" is not, so failed filings are retried on the next run.
DONE_STATUSES = {"ok", "ok_body", "no_ex99", "pdf_only", "not_found", "skipped_amendment", "no_primary"}
SYNC_EVERY_S = 600


@dataclass
class Doc:
    seq: str
    description: str
    filename: str
    href: str
    doc_type: str
    size: str


def index_url(cik: str, accession: str) -> str:
    return f"{SEC}/Archives/edgar/data/{int(cik)}/{accession.replace('-', '')}/{accession}-index.htm"


def parse_filing_index(html: str) -> list[Doc]:
    """Read the document table(s) on an EDGAR filing index page."""
    soup = BeautifulSoup(html, "lxml")
    docs: list[Doc] = []
    for table in soup.select("table.tableFile"):
        for tr in table.find_all("tr"):
            tds = tr.find_all("td")
            if len(tds) < 4:
                continue
            link = tds[2].find("a")
            if not link or not link.get("href"):
                continue
            doc_type = tds[3].get_text(strip=True).upper()
            if not doc_type:                          # e.g. the complete submission .txt
                continue
            href = link["href"]
            if href.startswith("/ix?doc="):          # inline-XBRL viewer link
                href = href[len("/ix?doc="):]
            docs.append(Doc(
                seq=tds[0].get_text(strip=True),
                description=tds[1].get_text(" ", strip=True),
                filename=link.get_text(strip=True) or href.rsplit("/", 1)[-1],
                href=href if href.startswith("http") else SEC + href,
                doc_type=doc_type,
                size=tds[4].get_text(strip=True) if len(tds) > 4 else "",
            ))
    return docs


def _ex99_rank(doc_type: str) -> int | None:
    m = EX99_RE.match(doc_type)
    if not m:
        return None
    sub = m.group(1)
    if sub is None:
        return 1                      # plain EX-99
    n = int(sub)
    return 0 if n == 1 else 1 + n     # EX-99.1 / EX-99.01 first, then 99.2, 99.3 ...


def choose_exhibit(docs: list[Doc]) -> tuple[Doc | None, str]:
    """Pick the press release: EX-99.1 first; text formats over PDF."""
    ranked = [(r, d) for d in docs if (r := _ex99_rank(d.doc_type)) is not None]
    if not ranked:
        return None, "no_ex99"
    ranked.sort(key=lambda x: x[0])
    for _, d in ranked:
        if d.filename.lower().endswith(TEXT_EXT):
            return d, "ok"
    return None, "pdf_only"


class Manifest:
    """Append-only JSONL checkpoint, thread-safe, periodically synced to DATA_ROOT."""

    def __init__(self, local_path: str, remote_path: str | None):
        self.local_path = local_path
        self.remote_path = remote_path
        os.makedirs(os.path.dirname(local_path) or ".", exist_ok=True)
        self._lock = threading.Lock()
        self._last_sync = time.time()

    def done(self) -> set[str]:
        finished: set[str] = set()
        if not os.path.exists(self.local_path):
            return finished
        with open(self.local_path) as f:
            for line in f:
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue                  # tolerate a torn last line after a crash
                if rec.get("status") in DONE_STATUSES:
                    finished.add(rec["accession_number"])
        return finished

    def append(self, rec: dict) -> None:
        with self._lock:
            with open(self.local_path, "a") as f:
                f.write(json.dumps(rec) + "\n")
            if time.time() - self._last_sync > SYNC_EVERY_S:
                self.sync()

    def sync(self) -> None:
        if not self.remote_path:
            return
        with open(self.local_path, "rb") as f:
            storage.write_bytes(self.remote_path, f.read())
        self._last_sync = time.time()


def fetch_one(client: SecClient, data_root: str, row: dict) -> dict:
    acc, cik = row["accession_number"], str(row["cik"]).zfill(10)
    rec = {"accession_number": acc, "cik": cik, "fetched_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    if row.get("is_amendment"):
        return {**rec, "status": "skipped_amendment"}
    try:
        html = client.get(index_url(cik, acc)).decode("utf-8", "replace")
        docs = parse_filing_index(html)
        rec["ex99_types"] = sorted({d.doc_type for d in docs if EX99_RE.match(d.doc_type)})
        doc, status = choose_exhibit(docs)
        if doc is None:
            return {**rec, "status": status}
        content = client.get(doc.href)
        dest = storage.join(data_root, "raw", "filings", "8k", cik, acc.replace("-", ""), doc.filename)
        storage.write_bytes(dest, content)
        return {**rec, "status": "ok", "exhibit_type": doc.doc_type, "filename": doc.filename,
                "description": doc.description, "bytes": len(content),
                "sha256": hashlib.sha256(content).hexdigest(), "path": dest}
    except NotFound:
        return {**rec, "status": "not_found"}
    except Exception as exc:  # recorded, retried on the next run
        return {**rec, "status": "error", "error": f"{type(exc).__name__}: {exc}"[:500]}


def fetch_body(client: SecClient, data_root: str, row: dict) -> dict:
    """Second pass for filings with no EX-99: fetch the 8-K's own primary document.
    Some companies put the release text in the 8-K body instead of attaching it."""
    acc, cik = row["accession_number"], str(row["cik"]).zfill(10)
    rec = {"accession_number": acc, "cik": cik, "fetched_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    primary = row.get("primary_document")
    if not primary or not str(primary).lower().endswith(TEXT_EXT):
        return {**rec, "status": "no_primary"}
    try:
        url = f"{SEC}/Archives/edgar/data/{int(cik)}/{acc.replace('-', '')}/{primary}"
        content = client.get(url)
        dest = storage.join(data_root, "raw", "filings", "8k", cik, acc.replace("-", ""), primary)
        storage.write_bytes(dest, content)
        return {**rec, "status": "ok_body", "exhibit_type": "8-K", "filename": primary,
                "bytes": len(content), "sha256": hashlib.sha256(content).hexdigest()}
    except NotFound:
        return {**rec, "status": "not_found"}
    except Exception as exc:
        return {**rec, "status": "error", "error": f"{type(exc).__name__}: {exc}"[:500]}


def read_manifest(path: str) -> pd.DataFrame:
    """Latest record per accession (a later success overrides an earlier error)."""
    df = pd.read_json(path, lines=True)
    if df.empty:
        return df
    df["is_final"] = df["status"].isin(DONE_STATUSES)
    return (df.sort_values(["accession_number", "is_final", "fetched_at"])
              .drop_duplicates("accession_number", keep="last").drop(columns="is_final"))


def run(rows: list[dict], client: SecClient, data_root: str, manifest: Manifest, workers: int,
        log_every_s: float = 30.0, fetch=fetch_one) -> dict:
    finished = manifest.done()
    todo = [r for r in rows if r["accession_number"] not in finished]
    counts: dict[str, int] = {}
    logging.info("%d filings in index, %d already done, %d to fetch", len(rows), len(finished & {r['accession_number'] for r in rows}), len(todo))
    if not todo:
        return counts
    t0 = last_log = time.time()
    n_done = 0
    pool = ThreadPoolExecutor(max_workers=workers)
    try:
        futures = [pool.submit(fetch, client, data_root, r) for r in todo]
        for fut in as_completed(futures):
            rec = fut.result()
            manifest.append(rec)
            counts[rec["status"]] = counts.get(rec["status"], 0) + 1
            n_done += 1
            now = time.time()
            if now - last_log >= log_every_s or n_done == len(todo):
                rate = n_done / max(now - t0, 1e-9)
                eta_h = (len(todo) - n_done) / rate / 3600 if rate else float("inf")
                logging.info("%d/%d filings (%.2f/s, %.1f req/s) ETA %.1fh %s",
                             n_done, len(todo), rate, client.request_count / max(now - t0, 1e-9), eta_h, counts)
                last_log = now
    except KeyboardInterrupt:
        logging.warning("interrupted; finishing in-flight requests and saving the checkpoint")
        pool.shutdown(wait=True, cancel_futures=True)
        raise
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
        manifest.sync()
    return counts


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--limit", type=int, help="only the first N filings (smoke test)")
    p.add_argument("--index", help="path or gs:// URL of release_index.parquet")
    args = p.parse_args(argv)

    s = load_settings()
    os.makedirs(s.state_dir, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
        handlers=[logging.StreamHandler(), logging.FileHandler(os.path.join(s.state_dir, "crawl.log"))])

    index_path = args.index or storage.join(s.data_root, "index", "release_index.parquet")
    df = pd.read_parquet(index_path)
    if args.limit:
        df = df.head(args.limit)
    rows = df.to_dict("records")

    client = SecClient(s.user_agent, s.max_rps)
    manifest = Manifest(os.path.join(s.state_dir, "manifest.jsonl"),
                        storage.join(s.data_root, "raw", "filings", "manifest.jsonl"))
    counts = run(rows, client, s.data_root, manifest, s.workers)
    print("Crawl finished:", counts)
    print("Rerun the same command to retry anything marked 'error'.")


def main_bodies(argv: list[str] | None = None) -> None:
    """Fetch the 8-K body for every filing the first crawl marked no_ex99."""
    p = argparse.ArgumentParser(description=main_bodies.__doc__)
    p.add_argument("--index", help="path or gs:// URL of release_index.parquet")
    args = p.parse_args(argv)
    s = load_settings()
    os.makedirs(s.state_dir, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(),
                                  logging.FileHandler(os.path.join(s.state_dir, "crawl_bodies.log"))])
    first = read_manifest(os.path.join(s.state_dir, "manifest.jsonl"))
    missing = set(first.loc[first["status"] == "no_ex99", "accession_number"])
    df = pd.read_parquet(args.index or storage.join(s.data_root, "index", "release_index.parquet"))
    rows = df[df["accession_number"].isin(missing)].to_dict("records")
    logging.info("%d filings had no EX-99; fetching their 8-K bodies", len(rows))
    manifest = Manifest(os.path.join(s.state_dir, "manifest_bodies.jsonl"),
                        storage.join(s.data_root, "raw", "filings", "manifest_bodies.jsonl"))
    counts = run(rows, SecClient(s.user_agent, s.max_rps), s.data_root, manifest, s.workers, fetch=fetch_body)
    print("Body pass finished:", counts)


if __name__ == "__main__":
    main()
