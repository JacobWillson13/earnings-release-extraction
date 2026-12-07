"""Pack the crawled raw releases into Parquet shards for cloud storage.

122,800 small HTML files upload at roughly one object per second (fixed per-object overhead),
about 38 hours. Packed byte-for-byte into ~60 Parquet files, the same raw data uploads in
minutes and Spark reads it in parallel. Nothing is parsed or changed here: `content` holds the
exact bytes SEC served, and `sha256` matches the crawl manifest.

Output: DATA_ROOT/raw/releases/part-NNNNN.parquet with columns
    accession_number, cik, source (ex99 | 8k_body), filename, content (binary), bytes, sha256

Usage:
    uv run ere-pack-raw                               # read and write under DATA_ROOT
    uv run ere-pack-raw --source-root ~/ere-data      # read local files, write to DATA_ROOT
"""
from __future__ import annotations

import argparse
import hashlib
import logging
import os

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from . import storage
from .config import load_settings

SCHEMA = pa.schema([
    ("accession_number", pa.string()), ("cik", pa.string()), ("source", pa.string()),
    ("filename", pa.string()), ("content", pa.binary()), ("bytes", pa.int64()), ("sha256", pa.string()),
])


def pack(docs: pd.DataFrame, out_root: str, rows_per_file: int = 2000) -> dict:
    """docs: accession_number, cik, source, filename, path (rows with a path only)."""
    docs = docs[docs["path"].notna()].sort_values("accession_number").reset_index(drop=True)
    shards = total_bytes = missing = 0
    for start in range(0, len(docs), rows_per_file):
        chunk = docs.iloc[start:start + rows_per_file]
        rows = {k: [] for k in SCHEMA.names}
        for r in chunk.itertuples(index=False):
            try:
                content = storage.read_bytes(r.path)
            except FileNotFoundError:
                missing += 1
                continue
            rows["accession_number"].append(r.accession_number)
            rows["cik"].append(str(r.cik).zfill(10))
            rows["source"].append(r.source)
            rows["filename"].append(r.filename)
            rows["content"].append(content)
            rows["bytes"].append(len(content))
            rows["sha256"].append(hashlib.sha256(content).hexdigest())
            total_bytes += len(content)
        table = pa.Table.from_pydict(rows, schema=SCHEMA)
        dest = storage.join(out_root, "raw", "releases", f"part-{shards:05d}.parquet")
        with storage.open_write(dest) as f:
            pq.write_table(table, f, compression="zstd")
        shards += 1
        logging.info("wrote %s (%d rows, %d/%d done)", dest, table.num_rows, min(start + rows_per_file, len(docs)), len(docs))
    return {"releases": len(docs) - missing, "missing_files": missing, "shards": shards,
            "raw_bytes": total_bytes}


def main(argv: list[str] | None = None) -> None:
    from .curate import _documents

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source-root", help="where raw/filings/8k and index/ live (default: DATA_ROOT)")
    p.add_argument("--rows-per-file", type=int, default=2000)
    args = p.parse_args(argv)

    s = load_settings(require_user_agent=False)
    src = os.path.expanduser(args.source_root) if args.source_root else s.data_root
    index = pd.read_parquet(storage.join(src, "index", "release_index.parquet"))
    docs = _documents(src, index, s.state_dir)
    counts = pack(docs, s.data_root, args.rows_per_file)
    print(f"Packed {counts['releases']:,} raw releases ({counts['raw_bytes'] / 1e9:.2f} GB) into "
          f"{counts['shards']} Parquet files under {storage.join(s.data_root, 'raw', 'releases')}. "
          f"Missing files: {counts['missing_files']}")


if __name__ == "__main__":
    main()
