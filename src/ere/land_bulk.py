"""Step 1 (Land): copy SEC bulk archives into DATA_ROOT/raw/<name>/dt=YYYY-MM-DD/.

Usage:
    uv run ere-land-bulk                 # both archives
    uv run ere-land-bulk --only submissions
"""
from __future__ import annotations

import argparse
import datetime as dt
import logging
import time

from . import storage
from .config import load_settings
from .sec_client import SecClient

BULK = {
    "companyfacts": "https://www.sec.gov/Archives/edgar/daily-index/xbrl/companyfacts.zip",
    "submissions": "https://www.sec.gov/Archives/edgar/daily-index/bulkdata/submissions.zip",
}


def bulk_path(data_root: str, name: str, day: str) -> str:
    return storage.join(data_root, "raw", name, f"dt={day}", f"{name}.zip")


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--only", choices=sorted(BULK), help="download just one archive")
    args = p.parse_args(argv)

    s = load_settings()
    client = SecClient(s.user_agent, s.max_rps)
    day = dt.date.today().isoformat()
    for name, url in BULK.items():
        if args.only and name != args.only:
            continue
        dest = bulk_path(s.data_root, name, day)
        if storage.exists(dest):
            logging.info("%s already landed at %s; skipping", name, dest)
            continue
        t0 = time.time()
        logging.info("downloading %s -> %s", url, dest)
        partial = dest + ".part"            # renamed only when complete, so a failed
        with storage.open_write(partial) as out:   # download is never mistaken for a finished one
            n = client.download(url, out)
        storage.rename(partial, dest)
        logging.info("%s: %.2f GB in %.1f min", name, n / 1e9, (time.time() - t0) / 60)
    print(f"Landed bulk archives under {storage.join(s.data_root, 'raw')} (dt={day})")


if __name__ == "__main__":
    main()
