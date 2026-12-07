"""End-to-end: flatten facts -> curate (filters + labels) -> split, on a tiny local DATA_ROOT."""
import hashlib
import json
import os
import shutil
import zipfile
from decimal import Decimal

import pandas as pd
import pytest

pytestmark = pytest.mark.skipif(shutil.which("java") is None, reason="Spark needs Java")

A, B, C = "0000000001", "0000000002", "0000000003"


def fact(start, end, val, accn, form, filed, fy, fp):
    d = {"end": end, "val": val, "accn": accn, "form": form, "filed": filed, "fy": fy, "fp": fp}
    if start:
        d["start"] = start
    return d


def acme_facts():
    q2 = ("0000000001-26-000007", "10-Q", "2026-05-01", 2026, "Q2")
    k = ("0000000001-25-000020", "10-K", "2025-11-14", 2025, "FY")
    q3a = ("0000000001-25-000012", "10-Q", "2025-08-01", 2025, "Q3")
    q3b = ("0000000001-26-000012", "10-Q", "2026-08-01", 2026, "Q3")
    rev = [fact("2025-12-28", "2026-03-28", 2_500_000_000, *q2), fact("2025-09-28", "2026-03-28", 4_900_000_000, *q2),
           fact("2024-09-29", "2025-09-27", 9_900_000_000, *k),
           fact("2024-09-29", "2025-06-28", 7_300_000_000, *q3a), fact("2025-03-30", "2025-06-28", 2_400_000_000, *q3a),
           fact("2026-03-29", "2026-06-27", 2_600_000_000, *q3b)]
    ni = [fact("2025-12-28", "2026-03-28", 300_000_000, *q2), fact("2024-09-29", "2025-09-27", 1_150_000_000, *k),
          fact("2024-09-29", "2025-06-28", 800_000_000, *q3a), fact("2026-03-29", "2026-06-27", 310_000_000, *q3b)]
    eps = [fact("2025-12-28", "2026-03-28", 0.42, *q2), fact("2026-03-29", "2026-06-27", 0.43, *q3b)]
    return {"cik": 1, "entityName": "ACME CHIPS INC", "facts": {"us-gaap": {
        "Revenues": {"units": {"USD": rev}}, "NetIncomeLoss": {"units": {"USD": ni}},
        "EarningsPerShareDiluted": {"units": {"USD/shares": eps}}}}}


def release_html(seed, rev_m, ni_m, eps):
    words = [hashlib.md5(f"{seed}{i}".encode()).hexdigest()[:7] for i in range(400)]
    prose = " ".join(words)
    return (f"<html><body><p>ACME results {seed}. {prose}</p><table>"
            f"<tr><td>(in millions)</td><td>Quarter</td></tr>"
            f"<tr><td>Revenue</td><td>$</td><td>{rev_m}</td></tr>"
            f"<tr><td>Net income</td><td>$</td><td>{ni_m}</td></tr>"
            f"<tr><td>Diluted earnings per share</td><td>$</td><td>{eps}</td></tr></table></body></html>")


def build_root(tmp_path):
    root = tmp_path / "data"
    releases = [  # accession, cik, sic, filing_date, amendment, html (None = not fetched)
        ("0000000001-26-000003", A, "3674", "2026-04-28", False, release_html("r1", "2,500.0", "300.0", "0.42")),
        ("0000000001-25-000015", A, "3674", "2025-11-01", False, release_html("r2", "2,600.0", "350.0", "1.55")),
        ("0000000001-26-000005", A, "3674", "2026-05-03", True, None),
        ("0000000002-26-000001", B, "6022", "2026-04-20", False, release_html("bank", "900.0", "100.0", "1.00")),
        ("0000000003-26-000001", C, "3559", "2026-04-21", False, None),
        ("0000000003-26-000002", C, "3559", "2026-04-22", False, "<html><p>See attached.</p></html>"),
        ("0000000001-26-000020", A, "3674", "2026-07-28", False, release_html("r7", "2,700.0", "310.0", "0.43")),
        ("0000000003-26-000003", C, "3559", "2026-04-23", False, release_html("r8", "500.0", "50.0", "0.10")),
        ("0000000001-26-000004", A, "3674", "2026-04-29", False, release_html("r1", "2,500.0", "300.0", "0.42")),
    ]
    idx, manifest = [], []
    for acc, cik, sic, date, amend, html in releases:
        idx.append({"cik": cik, "name": "X", "sic": sic, "sic_description": None, "tickers": None, "exchanges": None,
                    "fiscal_year_end": None, "entity_type": None, "accession_number": acc,
                    "form": "8-K/A" if amend else "8-K", "is_amendment": amend, "filing_date": date,
                    "report_date": date, "acceptance_datetime": None, "items": "2.02", "primary_document": "d.htm"})
        if amend:
            manifest.append({"accession_number": acc, "status": "skipped_amendment", "fetched_at": "t"})
        elif html is None:
            manifest.append({"accession_number": acc, "status": "no_ex99", "fetched_at": "t"})
        else:
            d = root / "raw/filings/8k" / cik / acc.replace("-", "")
            d.mkdir(parents=True)
            (d / "ex991.htm").write_text(html)
            manifest.append({"accession_number": acc, "status": "ok", "filename": "ex991.htm", "fetched_at": "t"})
    (root / "index").mkdir(parents=True)
    pd.DataFrame(idx).to_parquet(root / "index/release_index.parquet", index=False)
    (root / "raw/filings/manifest.jsonl").write_text("\n".join(json.dumps(m) for m in manifest) + "\n")
    z = tmp_path / "companyfacts.zip"
    with zipfile.ZipFile(z, "w") as zf:
        zf.writestr(f"CIK{A}.json", json.dumps(acme_facts()))
    return root, z


def test_flatten_curate_split(tmp_path, monkeypatch):
    pytest.importorskip("pyspark")
    src = os.path.join(os.path.dirname(os.path.dirname(__file__)), "src")
    monkeypatch.setenv("PYTHONPATH", src + os.pathsep + os.environ.get("PYTHONPATH", ""))
    from ere import curate, flatten_facts, pack_raw, split

    root, z = build_root(tmp_path)
    idx = pd.read_parquet(root / "index/release_index.parquet")
    packed = pack_raw.pack(curate._documents(str(root), idx, None), str(root), rows_per_file=3)
    assert (packed["releases"], packed["missing_files"], packed["shards"]) == (7, 0, 3)
    shutil.rmtree(root / "raw/filings/8k")            # curation must work from the packed Parquet alone
    flatten_facts.run(str(z), str(root / "curated/facts"), partitions=1, master="local[2]")
    spark = flatten_facts.build_spark("test", master="local[2]")
    try:
        counts = curate.run(spark, str(root), str(tmp_path / "work"), state_dir=None, near_dup=True)
        assert counts == {"start": 9, "1 document available": 1, "2 duplicates": 2, "4 empty or broken": 1,
                          "3 near-duplicates": 0, "5 off-task": 1, "6 no label": 1, "7 value not in text": 1,
                          "8 over budget": 0, "final": 2}
        out = spark.read.parquet(str(root / "curated/releases")).toPandas().set_index("accession_number")
        q2 = out.loc["0000000001-26-000003"]
        assert q2.fiscal_period == "Q2" and str(q2.period_end) == "2026-03-28"
        assert Decimal(q2.revenue) == 2_500_000_000 and Decimal(q2.net_income) == 300_000_000
        assert Decimal(q2.diluted_eps) == Decimal("0.42")
        q4 = out.loc["0000000001-25-000015"]                       # derived Q4: annual minus 9-month YTD
        assert q4.fiscal_period == "Q4" and Decimal(q4.revenue) == 2_600_000_000
        assert Decimal(q4.net_income) == 350_000_000 and pd.isna(q4.diluted_eps)
        assert "| 7 | value not in text | 1 |" in curate.report(counts)
        removed = pd.read_parquet(root / "curated/removed/removed.parquet")
        assert len(removed) == counts["start"] - counts["final"]
        assert removed["accession_number"].is_unique
        assert removed["filter"].value_counts()["2 duplicates"] == 2

        sc = split.run(spark, str(root), str(tmp_path / "work2"))
        assert sc["train"] + sc["test"] + sc["dropped_old_test_company_releases"] == 2
        row = spark.read.parquet(str(root / "splits/train" if sc["train"] else root / "splits/test")).first()
        target = json.loads(row["target"])
        assert set(target) == {"period_end", "fiscal_period", "currency", "revenue", "net_income", "diluted_eps"}
        assert row["prompt"].startswith("Extract the most recent quarter")
    finally:
        spark.stop()
