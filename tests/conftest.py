import json
import os
import zipfile
from pathlib import Path

import pytest

# Keep test Spark sessions small and fast.
os.environ.setdefault("SPARK_DRIVER_MEMORY", "2g")
os.environ.setdefault("SPARK_SHUFFLE_PARTITIONS", "4")

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture
def index_html() -> str:
    return (FIXTURES / "filing_index.htm").read_text()


def _arrays(rows):
    keys = ["accessionNumber", "filingDate", "reportDate", "acceptanceDateTime", "form",
            "items", "primaryDocument"]
    return {k: [r.get(k) for r in rows] for k in keys}


@pytest.fixture
def submissions_zip(tmp_path) -> str:
    """Two companies. ACME has a main file plus an overflow file; BETA never files 8-Ks."""
    acme_recent = [
        {"accessionNumber": "0000000001-26-000003", "filingDate": "2026-04-28", "reportDate": "2026-04-28",
         "acceptanceDateTime": "2026-04-28T16:05:12.000Z", "form": "8-K", "items": "2.02,9.01",
         "primaryDocument": "a.htm"},
        {"accessionNumber": "0000000001-26-000004", "filingDate": "2026-05-02", "reportDate": "2026-05-01",
         "acceptanceDateTime": "2026-05-02T09:00:00.000Z", "form": "8-K", "items": "5.02",
         "primaryDocument": "b.htm"},
        {"accessionNumber": "0000000001-26-000005", "filingDate": "2026-05-03", "reportDate": "2026-04-28",
         "acceptanceDateTime": "2026-05-03T09:00:00.000Z", "form": "8-K/A", "items": "2.02, 9.01",
         "primaryDocument": "c.htm"},
        {"accessionNumber": "0000000001-26-000006", "filingDate": "2026-05-04", "reportDate": "2026-05-04",
         "acceptanceDateTime": "2026-05-04T09:00:00.000Z", "form": "10-Q", "items": "",
         "primaryDocument": "d.htm"},
    ]
    acme_overflow = [
        {"accessionNumber": "0000000001-23-000001", "filingDate": "2023-02-01", "reportDate": "2023-02-01",
         "acceptanceDateTime": "2023-02-01T21:30:00.000Z", "form": "8-K", "items": "2.02",
         "primaryDocument": "e.htm"},
        {"accessionNumber": "0000000001-22-000001", "filingDate": "2022-11-01", "reportDate": "2022-11-01",
         "acceptanceDateTime": "2022-11-01T21:30:00.000Z", "form": "8-K", "items": "2.02",
         "primaryDocument": "f.htm"},
    ]
    acme = {"cik": "1", "entityType": "operating", "sic": "3674", "sicDescription": "Semiconductors",
            "name": "ACME CHIPS INC", "tickers": ["ACME"], "exchanges": ["Nasdaq"], "fiscalYearEnd": "0927",
            "filings": {"recent": _arrays(acme_recent),
                        "files": [{"name": "CIK0000000001-submissions-001.json"}]}}
    beta = {"cik": "2", "name": "BETA FUND LP", "tickers": [], "exchanges": [],
            "filings": {"recent": _arrays([{"accessionNumber": "0000000002-26-000001",
                                            "filingDate": "2026-01-02", "form": "D", "items": ""}]),
                        "files": []}}
    path = tmp_path / "submissions.zip"
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("CIK0000000001.json", json.dumps(acme))
        zf.writestr("CIK0000000001-submissions-001.json", json.dumps(_arrays(acme_overflow)))
        zf.writestr("CIK0000000002.json", json.dumps(beta))
    return str(path)


@pytest.fixture
def companyfacts_doc() -> dict:
    return {
        "cik": 1, "entityName": "ACME CHIPS INC",
        "facts": {
            "dei": {"EntityCommonStockSharesOutstanding": {"units": {"shares": [
                {"end": "2026-04-20", "val": 1000000, "accn": "0000000001-26-000007", "fy": 2026,
                 "fp": "Q2", "form": "10-Q", "filed": "2026-05-01", "frame": "CY2026Q1I"}]}}},
            "us-gaap": {
                "Revenues": {"units": {"USD": [
                    # 3-month value in a Q2 10-Q
                    {"start": "2025-12-28", "end": "2026-03-28", "val": 2500000000, "accn": "0000000001-26-000007",
                     "fy": 2026, "fp": "Q2", "form": "10-Q", "filed": "2026-05-01", "frame": "CY2026Q1"},
                    # 6-month YTD value in the same filing, same fy/fp
                    {"start": "2025-09-28", "end": "2026-03-28", "val": 4900000000, "accn": "0000000001-26-000007",
                     "fy": 2026, "fp": "Q2", "form": "10-Q", "filed": "2026-05-01"},
                    # prior-year comparative in a 10-K: carries the FILING's fy (2025), not 2024
                    {"start": "2023-10-01", "end": "2024-09-28", "val": 9100000000, "accn": "0000000001-25-000020",
                     "fy": 2025, "fp": "FY", "form": "10-K", "filed": "2025-11-14", "frame": "CY2024"},
                ]}},
                "EarningsPerShareDiluted": {"units": {"USD/shares": [
                    {"start": "2025-12-28", "end": "2026-03-28", "val": 0.42, "accn": "0000000001-26-000007",
                     "fy": 2026, "fp": "Q2", "form": "10-Q", "filed": "2026-05-01"}]}},
            },
            "custom-ignored": {"X": {"units": {"USD": [{"end": "2026-01-01", "val": 1}]}}},
        },
    }
