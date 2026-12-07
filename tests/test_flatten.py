import json
import shutil
import zipfile
from decimal import Decimal

import pytest

from ere.flatten_facts import FACT_FIELDS, classify_period, flatten_company

COLS = [n for n, _ in FACT_FIELDS]


def test_classify_period():
    assert classify_period(None, "2026-03-28") == (None, "instant")
    assert classify_period("2025-12-28", "2026-03-28")[1] == "quarter"
    assert classify_period("2025-09-28", "2026-03-28")[1] == "ytd_6m"
    assert classify_period("2025-09-28", "2026-06-27")[1] == "ytd_9m"
    assert classify_period("2023-10-01", "2024-09-28")[1] == "annual"
    assert classify_period("2026-01-01", "2026-01-31")[1] == "other"


def test_flatten_company(companyfacts_doc):
    rows = [dict(zip(COLS, r)) for r in flatten_company(companyfacts_doc)]
    assert len(rows) == 5                       # custom taxonomy dropped
    rev = [r for r in rows if r["concept"] == "Revenues"]
    assert {r["period_type"] for r in rev} == {"quarter", "ytd_6m", "annual"}
    # The fy/fp trap: the FY2024 comparative is tagged with the filing's fiscal year, 2025.
    comparative = next(r for r in rev if r["period_type"] == "annual")
    assert comparative["filing_fy"] == 2025 and comparative["period_end"].year == 2024
    eps = next(r for r in rows if r["concept"] == "EarningsPerShareDiluted")
    assert eps["value"] == Decimal("0.42") and eps["unit"] == "USD/shares"
    assert rows[0]["cik"] == "0000000001"


@pytest.mark.skipif(shutil.which("java") is None, reason="Spark needs Java")
def test_spark_job_end_to_end(tmp_path, companyfacts_doc, monkeypatch):
    pytest.importorskip("pyspark")
    # Spark's Python workers need the package on their path (uv sync installs it; tests use src/).
    import os
    src = os.path.join(os.path.dirname(os.path.dirname(__file__)), "src")
    monkeypatch.setenv("PYTHONPATH", src + os.pathsep + os.environ.get("PYTHONPATH", ""))
    from ere.flatten_facts import run

    zpath = tmp_path / "companyfacts.zip"
    with zipfile.ZipFile(zpath, "w") as zf:
        zf.writestr("CIK0000000001.json", json.dumps(companyfacts_doc))
        other = dict(companyfacts_doc, cik=2, entityName="OTHER CO")
        zf.writestr("CIK0000000002.json", json.dumps(other))
    out = tmp_path / "facts"
    summary = run(str(zpath), str(out), partitions=2, master="local[2]")
    assert summary["rows"] == 10 and summary["companies"] == 2
    assert summary["by_period_type"]["quarter"] == 4
