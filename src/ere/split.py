"""Step 3 (Split): input/output pairs, train and test with no shared records or companies.

Test = a deterministic ~15% of companies (by hashed CIK), using only their filings from the
most recent four quarters. Train = every release from all other companies. Older releases of
test companies are dropped entirely, so the model never sees a test company's layout.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import tempfile
from decimal import Decimal

from . import storage
from .config import load_settings

TEST_COMPANY_SHARE = 15          # percent of companies
TEST_WINDOW_DAYS = 365

INSTRUCTION = (
    "Extract the most recent quarter's GAAP results from this earnings release. "
    "Return only JSON with keys period_end (YYYY-MM-DD), fiscal_period (Q1, Q2, Q3 or Q4), currency, "
    "revenue, net_income and diluted_eps. Report amounts in whole units, not thousands or millions. "
    "Use null for anything the release does not report."
)


def is_test_company(cik: str) -> bool:
    h = int(hashlib.sha256(str(cik).zfill(10).encode()).hexdigest()[:8], 16)
    return h % 100 < TEST_COMPANY_SHARE


def target_json(period_end, fiscal_period, revenue, net_income, diluted_eps) -> str:
    def amount(v):
        return None if v is None else int(Decimal(str(v)).to_integral_value())

    def eps(v):
        return None if v is None else float(Decimal(str(v)))
    return json.dumps({
        "period_end": str(period_end), "fiscal_period": fiscal_period, "currency": "USD",
        "revenue": amount(revenue), "net_income": amount(net_income), "diluted_eps": eps(diluted_eps),
    })


def prompt(text: str) -> str:
    return f"{INSTRUCTION}\n\n<release>\n{text}\n</release>"


def run(spark, data_root: str, work_dir: str) -> dict:
    from pyspark.sql import functions as F
    from pyspark.sql import types as T

    from .spark_utils import read_parquet, write_parquet

    df = read_parquet(spark, storage.join(data_root, "curated", "releases"), work_dir)
    test_udf = F.udf(is_test_company, T.BooleanType())
    target_udf = F.udf(target_json, T.StringType())
    prompt_udf = F.udf(prompt, T.StringType())

    latest = df.agg(F.max(F.to_date("filing_date"))).first()[0]
    window_start = F.date_sub(F.lit(latest), TEST_WINDOW_DAYS)
    df = (df.withColumn("is_test_company", test_udf("cik"))
            .withColumn("in_window", F.to_date("filing_date") > window_start)
            .withColumn("prompt", prompt_udf("text"))
            .withColumn("target", target_udf("period_end", "fiscal_period", "revenue", "net_income", "diluted_eps")))
    cols = ["accession_number", "cik", "name", "sic", "filing_date", "source", "fiscal_period",
            "prompt", "target"]
    train = df.filter(~F.col("is_test_company")).select(cols)
    test = df.filter(F.col("is_test_company") & F.col("in_window")).select(cols)
    dropped = df.filter(F.col("is_test_company") & ~F.col("in_window")).count()

    write_parquet(train, storage.join(data_root, "splits", "train"), work_dir)
    write_parquet(test, storage.join(data_root, "splits", "test"), work_dir)
    counts = {"train": train.count(), "test": test.count(),
              "dropped_old_test_company_releases": dropped,
              "train_companies": train.select("cik").distinct().count(),
              "test_companies": test.select("cik").distinct().count(),
              "test_window_start": str(latest - __import__("datetime").timedelta(days=TEST_WINDOW_DAYS))}
    overlap = train.select("accession_number").intersect(test.select("accession_number")).count()
    company_overlap = train.select("cik").intersect(test.select("cik")).count()
    assert overlap == 0 and company_overlap == 0, "train and test share records or companies"
    return counts


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work-dir", default=None)
    args = p.parse_args(argv)

    from .flatten_facts import build_spark
    s = load_settings(require_user_agent=False)
    spark = build_spark("ere-split")
    counts = run(spark, s.data_root, args.work_dir or tempfile.mkdtemp(prefix="ere-split-"))
    storage.write_bytes(storage.join(s.data_root, "splits", "split_report.json"), json.dumps(counts, indent=2).encode())
    print(json.dumps(counts, indent=2))
    spark.stop()


if __name__ == "__main__":
    main()
