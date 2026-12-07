"""Step 2 (Curate): flatten companyfacts.zip into one Parquet row per reported XBRL fact.

companyfacts.zip nests facts as taxonomy -> concept -> unit -> [fact, ...], with the keys
varying by company, which Spark cannot infer as a schema. So Spark parallelizes over the
ZIP's member files and a Python function flattens each company into typed rows.

Each row keeps the filing context (accn, form, filed, fy, fp) AND derives the fact's own
period from its start/end dates. Remember: fy/fp describe the FILING that reported the value,
not the period the value covers. Never filter on them to select a period.

Usage (local Spark on the DGX Spark):
    uv run --extra spark ere-flatten-facts
    uv run --extra spark ere-flatten-facts --zip /data/companyfacts.zip --out gs://bucket/ere/curated/facts
"""
from __future__ import annotations

import argparse
import datetime as dt
import logging
import os
import shutil
import tempfile
import zipfile
from decimal import Decimal, InvalidOperation
from typing import Iterable, Iterator

from . import storage
from .config import load_settings

TAXONOMIES = {"us-gaap", "ifrs-full", "dei", "srt"}

# Duration buckets in days (end - start). Fiscal quarters run 13 weeks or a calendar quarter,
# so each bucket is generous; anything else is "other" and is kept for inspection.
PERIOD_BUCKETS = [
    ("quarter", 80, 100),
    ("ytd_6m", 170, 195),
    ("ytd_9m", 260, 285),
    ("annual", 350, 380),
]


def classify_period(start: str | None, end: str) -> tuple[int | None, str]:
    if not start:
        return None, "instant"
    days = (dt.date.fromisoformat(end) - dt.date.fromisoformat(start)).days
    for label, lo, hi in PERIOD_BUCKETS:
        if lo <= days <= hi:
            return days, label
    return days, "other"


def _date(value: str | None) -> dt.date | None:
    return dt.date.fromisoformat(value) if value else None


def _decimal(value) -> Decimal | None:
    try:
        return Decimal(str(value))
    except (InvalidOperation, ValueError, TypeError):
        return None


def flatten_company(doc: dict) -> Iterator[tuple]:
    """Yield one tuple per fact, in FACT_FIELDS order."""
    cik = str(doc.get("cik", "")).zfill(10)
    entity = doc.get("entityName")
    for taxonomy, concepts in (doc.get("facts") or {}).items():
        if taxonomy not in TAXONOMIES:
            continue
        for concept, body in concepts.items():
            for unit, facts in (body.get("units") or {}).items():
                for f in facts:
                    end = f.get("end")
                    if not end:
                        continue
                    days, period_type = classify_period(f.get("start"), end)
                    yield (
                        cik, entity, taxonomy, concept, unit,
                        _date(f.get("start")), _date(end), days, period_type,
                        _decimal(f.get("val")), f.get("accn"), f.get("form"), _date(f.get("filed")),
                        f.get("fy"), f.get("fp"), f.get("frame"),
                    )


FACT_FIELDS = [
    ("cik", "string"), ("entity_name", "string"), ("taxonomy", "string"), ("concept", "string"),
    ("unit", "string"), ("period_start", "date"), ("period_end", "date"), ("duration_days", "int"),
    ("period_type", "string"), ("value", "decimal(38,6)"), ("accn", "string"), ("form", "string"),
    ("filed", "date"), ("filing_fy", "int"), ("filing_fp", "string"), ("frame", "string"),
]


def _rows_for_members(zip_path: str, members: Iterable[str]) -> Iterator[tuple]:
    import orjson
    with zipfile.ZipFile(zip_path) as zf:
        for name in members:
            try:
                doc = orjson.loads(zf.read(name))
            except Exception:  # a corrupt member should not kill the job
                logging.exception("could not parse %s", name)
                continue
            yield from flatten_company(doc)


def spark_schema():
    from pyspark.sql import types as T
    mapping = {"string": T.StringType(), "date": T.DateType(), "int": T.IntegerType(),
               "decimal(38,6)": T.DecimalType(38, 6)}
    return T.StructType([T.StructField(n, mapping[t], True) for n, t in FACT_FIELDS])


def build_spark(app: str = "ere-flatten-facts", master: str | None = None):
    """Local SparkSession. If SPARK_GCS_CONNECTOR_JAR points at the Hadoop 3 GCS connector jar,
    Spark can read and write gs:// paths directly using application-default credentials."""
    from pyspark.sql import SparkSession
    b = (SparkSession.builder
         .master(master or os.environ.get("SPARK_MASTER", "local[8]"))
         .appName(app)
         .config("spark.driver.memory", os.environ.get("SPARK_DRIVER_MEMORY", "16g"))
         .config("spark.sql.session.timeZone", "UTC")
         .config("spark.sql.parquet.compression.codec", "zstd")
         # cap the query-plan text Spark builds for its UI; long pipelines otherwise exhaust the heap
         .config("spark.sql.maxPlanStringLength", "1000000")
         .config("spark.sql.shuffle.partitions", os.environ.get("SPARK_SHUFFLE_PARTITIONS", "64")))
    jar = os.environ.get("SPARK_GCS_CONNECTOR_JAR")
    if jar:
        b = (b.config("spark.jars", jar)
             .config("spark.hadoop.fs.gs.impl", "com.google.cloud.hadoop.fs.gcs.GoogleHadoopFileSystem")
             .config("spark.hadoop.fs.AbstractFileSystem.gs.impl", "com.google.cloud.hadoop.fs.gcs.GoogleHadoopFS")
             .config("spark.hadoop.fs.gs.auth.type", "APPLICATION_DEFAULT")
             .config("spark.hadoop.fs.gs.project.id", os.environ.get("GCP_PROJECT", "")))
    return b.getOrCreate()


def run(zip_path: str, out_dir: str, partitions: int = 256, master: str | None = None) -> dict:
    """Flatten zip_path into Parquet at out_dir (a LOCAL directory). Returns summary counts."""
    from pyspark.sql import functions as F

    spark = build_spark(master=master)
    with zipfile.ZipFile(zip_path) as zf:
        members = [n for n in zf.namelist() if n.endswith(".json")]
    logging.info("%d company files in %s", len(members), zip_path)

    rdd = (spark.sparkContext
           .parallelize(members, numSlices=max(1, min(partitions, len(members))))
           .mapPartitions(lambda it: _rows_for_members(zip_path, it)))
    df = spark.createDataFrame(rdd, schema=spark_schema()).withColumn("filed_year", F.year("filed"))
    # One file per filing year: tens of large files upload and scan far faster than thousands of small ones.
    df.repartition("filed_year").write.mode("overwrite").partitionBy("filed_year").parquet(out_dir)

    facts = spark.read.parquet(out_dir)
    summary = {
        "rows": facts.count(),
        "companies": facts.select("cik").distinct().count(),
        "by_period_type": {r["period_type"]: r["count"] for r in facts.groupBy("period_type").count().collect()},
    }
    spark.stop()
    return summary


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--zip", help="path or gs:// URL of companyfacts.zip (default: newest landed)")
    p.add_argument("--out", help="output path or gs:// URL (default: DATA_ROOT/curated/facts)")
    p.add_argument("--partitions", type=int, default=256)
    p.add_argument("--work-dir", default=None, help="local scratch dir with room for the ZIP and output")
    args = p.parse_args(argv)

    s = load_settings(require_user_agent=False)
    src = args.zip or _latest(s.data_root, "companyfacts")
    out = args.out or storage.join(s.data_root, "curated", "facts")
    work = args.work_dir or tempfile.mkdtemp(prefix="ere-facts-")
    os.makedirs(work, exist_ok=True)
    local_zip = storage.get_local(src, os.path.join(work, "companyfacts.zip"))
    local_out = out if not storage.is_remote(out) else os.path.join(work, "facts_parquet")

    summary = run(local_zip, local_out, partitions=args.partitions)
    if storage.is_remote(out):
        logging.info("uploading %s -> %s", local_out, out)
        storage.put_dir(local_out, out)
        shutil.rmtree(local_out, ignore_errors=True)
    print(f"Flattened {summary['rows']:,} facts for {summary['companies']:,} companies -> {out}")
    print("Facts by period type:", summary["by_period_type"])


def _latest(data_root: str, name: str) -> str:
    import fsspec
    fs, path = fsspec.core.url_to_fs(storage.join(data_root, "raw", name, "dt=*", f"{name}.zip"))
    matches = sorted(fs.glob(path))
    if not matches:
        raise SystemExit(f"No {name}.zip under {data_root}/raw/{name}; run ere-land-bulk first.")
    return fs.unstrip_protocol(matches[-1]) if storage.is_remote(data_root) else matches[-1]


if __name__ == "__main__":
    main()
