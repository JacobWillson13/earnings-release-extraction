"""Step 2 (Curate) and labels: PySpark job that applies the eight filters and counts each one.

Inputs (all under DATA_ROOT):
    index/release_index.parquet                  every Item 2.02 8-K since START_DATE
    raw/releases/part-*.parquet                  raw release bytes, packed by ere-pack-raw
    curated/facts/                               flattened XBRL facts (ere-flatten-facts)
Outputs:
    curated/releases/                            survivors: trimmed text + labels
    curated/removed/                             every dropped release with its filter
    curated/curation_report.md / .json           counts per filter, for the report

Filters, in the order applied:
    1 document available   an HTML/text EX-99 (or, failing that, the 8-K body) was fetched
    2 duplicates           8-K/A amendments, then exact duplicate text
    4 empty or broken      under MIN_CHARS of text after HTML cleanup
    3 near-duplicates      MinHash LSH, Jaccard similarity >= 0.9 within a company
    5 off-task             SIC 6000-6999 (banks, insurers, REITs) or no financial table
    6 no label             no 10-Q/10-K XBRL label within 120 days
    7 value not in text    labeled revenue or net income (or EPS) not found in the text
    8 over budget          trimmed text over MAX_TOKENS
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import tempfile

import fsspec
import pandas as pd

from . import storage
from .config import load_settings
from .crawl_exhibits import read_manifest
from .labels import build_labels
from .parse_releases import DEFAULT_BUDGET_CHARS, html_to_text, trim_release, value_in_text
from .spark_utils import read_parquet, write_parquet

MIN_CHARS = 1500
MAX_TOKENS = 3000                # trimmed text budget; ~4 characters per token
NEAR_DUP_DISTANCE = 0.1          # Jaccard distance; 0.1 = 90% similar

FILTERS = [
    ("1", "document available", "no HTML/text press release or 8-K body could be fetched"),
    ("2", "duplicates", "8-K/A amendments re-file a release; exact duplicate text inflates the test set"),
    ("4", "empty or broken", f"under {MIN_CHARS:,} characters after HTML cleanup: nothing to extract"),
    ("3", "near-duplicates", "boilerplate re-filings within a company (MinHash, >= 90% similar)"),
    ("5", "off-task", "banks/insurers/REITs (SIC 6000-6999) report revenue differently; releases with no financial table are not results releases"),
    ("6", "no label", "no 10-Q/10-K XBRL filed within 120 days, so no ground truth"),
    ("7", "value not in text", "the labeled number does not appear at any reporting scale; usually a restatement or non-GAAP-only release"),
    ("8", "over budget", f"trimmed text over {MAX_TOKENS:,} tokens"),
]


def _documents(data_root: str, index: pd.DataFrame, state_dir: str | None) -> pd.DataFrame:
    """One row per release with the document to parse (exhibit first, 8-K body as fallback)."""
    def load(name):
        local = os.path.join(state_dir, name) if state_dir else None
        path = local if local and os.path.exists(local) else storage.join(data_root, "raw", "filings", name)
        if not storage.exists(path):
            return pd.DataFrame(columns=["accession_number", "status", "filename"])
        try:
            return read_manifest(path)
        except (FileNotFoundError, ValueError):
            return pd.DataFrame(columns=["accession_number", "status", "filename"])

    ex = load("manifest.jsonl")
    body = load("manifest_bodies.jsonl")
    ex_ok = ex[ex["status"] == "ok"][["accession_number", "filename"]].assign(source="ex99")
    body_ok = body[body["status"] == "ok_body"][["accession_number", "filename"]].assign(source="8k_body")
    docs = pd.concat([ex_ok, body_ok[~body_ok["accession_number"].isin(ex_ok["accession_number"])]])
    out = index.merge(docs, on="accession_number", how="left")
    out["path"] = [
        storage.join(data_root, "raw", "filings", "8k", str(c).zfill(10), a.replace("-", ""), f)
        if isinstance(f, str) else None
        for c, a, f in zip(out["cik"], out["accession_number"], out["filename"])]
    return out


def _parse_files(files):
    """Stream each packed Parquet file in small batches and parse every release in it.

    Python reads the raw bytes directly (local or gs://), so the large `content` column never
    passes through Spark's JVM reader or a shuffle; memory stays bounded at one small batch
    per worker. Only the compact parsed result enters Spark."""
    import hashlib

    import pyarrow.parquet as pq
    for url in files:
        fs, path = fsspec.core.url_to_fs(url)
        with fs.open(path, "rb") as f:
            for batch in pq.ParquetFile(f).iter_batches(
                    batch_size=32, columns=["accession_number", "source", "content"]):
                for acc, source, content in zip(*(batch.column(i).to_pylist() for i in range(3))):
                    try:
                        text = html_to_text(content)
                    except Exception:
                        text = ""
                    trimmed, kept = trim_release(text, DEFAULT_BUDGET_CHARS)
                    yield (acc, source, len(text), hashlib.sha256(text.encode()).hexdigest(), trimmed, kept)


def release_files(data_root: str) -> list[str]:
    fs, path = fsspec.core.url_to_fs(storage.join(data_root, "raw", "releases", "*.parquet"))
    files = sorted(fs.glob(path))
    return [fs.unstrip_protocol(f) for f in files] if storage.is_remote(data_root) else files


def run(spark, data_root: str, work_dir: str, state_dir: str | None = None, near_dup: bool = True) -> dict:
    from pyspark.ml.feature import HashingTF, MinHashLSH, NGram, RegexTokenizer
    from pyspark.sql import functions as F
    from pyspark.sql import types as T

    index = pd.read_parquet(storage.join(data_root, "index", "release_index.parquet"))
    counts: dict[str, int] = {"start": len(index)}
    removed = []

    def collect_removed(df, keep_mask_col, label):
        """Pull the dropped accession numbers to the driver right away (at most a few tens of
        thousands of short strings). Keeping them as Spark DataFrames and unioning all eight at
        the end built one enormous query plan, and printing that plan ran the JVM out of heap."""
        gone = df.filter(~F.col(keep_mask_col)).select("accession_number").toPandas()
        removed.append(gone.assign(filter=label))
        return len(gone)

    def drop(df, keep_mask_col, filter_id, name):
        key = f"{filter_id} {name}"
        counts[key] = collect_removed(df, keep_mask_col, key)
        logging.info("filter %s removed %d", key, counts[key])
        return df.filter(F.col(keep_mask_col)).drop(keep_mask_col).cache()

    base_cols = ["cik", "accession_number", "name", "sic", "sic_description", "tickers", "filing_date",
                 "is_amendment"]
    idx = index[base_cols].astype({"is_amendment": bool})
    df = spark.createDataFrame(idx.astype(object).where(pd.notna(idx), None),
                               "cik string, accession_number string, name string, sic string, "
                               "sic_description string, tickers string, filing_date string, is_amendment boolean")
    files = release_files(data_root)
    logging.info("parsing %d packed release files", len(files))
    parse_schema = T.StructType([
        T.StructField("accession_number", T.StringType()), T.StructField("source", T.StringType()),
        T.StructField("full_chars", T.IntegerType()), T.StructField("text_sha", T.StringType()),
        T.StructField("text", T.StringType()), T.StructField("tables_kept", T.IntegerType())])
    parsed = spark.createDataFrame(
        spark.sparkContext.parallelize(files, len(files)).mapPartitions(_parse_files), parse_schema).cache()
    df = df.join(parsed.select("accession_number", "source"), "accession_number", "left")

    # 1 document available
    df = drop(df.withColumn("k", F.col("source").isNotNull() | F.col("is_amendment")), "k", "1", "document available")
    # 2 duplicates: amendments first, then exact text duplicates (after parsing)
    df = df.withColumn("k", ~F.col("is_amendment"))
    df = drop(df, "k", "2", "duplicates")

    df = df.join(parsed.drop("source"), "accession_number").cache()

    first_of_text = (df.groupBy("text_sha").agg(F.min(F.struct("filing_date", "accession_number")).alias("m"))
                       .select(F.col("m.accession_number").alias("accession_number"), F.lit(True).alias("k")))
    df = df.join(first_of_text, "accession_number", "left").fillna({"k": False})
    df = df.withColumn("k", F.col("k") | (F.col("full_chars") < MIN_CHARS))   # empties are counted by filter 4
    dup2 = collect_removed(df, "k", "2 duplicates")
    counts["2 duplicates"] += dup2
    logging.info("filter 2 duplicates (exact text) removed %d more, %d in total", dup2, counts["2 duplicates"])
    df = df.filter("k").drop("k").cache()

    # 4 empty or broken
    df = drop(df.withColumn("k", F.col("full_chars") >= MIN_CHARS), "k", "4", "empty or broken")

    # 3 near-duplicates within a company
    if near_dup:
        tok = RegexTokenizer(inputCol="text", outputCol="tokens", pattern=r"\W+", minTokenLength=2)
        ngr = NGram(n=3, inputCol="tokens", outputCol="shingles")
        tf = HashingTF(inputCol="shingles", outputCol="features", numFeatures=1 << 18, binary=True)
        feat = tf.transform(ngr.transform(tok.transform(df.select("accession_number", "cik", "filing_date", "text"))))
        feat = feat.filter(F.size("shingles") > 0).cache()
        lsh = MinHashLSH(inputCol="features", outputCol="hashes", numHashTables=3).fit(feat)
        pairs = (lsh.approxSimilarityJoin(feat, feat, NEAR_DUP_DISTANCE, distCol="dist")
                    .filter((F.col("datasetA.cik") == F.col("datasetB.cik")) &
                            (F.col("datasetA.accession_number") != F.col("datasetB.accession_number")) &
                            (F.struct("datasetA.filing_date", "datasetA.accession_number") >
                             F.struct("datasetB.filing_date", "datasetB.accession_number")))
                    .select(F.col("datasetA.accession_number").alias("accession_number")).distinct()
                    .withColumn("k", F.lit(False)))
        df = df.join(pairs, "accession_number", "left").fillna({"k": True})
        df = drop(df, "k", "3", "near-duplicates")
    else:
        counts["3 near-duplicates"] = 0

    # 5 off-task
    sic_num = F.col("sic").cast("int")
    financial = ~(sic_num.between(6000, 6999)).eqNullSafe(True)
    df = drop(df.withColumn("k", financial & (F.col("tables_kept") > 0)), "k", "5", "off-task")

    # 6 no label
    facts = read_parquet(spark, storage.join(data_root, "curated", "facts"), work_dir)
    labels = build_labels(facts, df.select("cik", "accession_number", "filing_date"))
    df = df.join(labels, "accession_number", "left")
    df = drop(df.withColumn("k", F.col("revenue").isNotNull() & F.col("net_income").isNotNull()),
              "k", "6", "no label")

    # 7 value not in text
    @F.udf(T.BooleanType())
    def values_present(text, revenue, net_income, eps):
        return (value_in_text(revenue, text) and value_in_text(net_income, text)
                and value_in_text(eps, text, kind="eps"))
    df = drop(df.withColumn("k", values_present("text", "revenue", "net_income", "diluted_eps")),
              "k", "7", "value not in text")

    # 8 over budget
    df = drop(df.withColumn("k", F.length("text") <= MAX_TOKENS * 4), "k", "8", "over budget")

    counts["final"] = df.count()
    out = storage.join(data_root, "curated", "releases")
    write_parquet(df.drop("is_amendment"), out, work_dir)
    logging.info("wrote %d curated releases to %s", counts["final"], out)
    removed_pd = pd.concat(removed, ignore_index=True)
    with storage.open_write(storage.join(data_root, "curated", "removed", "removed.parquet")) as f:
        removed_pd.to_parquet(f, index=False)
    logging.info("wrote %d removed releases", len(removed_pd))
    return counts


def report(counts: dict) -> str:
    lines = ["| # | Filter | Removed | Remaining | Why |", "|---|---|---|---|---|"]
    remaining = counts["start"]
    for fid, name, why in FILTERS:
        n = counts.get(f"{fid} {name}", 0)
        remaining -= n
        lines.append(f"| {fid} | {name} | {n:,} | {remaining:,} | {why} |")
    head = f"Start: {counts['start']:,} Item 2.02 8-Ks. Final: {counts['final']:,} labeled releases.\n\n"
    return head + "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--no-near-dup", action="store_true", help="skip MinHash (cut rule if short on time)")
    p.add_argument("--work-dir", default=None, help="local scratch with room for staging")
    args = p.parse_args(argv)

    from .flatten_facts import build_spark
    s = load_settings(require_user_agent=False)
    work = args.work_dir or tempfile.mkdtemp(prefix="ere-curate-")
    spark = build_spark("ere-curate")
    counts = run(spark, s.data_root, work, state_dir=s.state_dir, near_dup=not args.no_near_dup)
    md = report(counts)
    storage.write_bytes(storage.join(s.data_root, "curated", "curation_report.md"), md.encode())
    storage.write_bytes(storage.join(s.data_root, "curated", "curation_report.json"), json.dumps(counts, indent=2).encode())
    print(md)
    spark.stop()


if __name__ == "__main__":
    main()
