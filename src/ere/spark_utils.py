"""Spark reads/writes that work with or without the GCS connector.

With SPARK_GCS_CONNECTOR_JAR set, Spark reads and writes gs:// directly. Without it, remote
Parquet is staged through a local work directory (slower, but nothing else changes).
"""
from __future__ import annotations

import hashlib
import os
import shutil

import fsspec

from . import storage


def has_gcs_connector() -> bool:
    return bool(os.environ.get("SPARK_GCS_CONNECTOR_JAR"))


def _staging(work_dir: str, url: str) -> str:
    return os.path.join(work_dir, "stage-" + hashlib.md5(url.encode()).hexdigest()[:10])


def read_parquet(spark, url: str, work_dir: str):
    if storage.is_remote(url) and not has_gcs_connector():
        local = _staging(work_dir, url)
        if not os.path.exists(local):
            fs, path = fsspec.core.url_to_fs(url)
            fs.get(path.rstrip("/") + "/", local, recursive=True)
        return spark.read.parquet(local)
    return spark.read.parquet(url)


def write_parquet(df, url: str, work_dir: str, partition_by: list[str] | None = None) -> None:
    writer = df.write.mode("overwrite")
    if partition_by:
        writer = writer.partitionBy(*partition_by)
    if storage.is_remote(url) and not has_gcs_connector():
        local = _staging(work_dir, url) + "-out"
        shutil.rmtree(local, ignore_errors=True)
        writer.parquet(local)
        # Overwrite means overwrite: clear the destination first. Uploading on top of an
        # earlier write would leave its part files in place and duplicate every row.
        storage.remove_dir(url)
        storage.put_dir(local, url)
        shutil.rmtree(local, ignore_errors=True)
    else:
        writer.parquet(url)
