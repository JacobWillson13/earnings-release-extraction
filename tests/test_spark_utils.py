"""write_parquet to a remote URL must replace the destination, not add to it."""
import fsspec

from ere import spark_utils, storage


def test_remote_write_replaces_old_files(tmp_path):
    from ere.flatten_facts import build_spark
    url = "memory://bucket/ere/curated/releases"
    fs = fsspec.filesystem("memory")
    storage.write_bytes(url + "/part-00000-OLDRUN-c000.parquet", b"stale")
    spark = build_spark("test", master="local[1]")
    try:
        df = spark.createDataFrame([(1,), (2,)], "x int")
        spark_utils.write_parquet(df, url, str(tmp_path))
        names = [p.rsplit("/", 1)[-1] for p in fs.find("/bucket/ere/curated/releases")]
        assert not any("OLDRUN" in n for n in names)
        assert any(n.endswith(".parquet") for n in names)
        local = tmp_path / "check"
        storage.get_dir(url, str(local))
        assert sorted(r.x for r in spark.read.parquet(str(local)).collect()) == [1, 2]
    finally:
        spark.stop()
        fs.rm("/bucket", recursive=True)
