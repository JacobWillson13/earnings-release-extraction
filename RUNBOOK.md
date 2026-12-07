# Runbook

Run everything that talks to SEC from ONE machine (the DGX Spark). SEC's 10 requests/second limit
applies across all your machines combined.

## Tonight: land the data and start the crawl (about 1.5 hours of hands-on time)

### 0. One-time setup on the DGX Spark

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh          # uv
sudo apt-get install -y openjdk-17-jre-headless tmux     # Java for PySpark, tmux for the long run
gcloud auth login
gcloud auth application-default login                    # gcsfs and Spark use these credentials
gcloud config set project YOUR_GCP_PROJECT
gcloud storage buckets create gs://YOUR_BUCKET --location=us-east1 --uniform-bucket-level-access
```

### 1. Repo and environment

```bash
unzip earnings-release-extraction.zip && cd earnings-release-extraction
uv sync --extra spark --extra dev
cp .env.example .env        # set SEC_USER_AGENT, DATA_ROOT=gs://YOUR_BUCKET/ere, GCP_PROJECT
uv run pytest -q            # 19 tests, about 15 s (one starts a local Spark)
```

### 2. Land the bulk archives

```bash
uv run ere-land-bulk
```

Downloads `submissions.zip` and `companyfacts.zip` straight into
`gs://YOUR_BUCKET/ere/raw/<name>/dt=YYYY-MM-DD/`. Both are multi-GB; expect tens of minutes.

### 3. Build the release index and check the count

```bash
uv run ere-release-index
```

Read the last lines. You want `Raw-record bar for the class: 100,000. OK.` and a crawl estimate of
roughly 9 to 10 hours. If it says UNDER, rerun with an earlier start: `uv run ere-release-index --start-date 2022-01-01`.

### 4. Smoke test the crawler (5 minutes)

```bash
uv run ere-crawl --limit 50
gcloud storage ls -r gs://YOUR_BUCKET/ere/raw/filings/8k | head -20
grep -c '"status": "ok"' state/manifest.jsonl
```

Most of the 50 should be `ok`. A few `no_ex99` or `pdf_only` are normal (the company attached
no HTML press release). If you see 403s in the log, fix `SEC_USER_AGENT` before going further.

### 5. Start the full crawl overnight

```bash
tmux new -s crawl
uv run ere-crawl
# detach: Ctrl-b then d.  Reattach later: tmux attach -t crawl
tail -f state/crawl.log      # progress line every 30 s with an ETA
```

Safe to stop with Ctrl-C and restart with the same command: it skips finished filings and retries
anything marked `error`. The checkpoint is `state/manifest.jsonl`, synced to
`gs://YOUR_BUCKET/ere/raw/filings/manifest.jsonl` every 10 minutes.

### 6. Optional, same night: flatten company facts with PySpark

This never touches SEC, so it can run beside the crawl. Point `--work-dir` at a disk with room for
the ZIP and the Parquet output (tens of GB).

```bash
tmux new -s facts
uv run --extra spark ere-flatten-facts --work-dir /path/with/space/ere-facts
```

Output: `gs://YOUR_BUCKET/ere/curated/facts/filed_year=YYYY/*.parquet`, one row per XBRL fact, with
`period_type` (instant, quarter, ytd_6m, ytd_9m, annual, other) derived from the fact's own dates.

## Day 2 morning: let Spark read gs:// directly

The flattener stages locally and uploads, so it needs no connector. Curation reads the exhibits
from GCS, so give Spark the Hadoop 3 GCS connector:

```bash
sudo mkdir -p /opt/spark-jars
sudo curl -L -o /opt/spark-jars/gcs-connector-hadoop3-latest.jar \
  https://storage.googleapis.com/hadoop-lib/gcs/gcs-connector-hadoop3-latest.jar
echo 'SPARK_GCS_CONNECTOR_JAR=/opt/spark-jars/gcs-connector-hadoop3-latest.jar' >> .env
```

Then run the first cell block of `notebooks/02_curate.ipynb`. This connector setup has not been
tested on the DGX Spark (ARM64). If it fights you past noon, fall back to Dataproc Serverless
for the curation job, as the plan says.

## Day 2: pack, upload, curate, split

Uploading 122,800 small files to GCS runs at about one object per second (about 38 hours).
So the raw releases are packed byte-for-byte into ~60 Parquet files first. The per-file tree
stays on the Corsair as the crawl's landing zone; the cloud copy of the raw data is the packed Parquet.

Run steps 1 to 5 with `DATA_ROOT` still set to the LOCAL folder (`/home/jake/ere-data`).

```bash
# 1. New code
cd ~/earnings-release-extraction
unzip -o ~/Downloads/earnings-release-extraction.zip -d ~
uv sync --extra spark --extra dev
grep DATA_ROOT .env                                  # must still be /home/jake/ere-data

# 2. Remove the small files the slow upload already put in the bucket (deletes are free)
gcloud storage rm -r gs://jw-ere-dsa508/ere/raw/filings/8k

# 3. Re-flatten facts as one file per year (about 2 minutes)
rm -rf ~/ere-data/curated/facts
uv run ere-flatten-facts --work-dir ~/ere-facts

# 4. Pack the raw releases into Parquet (a few minutes)
uv run ere-pack-raw

# 5. Upload everything except the per-file tree
gcloud storage rsync -r -x '^raw/filings/8k/' ~/ere-data gs://jw-ere-dsa508/ere
gcloud storage ls gs://jw-ere-dsa508/ere/raw/releases | wc -l     # matches the shard count printed in step 4
```

Then switch `.env` to the bucket and run the Spark jobs against it:

```bash
sed -i 's#^DATA_ROOT=.*#DATA_ROOT=gs://jw-ere-dsa508/ere#' .env
sed -i 's#^GCP_PROJECT=.*#GCP_PROJECT=ere-dsa508-jw#' .env
uv run ere-curate --work-dir ~/ere-work     # PySpark: parse, label, filters 1-8, counts table
uv run ere-split --work-dir ~/ere-work      # train/test Parquet in gs://jw-ere-dsa508/ere/splits/
```

`ere-curate` stages the Parquet it reads in `--work-dir` (no Spark GCS connector needed) and writes
`curated/releases`, `curated/removed` and `curated/curation_report.md` back to the bucket.
If short on time, add `--no-near-dup` (cut rule).

## Not verified from the build environment

The code was tested against fixture files that mirror EDGAR's formats, but the build machine
could not reach SEC or GCS. Steps 2 to 4 above are the real-world check: if the smoke test in
step 4 produces `ok` exhibits in your bucket, the crawl is ready to run overnight.
