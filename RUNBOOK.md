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
uv sync --extra spark --extra dev --extra notebooks
cp .env.example .env        # set SEC_USER_AGENT, DATA_ROOT=gs://YOUR_BUCKET/ere, GCP_PROJECT
uv run pytest -q            # 37 tests, about 20 s (one starts a local Spark)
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

Then run the first cell block of `notebooks/DSA508_Project2_Notebook.ipynb`. This connector setup has not been
tested on the DGX Spark (ARM64). If it fights you past noon, fall back to Dataproc Serverless
for the curation job, as the plan says.

## Day 2: pack, upload, curate, split

Uploading 122,800 small files to GCS runs at about one object per second (about 38 hours).
So the raw releases are packed byte-for-byte into ~60 Parquet files first. The per-file tree
stays on the Corsair as the crawl's landing zone; the cloud copy of the raw data is the packed Parquet.

Run steps 1 to 5 with `DATA_ROOT` still set to the LOCAL folder (`~/ere-data`).

```bash
# 1. New code
cd ~/earnings-release-extraction
uv sync --extra spark --extra dev --extra notebooks
grep DATA_ROOT .env                                  # must still be ~/ere-data (or $HOME/ere-data)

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

Then switch `.env` to the bucket and run the Spark jobs against it (do NOT pass `--work-dir`; let each run default to a fresh temp dir so `read_parquet` never reuses a stale `stage-*` cache):

```bash
sed -i 's#^DATA_ROOT=.*#DATA_ROOT=gs://jw-ere-dsa508/ere#' .env
sed -i 's#^GCP_PROJECT=.*#GCP_PROJECT=ere-dsa508-jw#' .env
uv run ere-curate                           # PySpark: parse, label, filters 1-8, counts table
uv run ere-split                            # train/test Parquet in gs://jw-ere-dsa508/ere/splits/
```

`ere-curate` stages the Parquet it reads in a fresh temporary directory (unless `SPARK_GCS_CONNECTOR_JAR` is set) and writes
`curated/releases`, `curated/removed` and `curated/curation_report.md` back to the bucket.
If short on time, add `--no-near-dup` (cut rule).

## Not verified from the build environment

The code was tested against fixture files that mirror EDGAR's formats, but the build machine
could not reach SEC or GCS. Steps 2 to 4 above are the real-world check: if the smoke test in
step 4 produces `ok` exhibits in your bucket, the crawl is ready to run overnight.

## Day 3: baseline, training environment, smoke tests (Corsair, RTX 3090)

One GPU job at a time. Run everything from the repo folder so `.env` is picked up.

### 1. Regex baseline (main venv, about a minute)

```bash
cd ~/earnings-release-extraction
uv run ere-eval predict --system regex --name regex-v2
uv run ere-eval score regex-v2
```

This is the first look at the scorer on real data. Expect a low record accuracy; the point is
the number the model has to beat.

### 2. Training environment (separate venv; about 10 minutes)

Unsloth pins its own torch/transformers stack, so it gets its own venv instead of the
pipeline's.

```bash
uv venv ~/ere-train --python 3.12
source ~/ere-train/bin/activate
uv pip install unsloth
uv pip install -e ~/earnings-release-extraction
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

If a model download asks for a token: `hf auth login` (read token from huggingface.co/settings/tokens).

### 3. Base model smoke test (20 test records, a few minutes including the download)

```bash
cd ~/earnings-release-extraction && source ~/ere-train/bin/activate
ere-eval predict --system hf --name base-smoke --limit 20 --batch-size 4
ere-eval score base-smoke --limit 20
```

### 4. Training smoke test (20 optimizer steps)

```bash
ere-train --n 1000 --name smoke --max-steps 20 2>&1 | tee ~/train-smoke.log
```

In a second terminal: `watch -n 2 nvidia-smi` for VRAM. Check in the log: the `data:` line
(token lengths, how many examples were too long), the loss falling, and seconds per step.
Those set the batch size and how long the 1k/4k/16k runs will take.

### 5. Full runs (after the smoke tests look right)

Download each `gs://` adapter into its own fresh local folder first (`infer.py` caches remote adapters by last path component, so passing `.../lora-*/adapter` directly would collide on `/tmp/ere-adapters/adapter`):

```bash
ere-eval predict --system hf --name base-e4b --batch-size 4 2>&1 | tee ~/eval-base.log
ere-train --n 1000  --name lora-1k  2>&1 | tee ~/train-1k.log
ere-train --n 4000  --name lora-4k  2>&1 | tee ~/train-4k.log
ere-train --n 16000 --name lora-16k 2>&1 | tee ~/train-16k.log
for run in lora-1k lora-4k lora-16k; do
  mkdir -p /tmp/ere-eval-$run
  gcloud storage cp -r "gs://jw-ere-dsa508/ere/models/$run/adapter/*" "/tmp/ere-eval-$run/"
  ere-eval predict --system hf --name "$run" --adapter "/tmp/ere-eval-$run" --batch-size 4
done
ere-eval score base-e4b lora-1k lora-4k lora-16k regex-v2
```

`predict` resumes if interrupted: rerun the same command.
