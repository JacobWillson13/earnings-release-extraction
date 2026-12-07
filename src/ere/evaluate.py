"""Step 5 (Evaluate): run each system on the test split, then score them side by side.

    ere-eval predict --system regex --name regex
    ere-eval predict --system hf --name base-e4b                              (training venv, GPU)
    ere-eval predict --system hf --name lora-4k --adapter gs://BUCKET/ere/models/lora-4k/adapter
    ere-eval predict --system gemini --name gemini --model MODEL_ID           (reference only)
    ere-eval score regex base-e4b lora-1k lora-4k lora-16k

Predictions are appended to STATE_DIR/eval/<name>/predictions.jsonl as they are produced, so an
interrupted run resumes where it stopped. They are copied to DATA_ROOT/eval/<name>/ every
few hundred records and at the end. `score` reads them from DATA_ROOT and writes
DATA_ROOT/eval/report.md, report.json and one scored CSV per system for error analysis.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import time

import pandas as pd

from . import scoring, storage
from .config import load_settings

UPLOAD_EVERY = 200


def load_test(data_root: str, limit: int | None = None) -> pd.DataFrame:
    df = storage.read_parquet_dir(storage.join(data_root, "splits", "test"))
    df = df.sort_values("accession_number").reset_index(drop=True)
    return df.head(limit) if limit else df


def _local_preds(state_dir: str, name: str) -> str:
    path = os.path.join(state_dir, "eval", name, "predictions.jsonl")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    return path


def _done(path: str) -> set[str]:
    if not os.path.exists(path):
        return set()
    done = set()
    with open(path) as f:
        for line in f:
            try:
                done.add(json.loads(line)["accession_number"])
            except (json.JSONDecodeError, KeyError):
                continue                                   # torn last line from an interrupted run
    return done


def _sync(local: str, data_root: str, name: str, meta: dict) -> None:
    with open(local, "rb") as f:
        storage.write_bytes(storage.join(data_root, "eval", name, "predictions.jsonl"), f.read())
    storage.write_bytes(storage.join(data_root, "eval", name, "run.json"), json.dumps(meta, indent=2).encode())


def _predictor(args):
    """Returns (batch_fn, batch_size, meta). batch_fn maps a list of prompts to a list of outputs."""
    if args.system == "regex":
        from .baseline import predict
        return (lambda prompts: [predict(p) for p in prompts]), 256, {"system": "regex"}
    if args.system == "hf":
        from . import infer
        model, tok = infer.load(args.model or infer.BASE_MODEL, args.adapter)
        meta = {"system": "hf", "base": args.model or infer.BASE_MODEL, "adapter": args.adapter,
                "decoding": "greedy", "max_new_tokens": infer.MAX_NEW_TOKENS}
        return (lambda prompts: infer.generate(model, tok, prompts)), args.batch_size, meta
    if args.system == "gemini":
        if not args.model:
            raise SystemExit("--model is required for gemini (the model ID shown in Vertex AI)")
        from concurrent.futures import ThreadPoolExecutor

        from google import genai
        from google.genai import types
        client = genai.Client(vertexai=True, project=os.environ["GOOGLE_CLOUD_PROJECT"],
                              location=os.environ.get("GEMINI_LOCATION", "global"))
        cfg = types.GenerateContentConfig(temperature=0, response_mime_type="application/json")

        def one(prompt):
            for attempt in range(5):
                try:
                    return client.models.generate_content(model=args.model, contents=prompt, config=cfg).text
                except Exception as e:                         # rate limits: back off and retry
                    logging.warning("gemini retry %d: %s", attempt + 1, e)
                    time.sleep(2 ** attempt * 5)
            return ""
        pool = ThreadPoolExecutor(8)
        return (lambda prompts: list(pool.map(one, prompts))), 32, {"system": "gemini", "model": args.model}
    raise SystemExit(f"unknown system {args.system}")


def predict(args) -> None:
    s = load_settings(require_user_agent=False)
    test = load_test(s.data_root, args.limit)
    local = _local_preds(s.state_dir, args.name)
    done = _done(local)
    todo = test[~test["accession_number"].isin(done)]
    logging.info("%s: %d test records, %d already done, %d to run", args.name, len(test), len(done), len(todo))
    fn, batch_size, meta = _predictor(args)
    meta.update({"name": args.name, "limit": args.limit})
    t0, n, since_sync = time.time(), 0, 0
    with open(local, "a") as f:
        for i in range(0, len(todo), batch_size):
            chunk = todo.iloc[i:i + batch_size]
            start = time.time()
            outputs = fn(chunk["prompt"].tolist())
            per = (time.time() - start) / max(len(chunk), 1)
            for acc, out in zip(chunk["accession_number"], outputs):
                f.write(json.dumps({"accession_number": acc, "output": out, "seconds": round(per, 3)}) + "\n")
            f.flush()
            n += len(chunk)
            since_sync += len(chunk)
            rate = n / (time.time() - t0)
            logging.info("%s: %d/%d  %.2f rec/s  eta %.0f min", args.name, n, len(todo), rate,
                         (len(todo) - n) / rate / 60 if rate else 0)
            if since_sync >= UPLOAD_EVERY:
                _sync(local, s.data_root, args.name, meta)
                since_sync = 0
    _sync(local, s.data_root, args.name, meta)
    logging.info("%s: done, predictions at %s", args.name, storage.join(s.data_root, "eval", args.name))


def read_predictions(data_root: str, name: str) -> pd.DataFrame:
    raw = storage.read_bytes(storage.join(data_root, "eval", name, "predictions.jsonl")).decode()
    rows = []
    for line in raw.splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return pd.DataFrame(rows).drop_duplicates("accession_number", keep="last")


def score(args) -> None:
    s = load_settings(require_user_agent=False)
    test = load_test(s.data_root, args.limit)
    summaries, scored = {}, {}
    for name in args.names:
        sc = scoring.score_frame(read_predictions(s.data_root, name), test)
        scored[name] = sc
        summaries[name] = scoring.summarize(sc)
        with storage.open_write(storage.join(s.data_root, "eval", name, "scored.csv")) as f:
            f.write(sc.to_csv(index=False).encode())
    ref = args.names[0]
    comparisons = {f"{ref} -> {n}": scoring.compare(scored[ref], scored[n]) for n in args.names[1:]}
    md = scoring.report_markdown(summaries, comparisons)
    storage.write_bytes(storage.join(s.data_root, "eval", "report.md"), md.encode())
    storage.write_bytes(storage.join(s.data_root, "eval", "report.json"),
                        json.dumps({"systems": summaries, "comparisons": comparisons}, indent=2).encode())
    print(md)


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    pp = sub.add_parser("predict")
    pp.add_argument("--system", required=True, choices=["regex", "hf", "gemini"])
    pp.add_argument("--name", required=True, help="folder name for this run, e.g. lora-4k")
    pp.add_argument("--model", default=None, help="hf: base model (default Gemma 4 E4B it); gemini: model ID")
    pp.add_argument("--adapter", default=None, help="hf: LoRA adapter dir, local or gs://")
    pp.add_argument("--batch-size", type=int, default=4)
    pp.add_argument("--limit", type=int, default=None, help="first N test records (quick checks)")
    ps = sub.add_parser("score")
    ps.add_argument("names", nargs="+", help="run names; the first is the reference for paired comparisons")
    ps.add_argument("--limit", type=int, default=None)
    args = p.parse_args(argv)
    predict(args) if args.cmd == "predict" else score(args)


if __name__ == "__main__":
    main()
