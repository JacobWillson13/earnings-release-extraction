"""Step 4 (Fine-tune): QLoRA on Gemma 4 E4B with Unsloth, one run per training-set size.

    ere-train --n 1000 --name lora-1k
    ere-train --n 4000 --name lora-4k
    ere-train --n 16000 --name lora-16k

Training examples are a fixed shuffle of splits/train (seed 13); a run with n examples takes
the first n, so 1k is inside 4k is inside 16k and the runs form a learning curve. The next
200 examples after the largest size are held out to track validation loss. Examples longer
than --max-seq tokens are dropped rather than truncated (truncation would cut the answer).

Outputs: runs/<name>/adapter (LoRA weights + tokenizer), log_history.csv, run.json, copied to
DATA_ROOT/models/<name>/. Run in the training venv (see RUNBOOK, Day 3).
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import time

import pandas as pd

from . import storage
from .config import load_settings

SEED = 13
MAX_N = 16_000
VAL_N = 200


def ordered_train(data_root: str) -> pd.DataFrame:
    """The whole train split in a fixed, reproducible order."""
    df = storage.read_parquet_dir(storage.join(data_root, "splits", "train"),
                                  columns=["accession_number", "cik", "prompt", "target"])
    return df.sort_values("accession_number").sample(frac=1.0, random_state=SEED).reset_index(drop=True)


def select(df: pd.DataFrame, n: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """First n rows for training; a fixed validation block after the largest training size."""
    if n > MAX_N:
        raise ValueError(f"n is capped at {MAX_N:,} so the validation block stays fixed")
    return df.iloc[:n], df.iloc[MAX_N:MAX_N + VAL_N]


def conversations(df: pd.DataFrame) -> list[list[dict]]:
    return [[{"role": "user", "content": p}, {"role": "assistant", "content": t}]
            for p, t in zip(df["prompt"], df["target"])]


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--n", type=int, required=True, help="training examples (1000, 4000, 16000)")
    p.add_argument("--name", required=True, help="run name, e.g. lora-4k")
    p.add_argument("--base", default="unsloth/gemma-4-E4B-it")
    p.add_argument("--epochs", type=float, default=1.0)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--grad-accum", type=int, default=8)
    p.add_argument("--max-seq", type=int, default=6144)
    p.add_argument("--runs-dir", default="runs")
    p.add_argument("--max-steps", type=int, default=-1, help="smoke test: stop after this many steps")
    args = p.parse_args(argv)

    from unsloth import FastModel
    from unsloth.chat_templates import get_chat_template, train_on_responses_only
    from datasets import Dataset
    from trl import SFTConfig, SFTTrainer

    s = load_settings(require_user_agent=False)
    out_dir = os.path.join(args.runs_dir, args.name)
    os.makedirs(out_dir, exist_ok=True)

    model, tokenizer = FastModel.from_pretrained(
        model_name=args.base, max_seq_length=args.max_seq, load_in_4bit=True, full_finetuning=False)
    model = FastModel.get_peft_model(
        model, finetune_vision_layers=False, finetune_language_layers=True,
        finetune_attention_modules=True, finetune_mlp_modules=True,
        r=args.rank, lora_alpha=args.rank, lora_dropout=0, bias="none", random_state=SEED,
        use_gradient_checkpointing="unsloth")
    tokenizer = get_chat_template(tokenizer, chat_template="gemma-4")
    text_tok = getattr(tokenizer, "tokenizer", tokenizer)

    def render(convos):
        texts = [tokenizer.apply_chat_template(c, tokenize=False) for c in convos]
        return [t.removeprefix("<bos>") for t in texts]          # the trainer adds <bos> itself

    df = ordered_train(s.data_root)
    train_df, val_df = select(df, args.n)
    stats = {}
    datasets = {}
    for split_name, part in (("train", train_df), ("val", val_df)):
        texts = render(conversations(part))
        lengths = [len(x) for x in text_tok(texts, add_special_tokens=False)["input_ids"]]
        keep = [t for t, n in zip(texts, lengths) if n <= args.max_seq]
        stats[split_name] = {"examples": len(texts), "kept": len(keep), "dropped_too_long": len(texts) - len(keep),
                             "tokens_mean": sum(lengths) / len(lengths), "tokens_max": max(lengths)}
        datasets[split_name] = Dataset.from_dict({"text": keep})
    logging.info("data: %s", json.dumps(stats))

    import inspect
    import math
    steps = math.ceil(len(datasets["train"]) / (args.batch_size * args.grad_accum) * args.epochs)
    if args.max_steps > 0:
        steps = min(steps, args.max_steps)
    config = dict(
        dataset_text_field="text",
        per_device_train_batch_size=args.batch_size, gradient_accumulation_steps=args.grad_accum,
        per_device_eval_batch_size=args.batch_size,
        num_train_epochs=args.epochs, max_steps=args.max_steps,
        learning_rate=args.lr, lr_scheduler_type="linear",
        optim="adamw_8bit", weight_decay=0.001, seed=SEED,
        logging_steps=5, eval_strategy="steps", eval_steps=max(10, steps // 10),
        save_strategy="no", output_dir=os.path.join(out_dir, "checkpoints"), report_to="none")
    # TRL/Transformers 5 renamed max_seq_length -> max_length and folded warmup_ratio into warmup_steps.
    params = inspect.signature(SFTConfig.__init__).parameters
    config["max_length" if "max_length" in params else "max_seq_length"] = args.max_seq
    config["warmup_ratio" if "warmup_ratio" in params else "warmup_steps"] = 0.03
    logging.info("about %d optimizer steps", steps)
    trainer = SFTTrainer(model=model, tokenizer=tokenizer,
                         train_dataset=datasets["train"], eval_dataset=datasets["val"],
                         args=SFTConfig(**config))
    trainer = train_on_responses_only(trainer, instruction_part="<|turn>user\n", response_part="<|turn>model\n")

    t0 = time.time()
    result = trainer.train()
    minutes = (time.time() - t0) / 60
    final_eval = trainer.evaluate()

    adapter_dir = os.path.join(out_dir, "adapter")
    model.save_pretrained(adapter_dir)
    tokenizer.save_pretrained(adapter_dir)
    pd.DataFrame(trainer.state.log_history).to_csv(os.path.join(out_dir, "log_history.csv"), index=False)
    run = {"name": args.name, "n": args.n, "base": args.base, "seed": SEED, "epochs": args.epochs,
           "lr": args.lr, "rank": args.rank, "alpha": args.rank, "batch_size": args.batch_size,
           "grad_accum": args.grad_accum, "max_seq": args.max_seq, "quantization": "4-bit (QLoRA)",
           "data": stats, "train_minutes": round(minutes, 1), "train_loss": result.training_loss,
           "eval_loss": final_eval.get("eval_loss"), "steps": trainer.state.global_step}
    with open(os.path.join(out_dir, "run.json"), "w") as f:
        json.dump(run, f, indent=2)
    dest = storage.join(s.data_root, "models", args.name)
    storage.copy_dir_to(adapter_dir, storage.join(dest, "adapter"))
    for fname in ("log_history.csv", "run.json"):
        with open(os.path.join(out_dir, fname), "rb") as f:
            storage.write_bytes(storage.join(dest, fname), f.read())
    logging.info("done in %.1f min; adapter at %s", minutes, storage.join(dest, "adapter"))
    print(json.dumps(run, indent=2))


if __name__ == "__main__":
    main()
