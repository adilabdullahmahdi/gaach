"""Fine-tune a transformer classifier (BanglaBERT, XLM-R, MuRIL, ...).

Example:
    python src/train_transformer.py --model csebuetnlp/banglabert
    python src/train_transformer.py --model xlm-roberta-base --epochs 1 --max-train-samples 512 --batch 4 --max_len 128
    python src/train_transformer.py --model xlm-roberta-base --tag xlm-roberta-base-smoke64 --epochs 1 --max-train-samples 64 --max-dev-samples 128 --max-devtest-samples 128 --batch 4 --max_len 64
"""
import argparse
import json
import math

import numpy as np
import pandas as pd
import torch
from datasets import Dataset
from transformers import (AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding, Trainer,
                          TrainingArguments)

from data import ID2LABEL, LABEL2ID, OUTPUT_DIR, ROOT, load_split
from metrics import defense_score, print_report

REPORTS = ROOT / "reports"
LOGITS = REPORTS / "logits"


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="csebuetnlp/banglabert")
    p.add_argument("--tag", help="Output tag; defaults to the model name.")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--max_len", type=int, default=256)
    p.add_argument("--max-train-samples", type=int, default=0,
                   help="Stratified subset of train. 0 keeps every training row.")
    p.add_argument("--max-dev-samples", type=int, default=0,
                   help="Stratified subset of dev for quick runs. 0 keeps every dev row.")
    p.add_argument("--max-devtest-samples", type=int, default=0,
                   help="Subset of devtest for quick runs. 0 keeps every devtest row.")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def stratified_sample(df: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    """Keep about n rows, with each label's share close to the full training set."""
    if n <= 0 or n >= len(df):
        return df.reset_index(drop=True)
    parts = []
    for _, group in df.groupby("label"):
        k = min(len(group), max(1, int(round(len(group) * n / len(df)))))
        parts.append(group.sample(k, random_state=seed))
    out = pd.concat(parts, ignore_index=True)
    if len(out) > n:
        out = out.sample(n, random_state=seed)
    return out.sample(frac=1, random_state=seed).reset_index(drop=True)


def main() -> None:
    args = parse_args()
    tag = args.tag or args.model.split("/")[-1]
    train, dev, devtest = load_split("train"), load_split("dev"), load_split("devtest")
    train = stratified_sample(train, args.max_train_samples, args.seed)
    dev = stratified_sample(dev, args.max_dev_samples, args.seed)
    if 0 < args.max_devtest_samples < len(devtest):
        devtest = devtest.sample(args.max_devtest_samples, random_state=args.seed).reset_index(drop=True)
    print(f"train rows: {len(train)}  dev rows: {len(dev)}  devtest rows: {len(devtest)}  "
          f"epochs: {args.epochs}  batch: {args.batch}  max_len: {args.max_len}")

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model, num_labels=4, id2label=ID2LABEL, label2id=LABEL2ID)

    def encode(df: pd.DataFrame) -> Dataset:
        cols = {"text": df["text"].tolist()}
        if "label" in df:
            cols["labels"] = df["label"].tolist()
        ds = Dataset.from_dict(cols)
        return ds.map(lambda b: tok(b["text"], truncation=True, max_length=args.max_len),
                      batched=True, remove_columns=["text"])

    train_ds, dev_ds, devtest_ds = encode(train), encode(dev), encode(devtest)

    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        return defense_score(labels, logits.argmax(-1), dev["form"].values)

    # One epoch has a single checkpoint, so skip the extra save and the
    # in-trainer eval. Dev metrics are computed once, just before the logits are written.
    quick = args.epochs == 1
    warmup_steps = math.ceil(len(train_ds) / args.batch * args.epochs * 0.1)
    targs = TrainingArguments(
        output_dir=str(ROOT / "checkpoints" / tag),
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        per_device_train_batch_size=args.batch,
        per_device_eval_batch_size=32,
        weight_decay=0.01,
        warmup_steps=warmup_steps,
        eval_strategy="no" if quick else "epoch",
        save_strategy="no" if quick else "epoch",
        save_total_limit=1,
        load_best_model_at_end=not quick,
        metric_for_best_model="defense_score",
        fp16=torch.cuda.is_available(),
        seed=args.seed,
        report_to="none",
        logging_steps=20,
    )
    trainer = Trainer(model=model, args=targs, train_dataset=train_ds, eval_dataset=dev_ds,
                      data_collator=DataCollatorWithPadding(tok), compute_metrics=compute_metrics)
    trainer.train()

    print("=== dev ===")
    dev_logits = trainer.predict(dev_ds).predictions
    scores = print_report(dev["label"], dev_logits.argmax(-1), dev["form"])

    OUTPUT_DIR.mkdir(exist_ok=True)
    REPORTS.mkdir(exist_ok=True)
    LOGITS.mkdir(parents=True, exist_ok=True)
    for folder in (OUTPUT_DIR, LOGITS):
        np.save(folder / f"dev_logits_{tag}.npy", dev_logits)  # for threshold tuning / ensembling
    test_logits = trainer.predict(devtest_ds).predictions
    for folder in (OUTPUT_DIR, LOGITS):
        np.save(folder / f"devtest_logits_{tag}.npy", test_logits)
    out = OUTPUT_DIR / f"devtest_predictions_{tag}.csv"
    pd.DataFrame({"id": devtest["id"], "label": test_logits.argmax(-1)}).to_csv(out, index=False)
    summary = {
        "model": args.model,
        "tag": tag,
        "epochs": args.epochs,
        "lr": args.lr,
        "batch": args.batch,
        "max_len": args.max_len,
        "max_train_samples": args.max_train_samples,
        "train_rows": len(train),
        "dev_rows": len(dev),
        "devtest_rows": len(devtest),
        "seed": args.seed,
        "avg_f1": scores["avg_f1"],
        "usr": scores["usr"],
        "defense_score": scores["defense_score"],
        "per_form": {k: v for k, v in scores.items() if k.startswith("f1_")},
        "files": {
            "dev_logits": f"reports/logits/dev_logits_{tag}.npy",
            "devtest_logits": f"reports/logits/devtest_logits_{tag}.npy",
            "devtest_predictions": f"outputs/devtest_predictions_{tag}.csv",
        },
    }
    result_path = REPORTS / f"transformer_{tag}.json"
    result_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"wrote {out}")
    print(f"wrote {result_path}")


if __name__ == "__main__":
    main()
