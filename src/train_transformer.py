"""Fine-tune a transformer classifier (BanglaBERT, XLM-R, MuRIL, ...).

Example:
    python src/train_transformer.py --model csebuetnlp/banglabert
    python src/train_transformer.py --model xlm-roberta-base --epochs 4
"""
import argparse

import numpy as np
import pandas as pd
import torch
from datasets import Dataset
from transformers import (AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding, Trainer,
                          TrainingArguments)

from data import ID2LABEL, LABEL2ID, OUTPUT_DIR, ROOT, load_split
from metrics import defense_score, print_report


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="csebuetnlp/banglabert")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--max_len", type=int, default=256)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    tag = args.model.split("/")[-1]
    train, dev, devtest = load_split("train"), load_split("dev"), load_split("devtest")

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

    targs = TrainingArguments(
        output_dir=str(ROOT / "checkpoints" / tag),
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        per_device_train_batch_size=args.batch,
        per_device_eval_batch_size=args.batch * 2,
        weight_decay=0.01,
        warmup_ratio=0.1,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        load_best_model_at_end=True,
        metric_for_best_model="defense_score",
        fp16=torch.cuda.is_available(),
        seed=args.seed,
        report_to="none",
    )
    trainer = Trainer(model=model, args=targs, train_dataset=train_ds, eval_dataset=dev_ds,
                      data_collator=DataCollatorWithPadding(tok), compute_metrics=compute_metrics)
    trainer.train()

    print("=== dev ===")
    dev_logits = trainer.predict(dev_ds).predictions
    print_report(dev["label"], dev_logits.argmax(-1), dev["form"])

    OUTPUT_DIR.mkdir(exist_ok=True)
    np.save(OUTPUT_DIR / f"dev_logits_{tag}.npy", dev_logits)  # for threshold tuning / ensembling
    test_logits = trainer.predict(devtest_ds).predictions
    np.save(OUTPUT_DIR / f"devtest_logits_{tag}.npy", test_logits)
    out = OUTPUT_DIR / f"devtest_predictions_{tag}.csv"
    pd.DataFrame({"id": devtest["id"], "label": test_logits.argmax(-1)}).to_csv(out, index=False)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
