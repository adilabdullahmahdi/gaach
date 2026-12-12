"""Fast CPU baseline: character n-gram TF-IDF + logistic regression.

Char n-grams work across Bangla script, romanized and code-mixed text without a tokenizer.
`--analyzer word` gives a word 1-2 gram variant (tag `tfidf_word`), useful as a second ensemble member.

Saves dev/devtest log-probabilities as outputs/{dev,devtest}_logits_<tag>.npy for threshold tuning
and ensembling (src/threshold.py, src/ensemble.py).
"""
import argparse

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from data import OUTPUT_DIR, load_split
from metrics import print_report


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--analyzer", choices=["char_wb", "word"], default="char_wb")
    args = p.parse_args()
    tag = "tfidf" if args.analyzer == "char_wb" else "tfidf_word"

    train, dev, devtest = load_split("train"), load_split("dev"), load_split("devtest")

    if args.analyzer == "char_wb":
        vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True, max_features=300_000)
    else:
        vec = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=300_000,
                              token_pattern=r"(?u)[^\s\.,!?;:।\"'()\[\]{}]+")
    model = make_pipeline(vec, LogisticRegression(max_iter=2000, C=5.0, class_weight="balanced"))
    model.fit(train["text"], train["label"])

    print("=== dev ===")
    print_report(dev["label"], model.predict(dev["text"]), dev["form"])

    OUTPUT_DIR.mkdir(exist_ok=True)
    np.save(OUTPUT_DIR / f"dev_logits_{tag}.npy", model.predict_log_proba(dev["text"]))
    np.save(OUTPUT_DIR / f"devtest_logits_{tag}.npy", model.predict_log_proba(devtest["text"]))
    out = OUTPUT_DIR / f"devtest_predictions_{tag}.csv"
    pd.DataFrame({"id": devtest["id"], "label": model.predict(devtest["text"])}).to_csv(out, index=False)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
