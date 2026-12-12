"""Fast CPU baseline: character n-gram TF-IDF + logistic regression.

Char n-grams work across Bangla script, romanized and code-mixed text without a tokenizer.
The optional word analyzer is a second ensemble member. Char settings are selected on dev.
Saves log-probabilities for threshold tuning and probability outputs with the run report.
"""
import argparse
import json

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from data import OUTPUT_DIR, ROOT, load_split
from metrics import defense_score, print_report

REPORTS = ROOT / "reports"
LOGITS = REPORTS / "logits"

GRID = [
    ((2, 4), 1.0, "balanced"),
    ((2, 5), 1.0, "balanced"),
    ((2, 5), 5.0, "balanced"),
    ((3, 5), 1.0, "balanced"),
    ((2, 5), 1.0, None),
    ((2, 4), 5.0, None),
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--analyzer", choices=["char_wb", "word"], default="char_wb")
    args = parser.parse_args()
    tag = "tfidf" if args.analyzer == "char_wb" else "tfidf_word"

    train, dev, devtest = load_split("train"), load_split("dev"), load_split("devtest")
    y_dev = dev["label"]

    if args.analyzer == "word":
        vec = TfidfVectorizer(
            analyzer="word",
            ngram_range=(1, 2),
            min_df=2,
            sublinear_tf=True,
            max_features=300_000,
            token_pattern=r"(?u)[^\s\.,!?;:।\"'()\[\]{}]+",
        )
        x_train = vec.fit_transform(train["text"])
        clf = LogisticRegression(max_iter=2000, C=5.0, class_weight="balanced")
        clf.fit(x_train, train["label"])

        print("=== dev ===")
        print_report(y_dev, clf.predict(vec.transform(dev["text"])), dev["form"])
        OUTPUT_DIR.mkdir(exist_ok=True)
        np.save(OUTPUT_DIR / f"dev_logits_{tag}.npy", clf.predict_log_proba(vec.transform(dev["text"])))
        test_pred = clf.predict(vec.transform(devtest["text"]))
        np.save(OUTPUT_DIR / f"devtest_logits_{tag}.npy", clf.predict_log_proba(vec.transform(devtest["text"])))
        out = OUTPUT_DIR / f"devtest_predictions_{tag}.csv"
        pd.DataFrame({"id": devtest["id"], "label": test_pred}).to_csv(out, index=False)
        print(f"wrote {out}")
        return

    y_train = train["label"]
    best = None
    rows = []
    cached = {}
    print(f"{'ngram':>10} {'C':>6} {'class_weight':>14} {'avg_f1':>8} {'usr':>8} {'defense':>8}")
    for ngram, c, class_weight in GRID:
        if ngram not in cached:
            vec = TfidfVectorizer(
                analyzer="char_wb", ngram_range=ngram, min_df=2, sublinear_tf=True, max_features=150_000,
            )
            cached[ngram] = (vec, vec.fit_transform(train["text"]), vec.transform(dev["text"]))
        vec, x_train, x_dev = cached[ngram]
        clf = LogisticRegression(max_iter=400, C=c, class_weight=class_weight)
        clf.fit(x_train, y_train)
        pred = clf.predict(x_dev)
        scores = defense_score(y_dev, pred, dev["form"])
        weight_name = class_weight or "none"
        print(f"{str(ngram):>10} {c:6.1f} {weight_name:>14} {scores['avg_f1']:8.4f} "
              f"{scores['usr']:8.4f} {scores['defense_score']:8.4f}", flush=True)
        rows.append({
            "ngram": list(ngram),
            "C": c,
            "class_weight": class_weight,
            "avg_f1": scores["avg_f1"],
            "usr": scores["usr"],
            "defense_score": scores["defense_score"],
        })
        if best is None or scores["defense_score"] > best["scores"]["defense_score"]:
            best = {"ngram": ngram, "C": c, "class_weight": class_weight, "vec": vec, "clf": clf, "scores": scores}

    print(f"\nbest: ngram={best['ngram']} C={best['C']} class_weight={best['class_weight'] or 'none'}")
    print("=== dev ===")
    dev_x = best["vec"].transform(dev["text"])
    test_x = best["vec"].transform(devtest["text"])
    print_report(y_dev, best["clf"].predict(dev_x), dev["form"])

    OUTPUT_DIR.mkdir(exist_ok=True)
    REPORTS.mkdir(exist_ok=True)
    LOGITS.mkdir(parents=True, exist_ok=True)
    dev_proba = best["clf"].predict_proba(dev_x)
    test_proba = best["clf"].predict_proba(test_x)
    test_pred = test_proba.argmax(axis=1)
    np.save(OUTPUT_DIR / f"dev_logits_{tag}.npy", best["clf"].predict_log_proba(dev_x))
    np.save(OUTPUT_DIR / f"devtest_logits_{tag}.npy", best["clf"].predict_log_proba(test_x))
    for folder in (OUTPUT_DIR, LOGITS):
        np.save(folder / "dev_proba_tfidf.npy", dev_proba)
        np.save(folder / "devtest_proba_tfidf.npy", test_proba)
    pred_path = OUTPUT_DIR / f"devtest_predictions_{tag}.csv"
    pd.DataFrame({"id": devtest["id"], "label": test_pred}).to_csv(pred_path, index=False)
    summary = {
        "model": "tfidf-char-lr",
        "best": {"ngram": list(best["ngram"]), "C": best["C"], "class_weight": best["class_weight"]},
        "avg_f1": best["scores"]["avg_f1"],
        "usr": best["scores"]["usr"],
        "defense_score": best["scores"]["defense_score"],
        "grid": rows,
        "files": {
            "dev_logproba": f"outputs/dev_logits_{tag}.npy",
            "devtest_logproba": f"outputs/devtest_logits_{tag}.npy",
            "dev_proba": "reports/logits/dev_proba_tfidf.npy",
            "devtest_proba": "reports/logits/devtest_proba_tfidf.npy",
            "devtest_predictions": f"outputs/devtest_predictions_{tag}.csv",
        },
    }
    (REPORTS / "tfidf_results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"wrote {pred_path}")
    print(f"wrote {REPORTS / 'tfidf_results.json'}")


if __name__ == "__main__":
    main()
