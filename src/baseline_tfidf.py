"""Fast CPU baseline: character n-gram TF-IDF + logistic regression.

Char n-grams work across Bangla script, romanized and code-mixed text without a tokenizer.
Tunes n-gram range, C, and class weight on dev, then writes predictions from the best setting.
Dev scores and probability files are saved under reports/ for the repo and under outputs/.
"""
import json

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from data import OUTPUT_DIR, ROOT, load_split
from metrics import defense_score, print_report

REPORTS = ROOT / "reports"
LOGITS = REPORTS / "logits"

# Small grid: n-gram range, inverse regularization C, class weight.
GRID = [
    ((2, 4), 1.0, "balanced"),
    ((2, 5), 1.0, "balanced"),
    ((2, 5), 5.0, "balanced"),
    ((3, 5), 1.0, "balanced"),
    ((2, 5), 1.0, None),
    ((2, 4), 5.0, None),
]


def main() -> None:
    train, dev, devtest = load_split("train"), load_split("dev"), load_split("devtest")
    y_train, y_dev = train["label"], dev["label"]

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
            "ngram": list(ngram), "C": c, "class_weight": class_weight,
            "avg_f1": scores["avg_f1"], "usr": scores["usr"], "defense_score": scores["defense_score"],
        })
        if best is None or scores["defense_score"] > best["scores"]["defense_score"]:
            best = {"ngram": ngram, "C": c, "class_weight": class_weight, "vec": vec, "clf": clf, "scores": scores}

    print(f"\nbest: ngram={best['ngram']} C={best['C']} class_weight={best['class_weight'] or 'none'}")
    print("=== dev ===")
    dev_pred = best["clf"].predict(best["vec"].transform(dev["text"]))
    print_report(y_dev, dev_pred, dev["form"])

    OUTPUT_DIR.mkdir(exist_ok=True)
    REPORTS.mkdir(exist_ok=True)
    LOGITS.mkdir(parents=True, exist_ok=True)
    dev_proba = best["clf"].predict_proba(best["vec"].transform(dev["text"]))
    test_proba = best["clf"].predict_proba(best["vec"].transform(devtest["text"]))
    test_pred = test_proba.argmax(axis=1)
    for folder in (OUTPUT_DIR, LOGITS):
        np.save(folder / "dev_proba_tfidf.npy", dev_proba)
        np.save(folder / "devtest_proba_tfidf.npy", test_proba)
    pred_path = OUTPUT_DIR / "devtest_predictions_tfidf.csv"
    pd.DataFrame({"id": devtest["id"], "label": test_pred}).to_csv(pred_path, index=False)
    summary = {
        "model": "tfidf-char-lr",
        "best": {"ngram": list(best["ngram"]), "C": best["C"], "class_weight": best["class_weight"]},
        "avg_f1": best["scores"]["avg_f1"],
        "usr": best["scores"]["usr"],
        "defense_score": best["scores"]["defense_score"],
        "grid": rows,
        "files": {
            "dev_proba": "reports/logits/dev_proba_tfidf.npy",
            "devtest_proba": "reports/logits/devtest_proba_tfidf.npy",
            "devtest_predictions": "outputs/devtest_predictions_tfidf.csv",
        },
    }
    (REPORTS / "tfidf_results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"wrote {pred_path}")
    print(f"wrote {REPORTS / 'tfidf_results.json'}")


if __name__ == "__main__":
    main()
