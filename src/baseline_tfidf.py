"""Fast CPU baseline: character n-gram TF-IDF + logistic regression.

Char n-grams work across Bangla script, romanized and code-mixed text without a tokenizer.
"""
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from data import OUTPUT_DIR, load_split
from metrics import print_report


def main() -> None:
    train, dev, devtest = load_split("train"), load_split("dev"), load_split("devtest")

    model = make_pipeline(
        TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True, max_features=300_000),
        LogisticRegression(max_iter=2000, C=5.0, class_weight="balanced"),
    )
    model.fit(train["text"], train["label"])

    print("=== dev ===")
    print_report(dev["label"], model.predict(dev["text"]), dev["form"])

    OUTPUT_DIR.mkdir(exist_ok=True)
    pd.DataFrame({"id": devtest["id"], "label": model.predict(devtest["text"])}).to_csv(
        OUTPUT_DIR / "devtest_predictions_tfidf.csv", index=False)
    print(f"wrote {OUTPUT_DIR / 'devtest_predictions_tfidf.csv'}")


if __name__ == "__main__":
    main()
