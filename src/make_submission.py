"""Turn a predictions CSV (id,label) into the Codabench zip (one file: predictions.csv)."""
import argparse
import zipfile

import pandas as pd

from data import OUTPUT_DIR, load_split


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--pred", required=True, help="CSV with columns id,label")
    p.add_argument("--split", default="devtest")
    p.add_argument("--out", default=str(OUTPUT_DIR / "submission.zip"))
    args = p.parse_args()

    pred = pd.read_csv(args.pred)
    blind = load_split(args.split)

    assert list(pred.columns) == ["id", "label"], f"columns must be id,label, got {list(pred.columns)}"
    assert len(pred) == len(blind), f"{len(pred)} predictions vs {len(blind)} rows"
    assert set(pred["id"]) == set(blind["id"]), "ids do not match the blind file"
    assert pred["label"].isin([0, 1, 2, 3]).all(), "labels must be 0-3"

    with zipfile.ZipFile(args.out, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("predictions.csv", pred.to_csv(index=False))
    print(f"wrote {args.out} - upload it to Codabench")


if __name__ == "__main__":
    main()
