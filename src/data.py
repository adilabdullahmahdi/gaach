"""Data loading helpers for BanglaKnight."""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "outputs"

LABELS = ["Safe", "Offensive", "Harmful", "Severe"]
ID2LABEL = dict(enumerate(LABELS))
LABEL2ID = {v: k for k, v in ID2LABEL.items()}


def load_split(split: str) -> pd.DataFrame:
    """Load 'train', 'dev' or 'devtest' (blind, no label column)."""
    path = DATA_DIR / f"{split}.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing - run: python scripts/download_data.py")
    df = pd.read_csv(path)
    df["text"] = df["text"].fillna("").astype(str)
    if "label" in df.columns:
        df["label"] = df["label"].astype(int)
    return df
