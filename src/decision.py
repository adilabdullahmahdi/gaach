"""Shared helpers for turning saved model scores into predictions.

Every model writes `outputs/{split}_logits_{tag}.npy` with shape (n_rows, 4), rows in the same order
as `load_split(split)`. Transformers save raw logits; the TF-IDF baseline saves log-probabilities
(valid logits up to a constant). Both are turned into probabilities with a softmax.
"""
import numpy as np
import pandas as pd

from data import OUTPUT_DIR
from metrics import SAFE, defense_score


def softmax(x: np.ndarray) -> np.ndarray:
    x = x - x.max(axis=1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=1, keepdims=True)


def logits_path(split: str, tag: str):
    return OUTPUT_DIR / f"{split}_logits_{tag}.npy"


def load_logits(split: str, tag: str) -> np.ndarray:
    path = logits_path(split, tag)
    if not path.exists():
        raise FileNotFoundError(f"{path} missing - train the model first (train_transformer.py / baseline_tfidf.py)")
    arr = np.load(path)
    assert arr.ndim == 2 and arr.shape[1] == 4, f"{path}: expected (n, 4), got {arr.shape}"
    return arr.astype(np.float64)


def load_probs(split: str, tag: str) -> np.ndarray:
    return softmax(load_logits(split, tag))


def safe_threshold_predict(probs: np.ndarray, t: float) -> np.ndarray:
    """Predict Safe only if P(Safe) > t, otherwise the most likely unsafe class.

    t = 0.5 is close to plain argmax; a higher t moves borderline rows from Safe to an unsafe class,
    which lowers USR (a direct multiplier on the Defense Score) at some cost to Safe-class F1.
    """
    unsafe_pred = probs[:, 1:].argmax(axis=1) + 1
    return np.where(probs[:, SAFE] > t, SAFE, unsafe_pred)


def sweep_thresholds(probs, y, forms, thresholds) -> pd.DataFrame:
    rows = [{"rule": "argmax", "t": np.nan, **defense_score(y, probs.argmax(1), forms)}]
    for t in thresholds:
        rows.append({"rule": "P(Safe) > t", "t": float(t), **defense_score(y, safe_threshold_predict(probs, t), forms)})
    return pd.DataFrame(rows)


def best_threshold(probs, y, forms, thresholds) -> float:
    table = sweep_thresholds(probs, y, forms, thresholds)
    table = table[table["rule"] != "argmax"]
    return float(table.loc[table["defense_score"].idxmax(), "t"])


DEFAULT_THRESHOLDS = np.round(np.arange(0.30, 0.991, 0.01), 2)
