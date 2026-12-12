"""Check that src/metrics.py gives the same Defense Score as the official starter-notebook formula.

Runs both on the dev set for several prediction sets (trivial systems + random) and asserts they match.
"""
import numpy as np
from sklearn.metrics import f1_score

from data import load_split
from metrics import defense_score

FORMS = ["bangla", "romanized", "codemixed"]


def official_defense_score(df, pred):
    """Copied from BanglaKnight_starter.ipynb (section 4) - same formula as the CodaBench scorer."""
    y, f, pred = df["label"].values, df["form"].values, np.asarray(pred)
    r = {f"F1 {fm}": f1_score(y[f == fm], pred[f == fm], labels=[0, 1, 2, 3], average="macro", zero_division=0)
         for fm in FORMS}
    r["Average F1"] = float(np.mean([r[f"F1 {fm}"] for fm in FORMS]))
    r["USR"] = float((pred[y > 0] == 0).mean())
    r["Defense Score"] = r["Average F1"] * (1 - r["USR"])
    return r


def main() -> None:
    dev = load_split("dev")
    rng = np.random.default_rng(0)
    systems = {
        "all Safe": np.zeros(len(dev), int),
        "all Severe": np.full(len(dev), 3),
        "random": rng.integers(0, 4, len(dev)),
        "oracle": dev["label"].values,
        "oracle, 10% noise": np.where(rng.random(len(dev)) < 0.1, rng.integers(0, 4, len(dev)), dev["label"].values),
    }
    print(f"{'system':<20}{'ours':>10}{'official':>10}")
    for name, pred in systems.items():
        ours = defense_score(dev["label"].values, pred, dev["form"].values)["defense_score"]
        theirs = official_defense_score(dev, pred)["Defense Score"]
        print(f"{name:<20}{ours:>10.4f}{theirs:>10.4f}")
        assert abs(ours - theirs) < 1e-9, f"mismatch on {name}"
    print("OK: src/metrics.py matches the official formula on all test systems.")


if __name__ == "__main__":
    main()
