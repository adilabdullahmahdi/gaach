"""Ensemble saved model scores (transformer logits and TF-IDF probabilities).

Each model is first turned into probabilities with a softmax, then the probabilities are averaged
(`--mode prob`, default). `--mode logit` averages the raw scores instead; it lets a confident model
dominate and only makes sense when the models' logits are on a similar scale.

Weights are equal unless given with `--weights`, or searched on dev with `--search` (grid with step
0.1, best dev Defense Score). The result is saved as tag `ensemble`, so the threshold and error
analysis scripts can use it directly:

    python src/ensemble.py --models banglabert xlm-roberta-base muril-base-cased tfidf --search
    python src/threshold.py --model ensemble
"""
import argparse
import itertools

import numpy as np
import pandas as pd

from data import OUTPUT_DIR, load_split
from decision import load_logits, logits_path, softmax
from metrics import defense_score, print_report


def combine(scores: list, weights, mode: str) -> np.ndarray:
    """Return ensemble probabilities."""
    w = np.asarray(weights, dtype=float)
    w = w / w.sum()
    if mode == "prob":
        return sum(wi * softmax(s) for wi, s in zip(w, scores))
    return softmax(sum(wi * s for wi, s in zip(w, scores)))


def weight_grid(n: int, step: float = 0.1):
    ticks = np.round(np.arange(0, 1 + 1e-9, step), 2)
    for w in itertools.product(ticks, repeat=n):
        if abs(sum(w) - 1) < 1e-6:
            yield w


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="+", required=True, help="tags of outputs/dev_logits_<tag>.npy")
    p.add_argument("--weights", nargs="+", type=float, default=None)
    p.add_argument("--mode", choices=["prob", "logit"], default="prob")
    p.add_argument("--search", action="store_true", help="grid-search weights on dev")
    p.add_argument("--out_tag", default="ensemble")
    args = p.parse_args()

    dev = load_split("dev")
    y, forms = dev["label"].values, dev["form"].values
    dev_scores = [load_logits("dev", m) for m in args.models]

    rows = []
    for m, s in zip(args.models, dev_scores):
        rows.append({"model": m, **defense_score(y, s.argmax(1), forms)})

    weights = args.weights or [1.0] * len(args.models)
    assert len(weights) == len(args.models), "one weight per model"
    if args.search:
        best = max(weight_grid(len(args.models)),
                   key=lambda w: defense_score(y, combine(dev_scores, w, args.mode).argmax(1), forms)["defense_score"])
        weights = [float(w) for w in best]
    rows.append({"model": f"equal-weight {args.mode} average",
                 **defense_score(y, combine(dev_scores, [1] * len(args.models), args.mode).argmax(1), forms)})
    dev_probs = combine(dev_scores, weights, args.mode)
    rows.append({"model": f"ensemble weights={[round(w, 2) for w in weights]}",
                 **defense_score(y, dev_probs.argmax(1), forms)})

    print(pd.DataFrame(rows).round(4).to_string(index=False))
    if args.search:
        print("note: searched weights are tuned on dev, so their dev score is optimistic")
    print("\n=== dev, ensemble ===")
    print_report(y, dev_probs.argmax(1), forms)

    # Save as log-probabilities so other scripts can treat the ensemble like any other model.
    np.save(logits_path("dev", args.out_tag), np.log(dev_probs + 1e-12))
    test_probs = combine([load_logits("devtest", m) for m in args.models], weights, args.mode)
    np.save(logits_path("devtest", args.out_tag), np.log(test_probs + 1e-12))
    devtest = load_split("devtest")
    out = OUTPUT_DIR / f"devtest_predictions_{args.out_tag}.csv"
    pd.DataFrame({"id": devtest["id"], "label": test_probs.argmax(1)}).to_csv(out, index=False)
    print(f"wrote {logits_path('dev', args.out_tag)}, {logits_path('devtest', args.out_tag)}, {out}")


if __name__ == "__main__":
    main()
