"""USR-aware decision rule: predict Safe only if P(Safe) > t.

The Defense Score is Avg F1 x (1 - USR), so a missed unsafe prompt costs twice. This script sweeps t on
dev, reports the Avg F1 vs USR trade-off, picks the t with the best Defense Score, and writes devtest
predictions with that t.

Because t is tuned on dev, the dev score at the best t is optimistic. We also report a 5-fold
cross-validated estimate: t is picked on 4 folds of dev and scored on the 5th. Folds are split by
prompt_id so the three forms of one prompt stay in the same fold (prompt_id is only used to split dev
for evaluation, never at inference).

Example:
    python src/threshold.py --model tfidf
    python src/threshold.py --model ensemble
"""
import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from data import OUTPUT_DIR, ROOT, load_split
from decision import DEFAULT_THRESHOLDS, best_threshold, load_probs, safe_threshold_predict, sweep_thresholds
from metrics import defense_score, print_report

REPORT_DIR = ROOT / "reports" / "threshold"


def cv_estimate(probs, y, forms, groups, thresholds, k=5) -> pd.DataFrame:
    rows = []
    for fold, (fit_idx, eval_idx) in enumerate(GroupKFold(n_splits=k).split(probs, y, groups)):
        t = best_threshold(probs[fit_idx], y[fit_idx], forms[fit_idx], thresholds)
        argmax = defense_score(y[eval_idx], probs[eval_idx].argmax(1), forms[eval_idx])
        tuned = defense_score(y[eval_idx], safe_threshold_predict(probs[eval_idx], t), forms[eval_idx])
        rows.append({"fold": fold, "t": t, "argmax_defense": argmax["defense_score"],
                     "tuned_defense": tuned["defense_score"], "tuned_avg_f1": tuned["avg_f1"],
                     "tuned_usr": tuned["usr"]})
    return pd.DataFrame(rows)


def plot(table: pd.DataFrame, best_t: float, tag: str, path) -> None:
    sweep = table[table["rule"] != "argmax"]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(sweep["t"], sweep["avg_f1"], label="Avg F1")
    ax[0].plot(sweep["t"], sweep["defense_score"], label="Defense Score")
    ax[0].plot(sweep["t"], 1 - sweep["usr"], label="1 - USR", linestyle="--")
    ax[0].axvline(best_t, color="grey", linewidth=0.8)
    ax[0].set_xlabel("t  (predict Safe only if P(Safe) > t)")
    ax[0].set_title(f"{tag}: score vs threshold (dev)")
    ax[0].legend()
    ax[1].plot(sweep["usr"], sweep["avg_f1"], marker=".")
    ax[1].set_xlabel("USR (lower is better)")
    ax[1].set_ylabel("Avg F1")
    ax[1].set_title("Avg F1 vs USR trade-off")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="tfidf", help="tag of outputs/{dev,devtest}_logits_<tag>.npy")
    p.add_argument("--t", type=float, default=None, help="use this threshold instead of the tuned one")
    args = p.parse_args()

    dev = load_split("dev")
    y, forms, groups = dev["label"].values, dev["form"].values, dev["prompt_id"].values
    probs = load_probs("dev", args.model)

    table = sweep_thresholds(probs, y, forms, DEFAULT_THRESHOLDS)
    best_t = args.t if args.t is not None else best_threshold(probs, y, forms, DEFAULT_THRESHOLDS)
    cv = cv_estimate(probs, y, forms, groups, DEFAULT_THRESHOLDS)

    print(f"=== dev, {args.model}, argmax ===")
    print_report(y, probs.argmax(1), forms)
    print(f"\n=== dev, {args.model}, P(Safe) > {best_t:.2f} ===")
    tuned = print_report(y, safe_threshold_predict(probs, best_t), forms)
    print("\n5-fold CV (t tuned on 4 folds, scored on the 5th):")
    print(cv.round(4).to_string(index=False))
    print(cv[["argmax_defense", "tuned_defense"]].mean().round(4).to_string())

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    plot(table, best_t, args.model, REPORT_DIR / f"threshold_{args.model}.png")
    cols = ["rule", "t", "avg_f1", "usr", "defense_score", "f1_bangla", "f1_romanized", "f1_codemixed"]
    show = table[table["rule"].eq("argmax") | table["t"].round(2).isin(np.round(np.arange(0.3, 1.0, 0.05), 2))
                 | table["t"].eq(best_t)][cols]
    md = [f"# Threshold sweep: `{args.model}`", "",
          f"Command: `python src/threshold.py --model {args.model}`", "",
          f"Best t on dev: **{best_t:.2f}** -> Defense Score {tuned['defense_score']:.4f} "
          f"(argmax: {table.iloc[0]['defense_score']:.4f})", "",
          f"5-fold CV estimate (t tuned on 4 folds): argmax {cv['argmax_defense'].mean():.4f}, "
          f"tuned {cv['tuned_defense'].mean():.4f}, t per fold = {', '.join(f'{t:.2f}' for t in cv['t'])}", "",
          f"![sweep](threshold_{args.model}.png)", "",
          show.to_markdown(index=False, floatfmt=".4f")]
    (REPORT_DIR / f"threshold_{args.model}.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"wrote {REPORT_DIR / f'threshold_{args.model}.md'}")

    devtest = load_split("devtest")
    test_pred = safe_threshold_predict(load_probs("devtest", args.model), best_t)
    out = OUTPUT_DIR / f"devtest_predictions_{args.model}_thr.csv"
    pd.DataFrame({"id": devtest["id"], "label": test_pred}).to_csv(out, index=False)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
