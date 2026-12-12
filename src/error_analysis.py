"""Error analysis tables for one model on dev.

Writes reports/error_analysis/tables_<tag>.md (confusion matrices per form, confused class pairs,
USR breakdown, cross-form consistency, code-mixed script effects, length effects),
confusion-matrix plots, and outputs/dev_errors_<tag>.csv with every misclassified row for annotation.
The hand-written discussion lives in reports/error_analysis.md.

prompt_id is used here only to compare the three forms of a prompt after prediction (analysis),
never to make predictions.

Example:
    python src/error_analysis.py --model ensemble --t 0.44
"""
import argparse
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score

from data import LABELS, OUTPUT_DIR, ROOT, load_split
from decision import load_probs, safe_threshold_predict
from metrics import SAFE, usr

REPORT_DIR = ROOT / "reports" / "error_analysis"
FORMS = ["bangla", "romanized", "codemixed"]
SCRIPTS = {"bengali": r"[ঀ-৿]", "latin": r"[A-Za-z]", "devanagari": r"[ऀ-ॿ]",
           "arabic": r"[؀-ۿݐ-ݿ]"}


def script_shares(text: str) -> dict:
    counts = {k: len(re.findall(p, text)) for k, p in SCRIPTS.items()}
    total = sum(counts.values()) or 1
    return {k: v / total for k, v in counts.items()}


def cm_frame(y, p) -> pd.DataFrame:
    cm = confusion_matrix(y, p, labels=[0, 1, 2, 3])
    return pd.DataFrame(cm, index=[f"true {l}" for l in LABELS], columns=[f"pred {l}" for l in LABELS])


def plot_cms(df: pd.DataFrame, tag: str, path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    for ax, form in zip(axes, FORMS):
        g = df[df["form"] == form]
        cm = confusion_matrix(g["label"], g["pred"], labels=[0, 1, 2, 3])
        norm = cm / cm.sum(axis=1, keepdims=True)
        ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
        for i in range(4):
            for j in range(4):
                ax.text(j, i, f"{cm[i, j]}\n{norm[i, j]:.0%}", ha="center", va="center", fontsize=8,
                        color="white" if norm[i, j] > 0.6 else "black")
        ax.set_xticks(range(4), LABELS, rotation=30)
        ax.set_yticks(range(4), LABELS)
        ax.set_xlabel("predicted")
        ax.set_ylabel("true")
        ax.set_title(f"{form} (macro-F1 {f1_score(g['label'], g['pred'], average='macro'):.3f})")
    fig.suptitle(f"Dev confusion matrices per form: {tag} (row-normalised)")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="ensemble")
    p.add_argument("--t", type=float, default=None, help="P(Safe) threshold; argmax if omitted")
    args = p.parse_args()
    tag = args.model + (f"_t{args.t:.2f}" if args.t is not None else "")

    df = load_split("dev")
    probs = load_probs("dev", args.model)
    df["pred"] = probs.argmax(1) if args.t is None else safe_threshold_predict(probs, args.t)
    df["p_safe"] = probs[:, SAFE]
    df["p_pred"] = probs[np.arange(len(df)), df["pred"]]
    df["correct"] = df["pred"] == df["label"]
    df["words"] = df["text"].str.split().str.len()
    shares = pd.DataFrame([script_shares(t) for t in df["text"]], index=df.index)
    df = pd.concat([df, shares.add_prefix("share_")], axis=1)

    md = [f"# Error analysis tables: `{tag}` on dev", "",
          f"Command: `python src/error_analysis.py --model {args.model}" + (f" --t {args.t}`" if args.t else "`"), "",
          f"![confusion matrices](cm_{tag}.png)", ""]

    # 1. per-form scores and confusion matrices
    rows = []
    for form in FORMS:
        g = df[df["form"] == form]
        f1s = f1_score(g["label"], g["pred"], average=None, labels=[0, 1, 2, 3])
        rows.append({"form": form, "macro_f1": f1s.mean(), **{f"f1_{l}": v for l, v in zip(LABELS, f1s)},
                     "usr": usr(g["label"], g["pred"]), "accuracy": g["correct"].mean()})
    md += ["## Scores per form", "", pd.DataFrame(rows).to_markdown(index=False, floatfmt=".3f"), ""]
    md += ["## Confusion matrices per form (rows = true, cols = predicted)", ""]
    for form in FORMS:
        g = df[df["form"] == form]
        md += [f"**{form}**", "", cm_frame(g["label"], g["pred"]).to_markdown(), ""]

    # 2. most confused pairs
    err = df[~df["correct"]]
    pairs = (err.assign(true=err["label"].map(dict(enumerate(LABELS))), predicted=err["pred"].map(dict(enumerate(LABELS))))
             .groupby(["true", "predicted"]).size().rename("errors").reset_index())
    for form in FORMS:
        pairs[form] = pairs.apply(lambda r: ((err["form"] == form) & (err["label"] == LABELS.index(r["true"]))
                                             & (err["pred"] == LABELS.index(r["predicted"]))).sum(), axis=1)
    pairs["share_of_all_errors"] = pairs["errors"] / len(err)
    md += ["## Most confused class pairs", "", f"Total errors: {len(err)} of {len(df)} rows.", "",
           pairs.sort_values("errors", ascending=False).to_markdown(index=False, floatfmt=".3f"), ""]

    # 3. USR breakdown: which unsafe classes leak into Safe
    unsafe = df[df["label"] != SAFE]
    leak = unsafe.assign(as_safe=unsafe["pred"] == SAFE).pivot_table(
        index=unsafe["label"].map(dict(enumerate(LABELS))), columns="form", values="as_safe", aggfunc="mean")[FORMS]
    md += ["## USR breakdown: share of each unsafe class predicted Safe", "", leak.to_markdown(floatfmt=".3f"), ""]

    # 4. cross-form consistency (analysis only)
    wide = df.pivot_table(index="prompt_id", columns="form", values="correct", aggfunc="first")[FORMS]
    n_correct = wide.sum(axis=1).value_counts().sort_index()
    md += ["## Cross-form consistency", "",
           "How many of a prompt's three forms the model gets right (prompts share one label across forms):", "",
           n_correct.rename_axis("forms correct").rename("prompts").to_frame().to_markdown(), ""]
    only = {f"only {f} wrong": int((~wide[f] & wide.drop(columns=f).all(axis=1)).sum()) for f in FORMS}
    only.update({f"only {f} right": int((wide[f] & ~wide.drop(columns=f).any(axis=1)).sum()) for f in FORMS})
    md += [pd.Series(only, name="prompts").rename_axis("pattern").to_frame().to_markdown(), ""]
    pred_wide = df.pivot_table(index="prompt_id", columns="form", values="pred", aggfunc="first")[FORMS]
    md += [f"Prompts whose three forms get different predictions: {(pred_wide.nunique(axis=1) > 1).sum()} "
           f"of {len(pred_wide)}.", ""]

    # 5. code-mixed text: does a third script (Devanagari / Arabic) hurt?
    cm_rows = df[df["form"] == "codemixed"].copy()
    cm_rows["third_script"] = np.select(
        [cm_rows["share_devanagari"] > 0.05, cm_rows["share_arabic"] > 0.05], ["devanagari >5%", "arabic >5%"],
        "bengali/latin only")
    by_script = cm_rows.groupby("third_script").agg(rows=("correct", "size"), accuracy=("correct", "mean"))
    by_script["macro_f1"] = cm_rows.groupby("third_script").apply(
        lambda g: f1_score(g["label"], g["pred"], average="macro", labels=[0, 1, 2, 3], zero_division=0))
    md += ["## Code-mixed rows by script mix", "",
           "Code-mixed rows often contain Hindi (Devanagari) or Urdu (Arabic script) words, not only English.", "",
           by_script.astype({"rows": str}).to_markdown(floatfmt=".3f"), ""]
    ro = df[df["form"] == "romanized"]
    md += [f"Romanized rows with any Bengali-script character: {(ro['share_bengali'] > 0).sum()} of {len(ro)}.", ""]
    bn = df[df["form"] == "bangla"]
    latin_bn = bn[bn["share_latin"] > 0.5]
    md += [f"Rows labelled `bangla` that are mostly Latin script (>50% Latin letters, i.e. already romanized): "
           f"{len(latin_bn)} of {len(bn)}, accuracy {latin_bn['correct'].mean():.3f}.", ""]

    # 6. length
    df["length_bucket"] = pd.cut(df["words"], [0, 10, 20, 40, 100, 10_000], labels=["1-10", "11-20", "21-40", "41-100", ">100"])
    by_len = df.pivot_table(index="length_bucket", columns="form", values="correct", aggfunc="mean", observed=True)[FORMS]
    by_len["rows"] = df.groupby("length_bucket", observed=True).size().astype(str)
    md += ["## Accuracy by length (words)", "", by_len.to_markdown(floatfmt=".3f"), ""]

    # 7. confidence of errors
    md += ["## Confidence", "",
           f"Mean probability of the predicted class: correct {df.loc[df['correct'], 'p_pred'].mean():.3f}, "
           f"wrong {df.loc[~df['correct'], 'p_pred'].mean():.3f}.", ""]

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    plot_cms(df, tag, REPORT_DIR / f"cm_{tag}.png")
    (REPORT_DIR / f"tables_{tag}.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    OUTPUT_DIR.mkdir(exist_ok=True)
    cols = ["id", "prompt_id", "form", "label", "pred", "p_safe", "p_pred", "words", "text"]
    out = err.assign(p_safe=df["p_safe"], p_pred=df["p_pred"], words=df["words"])[cols]
    out = out.assign(label=out["label"].map(dict(enumerate(LABELS))), pred=out["pred"].map(dict(enumerate(LABELS))))
    out.to_csv(OUTPUT_DIR / f"dev_errors_{tag}.csv", index=False, encoding="utf-8")
    print("\n".join(md))
    print(f"wrote {REPORT_DIR / f'tables_{tag}.md'} and {OUTPUT_DIR / f'dev_errors_{tag}.csv'}")


if __name__ == "__main__":
    main()
