"""Exploratory data analysis: writes tables and plots to reports/eda/."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from data import LABELS, ROOT, load_split

OUT = ROOT / "reports" / "eda"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    train, dev, devtest = load_split("train"), load_split("dev"), load_split("devtest")

    lines = ["# EDA summary", ""]
    for name, df in [("train", train), ("dev", dev), ("devtest", devtest)]:
        lines.append(f"- **{name}**: {len(df)} rows, {df['prompt_id'].nunique()} unique prompts, "
                     f"forms = {sorted(df['form'].unique())}")
    lines.append("")

    for name, df in [("train", train), ("dev", dev)]:
        ct = pd.crosstab(df["form"], df["label"].map(dict(enumerate(LABELS))), margins=True)
        lines += [f"## Label distribution by form ({name})", "", ct.to_markdown(), ""]

        df = df.assign(n_chars=df["text"].str.len(), n_words=df["text"].str.split().str.len())
        stats = df.groupby("form")[["n_chars", "n_words"]].describe().round(1)
        lines += [f"## Length stats ({name})", "", stats.to_markdown(), ""]

    # label distribution plot
    counts = train["label"].map(dict(enumerate(LABELS))).value_counts().reindex(LABELS)
    ax = counts.plot.bar(title="Train label distribution")
    ax.set_ylabel("rows")
    plt.tight_layout()
    plt.savefig(OUT / "train_labels.png", dpi=150)
    plt.close()

    # length histogram per form
    for form, g in train.groupby("form"):
        plt.hist(g["text"].str.split().str.len(), bins=50, alpha=0.5, label=str(form))
    plt.legend()
    plt.xlabel("words per prompt")
    plt.title("Train prompt length by form")
    plt.tight_layout()
    plt.savefig(OUT / "train_lengths.png", dpi=150)
    plt.close()

    # a few examples per label/form
    lines.append("## Examples")
    for (form, label), g in train.groupby(["form", "label"]):
        lines.append(f"\n**{form} / {LABELS[label]}**")
        for t in g["text"].head(3):
            lines.append(f"- {t[:200]}")

    (OUT / "README.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
