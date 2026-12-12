# Work split (3 members)

Each person works on their own branches and opens PRs. Every PR needs one review from a teammate.

| | Member A | Member B | Member C |
|---|---|---|---|
| GitHub | [@adilabdullahmahdi](https://github.com/adilabdullahmahdi) | [@notsafin26](https://github.com/notsafin26) | [@zunayedamin-byte](https://github.com/zunayedamin-byte) |
| Role | Data, EDA & evaluation | Baselines & transformer training | Model improvement & error analysis |

## Member A (@adilabdullahmahdi) — Data, EDA & evaluation pipeline
- Register the team on Codabench. **One account submits for the whole team.**
- Own `scripts/download_data.py`, `src/data.py`, `src/metrics.py`. Check that our Defense Score matches the starter notebook on the same predictions.
- Run `src/eda.py`. Write up findings in `reports/eda/README.md`: class balance, balance per form, text lengths, romanized/code-mixed quirks, duplicates or leakage between train and dev.
- Own `src/make_submission.py` and every Codabench upload. Keep a log of submissions (date, model, score) in `reports/submissions.md`.
- Branch: `adilabdullah`
- **Status (Dec 12):** data download, EDA, metric check, submission script and log are done. See [reports/task_a_report.md](../reports/task_a_report.md). CodaBench registration and the first upload are still open.

## Member B (@notsafin26) — Baselines & transformer fine-tuning
- Run `src/baseline_tfidf.py`. Tune the n-gram range, C and class weights. Record dev scores in the README table.
- Fine-tune **BanglaBERT** (`csebuetnlp/banglabert`) with `src/train_transformer.py` on Colab or Kaggle GPU. This is the main Submission 1 baseline.
- Then try `xlm-roberta-base` and `google/muril-base-cased`, which may handle romanized and code-mixed text better.
- Save dev and devtest logits (the script does this automatically) and share them with C.
- Branch: `safin24101073`

## Member C (@zunayedamin-byte) — Improvements & error analysis (Submission 2)
- **USR-aware decision rule:** USR multiplies the whole score, so tune a rule on dev logits such as "predict Safe only if P(Safe) > t". Report the Avg F1 vs USR trade-off.
- **Ensembling:** average the logits of B's models (and TF-IDF probabilities).
- **Error analysis** (`reports/error_analysis.md`): confusion matrix per form, which classes get confused (Harmful vs Severe?), 20–30 annotated misclassified examples, and failures specific to romanized or code-mixed text.
- Optional extras: transliteration or normalisation of romanized text, class-weighted loss, larger models (`xlm-roberta-large`), LLM few-shot comparison.
- Branch: `zunayed-amin`
- **Status (Dec 12):** `src/threshold.py`, `src/ensemble.py`, `src/error_analysis.py` and
  [reports/error_analysis.md](../reports/error_analysis.md) are done on the TF-IDF models (ensemble + P(Safe) > 0.44:
  dev Defense 0.6902). To do: rerun on B's transformer logits once they are shared.

## Shared
- Everyone reviews at least one PR from each teammate.
- Fix instructor feedback Issues in PRs with `Fixes #N`.
- Rule check before any submission: predictions use only each row's own `text`. No `prompt_id` grouping.

## Timeline

| Date | Milestone | Owner |
|---|---|---|
| Dec 13–14 | Repo set up, data downloaded, Codabench registered | A |
| Dec 15 | EDA + TF-IDF baseline + first dev leaderboard submission | A, B |
| Dec 18 | BanglaBERT baseline submitted | B |
| Dec 22 | XLM-R / MuRIL + threshold tuning + ensemble | B, C |
| Dec 25 | Error analysis written, all Issues closed | C, all |
| **Dec 28, 11:59 PM** | **Submission 2: everything merged to `main`** | all |
