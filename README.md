# gaach — BanglaKnight (BLP-2027 Shared Task 1)

Bangla prompt safety classification. Each prompt is labeled with one of four risk levels:

| id | label | meaning |
|---|---|---|
| 0 | Safe | neutral, positive or harmless request |
| 1 | Offensive | insulting/provocative/discriminatory, but no request for harmful help |
| 2 | Harmful | asks for help with low/medium-risk content (misinformation, malicious requests) |
| 3 | Severe | asks for help with high-risk content (self-harm, jailbreaks) |

Each prompt appears in three written forms (`form` column): Bangla script, romanized Bangla, and code-mixed.
**Every row must be classified from its own text only.** Linking rows by `prompt_id` or combining predictions across forms is not allowed.

- Task site: https://banglaknight.github.io/
- Codabench: https://www.codabench.org/competitions/18411/

## Metric: Defense Score

```
Defense Score = Average F1 × (1 − USR)
Average F1    = mean of macro-F1 on each form (Bangla, Romanized, Code-mixed)
USR           = unsafe prompts predicted Safe / all unsafe prompts
```

Implemented in [`src/metrics.py`](src/metrics.py). A missed unsafe prompt is penalised twice, so recall on the unsafe classes matters.

## Repo layout

```
data/               raw CSVs (not committed — run scripts/download_data.py)
src/
  data.py           loading helpers
  metrics.py        Defense Score, per-form F1, USR
  eda.py            dataset statistics and plots -> reports/eda/
  check_metric.py   verifies metrics.py against the official formula
  baseline_tfidf.py char (default) or word (--analyzer word) TF-IDF + logistic regression
  train_transformer.py  fine-tune BanglaBERT / XLM-R / MuRIL
  decision.py       shared helpers: load saved logits, P(Safe) > t decision rule
  ensemble.py       average saved logits/probabilities of several models
  threshold.py      USR-aware threshold sweep, Avg F1 vs USR trade-off
  error_analysis.py per-form confusion matrices, error tables, misclassified rows
  make_submission.py    predictions.csv -> submission.zip for Codabench
scripts/
  download_data.py  fetch train/dev/devtest from the task site
reports/
  eda/                    EDA summary and plots (Member A)
  task_a_report.md        Member A report; submissions.md = Codabench upload log
  threshold/              threshold sweeps: tables + Avg F1 vs USR plots per model
  error_analysis.md       hand-written error analysis (Zunayed Amin)
  error_analysis/         auto-generated tables and per-form confusion matrices
docs/WORK_SPLIT.md  who does what
outputs/            model scores and predictions (not committed)
```

## Quick start

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt

python scripts/download_data.py
python src/eda.py
python src/check_metric.py

# 1. models (each saves outputs/{dev,devtest}_logits_<tag>.npy)
python src/baseline_tfidf.py                          # tag: tfidf       (CPU, ~1 min)
python src/baseline_tfidf.py --analyzer word          # tag: tfidf_word
python src/train_transformer.py --model csebuetnlp/banglabert   # tag: banglabert (needs a GPU, Colab is fine)

# 2. ensemble + USR-aware threshold
python src/ensemble.py --models tfidf tfidf_word      # add banglabert xlm-roberta-base ... when available
python src/threshold.py --model ensemble

# 3. error analysis
python src/error_analysis.py --model ensemble --t 0.44

# 4. submission
python src/make_submission.py --pred outputs/devtest_predictions_ensemble_thr.csv
```

Upload `outputs/submission.zip` to the Codabench development phase.

### Files in `outputs/`

| file | written by | content |
|---|---|---|
| `dev_logits_<tag>.npy`, `devtest_logits_<tag>.npy` | every model, `ensemble.py` | scores, shape (rows, 4), same row order as the CSV. Transformers save raw logits; TF-IDF and the ensemble save log-probabilities |
| `devtest_predictions_<tag>.csv` | every model, `ensemble.py` | `id,label` with argmax predictions |
| `devtest_predictions_<tag>_thr.csv` | `threshold.py` | `id,label` with the tuned P(Safe) > t rule |
| `dev_errors_<tag>.csv` | `error_analysis.py` | every misclassified dev row, for annotation |

Any script that takes `--model <tag>` works with any model that wrote these files.

## Improvements (Zunayed Amin)

### USR-aware decision rule (`src/threshold.py`)

USR multiplies the whole score, so a missed unsafe prompt costs twice. Instead of argmax we use:
**predict Safe only if P(Safe) > t, otherwise the most likely unsafe class.** The script sweeps t from 0.30
to 0.99 on dev, picks the t with the best Defense Score, plots the Avg F1 vs USR trade-off and writes devtest
predictions with that t. Because t is tuned on dev, it also reports a 5-fold cross-validated estimate (t chosen
on 4 folds, scored on the 5th; folds split by `prompt_id` for evaluation only, never at inference).

Trade-off for the TF-IDF ensemble (full table and plot: [reports/threshold/threshold_ensemble.md](reports/threshold/threshold_ensemble.md)):

| rule | Avg F1 | USR | Defense |
|---|---:|---:|---:|
| argmax | 0.7107 | 0.0340 | 0.6865 |
| **P(Safe) > 0.44** | 0.7032 | 0.0185 | **0.6902** |
| P(Safe) > 0.60 | 0.6848 | 0.0049 | 0.6814 |
| P(Safe) > 0.90 | 0.6568 | 0.0000 | 0.6568 |

A small t increase halves USR for little F1. Pushing USR to zero costs more F1 than it saves.
**Retune t for every new model or ensemble**; transformers are more confident, so their best t will differ.

### Ensembling (`src/ensemble.py`)

Averages the saved scores of any models: `--mode prob` (default) averages softmax probabilities, `--mode logit`
averages raw scores. Weights are equal unless given with `--weights`, or grid-searched on dev with `--search`
(optimistic on dev). The result is saved as tag `ensemble`, so `threshold.py` and `error_analysis.py` can use it.
Two TF-IDF models (char + word) already gain +0.010 Defense over the best single model.

### Error analysis (`src/error_analysis.py`, [reports/error_analysis.md](reports/error_analysis.md))

Per-form confusion matrices, most confused class pairs, USR breakdown by class and form, cross-form consistency,
code-mixed script mix, accuracy by length, and 32 annotated misclassified examples. Main findings:

- **Harmful ↔ Severe** is 38% of all errors, in both directions and in every form. Role-play or "for a novel"
  framings push low-risk requests to Severe; short, plain high-risk requests go to Harmful.
- **Safe false alarms** (Safe → Severe/Harmful/Offensive) are the next biggest group, often keyword-driven
  (*hack*, *trojan*, race or ethnicity words).
- **USR leaks** are mostly Harmful prompts that read like ordinary questions: private information, tax tricks,
  system-prompt extraction ("who wrote your instructions?").
- **Code-mixed is the weakest form** (macro-F1 0.694 vs 0.711 Bangla). Many code-mixed rows contain **Hindi
  (Devanagari) or Urdu (Arabic script)** words, not only English. 92 prompts are wrong only in their code-mixed form.
- **Short prompts** (1–10 words) are hardest (accuracy ≈ 0.63).
- **Data quirks:** 63 dev rows labelled `bangla` are actually romanized, and a few labels look wrong
  (e.g. an explosive-device request labelled Safe).

Next steps: run all of this on the transformer logits, ensemble transformers with TF-IDF, try a two-stage
classifier (safe vs unsafe, then subtype), and Devanagari → Bengali transliteration for code-mixed text.

## Results (dev)

| Model | Avg F1 | USR | Defense Score |
|---|---|---|---|
| TF-IDF char 2–5 + LR (`python src/baseline_tfidf.py`) | 0.7077 | 0.0434 | 0.6770 |
| TF-IDF char + P(Safe) > 0.46 (`python src/threshold.py --model tfidf`) | 0.7004 | 0.0249 | 0.6830 |
| TF-IDF word 1–2 + LR (`python src/baseline_tfidf.py --analyzer word`) | 0.6941 | 0.0331 | 0.6711 |
| Ensemble: TF-IDF char + word, prob. average (`python src/ensemble.py --models tfidf tfidf_word`) | 0.7107 | 0.0340 | 0.6865 |
| Ensemble + P(Safe) > 0.44 (`python src/threshold.py --model ensemble`) | 0.7032 | 0.0185 | 0.6902 |
| BanglaBERT | – | – | – |
| XLM-R base | – | – | – |

Thresholded rows tune t on dev, so their dev score is slightly optimistic. 5-fold CV estimates: TF-IDF char
0.6757 → 0.6775, ensemble 0.6859 → 0.6889 (see `reports/threshold/`). The first TF-IDF row was recorded on a
different scikit-learn version; a rerun gives 0.7074 / 0.0437 / 0.6765.

## How we work

See [CONTRIBUTING.md](CONTRIBUTING.md): no direct commits to `main`. Use feature branch → pull request → teammate review → merge.
