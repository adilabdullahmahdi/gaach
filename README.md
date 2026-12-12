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
  baseline_tfidf.py char n-gram TF-IDF + logistic regression baseline
  train_transformer.py  fine-tune BanglaBERT / XLM-R / MuRIL
  decision.py       shared helpers: load saved logits, P(Safe) > t decision rule
  ensemble.py       average saved logits/probabilities of several models
  threshold.py      USR-aware threshold sweep, Avg F1 vs USR trade-off
  error_analysis.py per-form confusion matrices, error tables, misclassified rows
  make_submission.py    predictions.csv -> submission.zip for Codabench
scripts/
  download_data.py  fetch train/dev/devtest from the task site
reports/            EDA, results tables, error analysis
docs/WORK_SPLIT.md  who does what
```

## Quick start

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt

python scripts/download_data.py
python src/eda.py
python src/baseline_tfidf.py                  # fast CPU baseline
python src/train_transformer.py --model csebuetnlp/banglabert   # needs a GPU (Colab is fine)
python src/make_submission.py --pred outputs/devtest_predictions.csv
```

Upload `outputs/submission.zip` to the Codabench development phase.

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

Thresholded rows tune t on dev, so their dev score is slightly optimistic; the 5-fold CV estimate is in
`reports/threshold/`. Error analysis: [reports/error_analysis.md](reports/error_analysis.md).

## How we work

See [CONTRIBUTING.md](CONTRIBUTING.md): no direct commits to `main`. Use feature branch → pull request → teammate review → merge.
