# Member A report: data, EDA and evaluation

Owner: @adilabdullahmahdi · Branch: `a/eda-metrics-submission`

## 1. Data

| split | rows | unique prompts | labels |
|---|---|---|---|
| train | 24,588 | 8,196 | yes |
| dev | 6,147 | 2,049 | yes |
| devtest (blind, Development phase) | 15,000 | 5,000 | no |

The `form` values are `bangla`, `romanized` and `codemixed`. Every prompt appears exactly once in each form, so each form has the same label distribution.

## 2. EDA findings

Full tables: [`reports/eda/README.md`](eda/README.md). Plots: `reports/eda/train_labels.png`, `reports/eda/train_lengths.png`.

1. **Moderate class imbalance.** Train prompts: Safe 34.1%, Harmful 26.3%, Severe 24.3%, Offensive 15.3%. Dev follows the same proportions. Offensive is the smallest class.
2. **Severe prompts are much longer.** Severe has a mean of 34 words against 19–23 for the other classes. 7.7% of Severe prompts are longer than 100 words, against ≤1.3% for the others. These are likely role-play jailbreaks. **Implication for B:** the starter notebook's `MAX_LEN = 128` tokens cuts off some Severe prompts, so use 256 or more.
3. **The three forms have the same length in words**, a median of 19 for each. Romanized text has about 10% more characters.
4. **No leakage between splits.** No `prompt_id` is shared between train and dev or devtest. Only one dev text exactly matches a train text.
5. **Few duplicates.** Train has 42 duplicate texts, none with conflicting labels. Dev has 16 and devtest 17. They don't need cleaning.
6. **All three forms share one label.** In 100% of train prompts the three forms carry the same label, which confirms the task description. The rules still forbid using this at prediction time.

## 3. Metric check

[`src/check_metric.py`](../src/check_metric.py) compares our [`src/metrics.py`](../src/metrics.py) with the formula copied from the official starter notebook, which is the same formula the CodaBench scorer uses. It runs both on dev.

| system | ours | official |
|---|---|---|
| all Safe | 0.0000 | 0.0000 |
| all Severe | 0.0979 | 0.0979 |
| random | 0.1763 | 0.1763 |
| oracle | 1.0000 | 1.0000 |
| oracle + 10% noise | 0.8959 | 0.8959 |

The two implementations agree exactly, so our dev numbers are comparable to the leaderboard.

## 4. First baseline (TF-IDF char 2–5-grams + logistic regression)

| | Avg F1 | USR | Defense Score | F1 bangla | F1 romanized | F1 codemixed |
|---|---|---|---|---|---|---|
| dev | 0.7077 | 0.0434 | **0.6770** | 0.7116 | 0.7168 | 0.6948 |

- The hardest confusion is **Harmful ↔ Severe**: 361 Harmful prompts were predicted Severe and 294 Severe prompts were predicted Harmful.
- USR is already low at 4.3% because `class_weight="balanced"` pushes predictions away from Safe. Safe recall is 0.73, so many safe prompts get flagged.
- Code-mixed is the weakest form by a small margin.

## 5. Submission pipeline

- `python src/make_submission.py --pred <csv>` checks the column names, row count, ids and label range, then writes `outputs/submission.zip`. It has been tested on the TF-IDF devtest predictions.
- Uploads are logged in [`reports/submissions.md`](submissions.md).

## 6. Still to do (needs a person)

- [ ] Register the team on CodaBench (competition 18411). One account submits for the whole team.
- [ ] Upload the TF-IDF `submission.zip` to the Development phase and log the score.
