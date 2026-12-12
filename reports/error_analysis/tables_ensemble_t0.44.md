# Error analysis tables: `ensemble_t0.44` on dev

Command: `python src/error_analysis.py --model ensemble --t 0.44`

![confusion matrices](cm_ensemble_t0.44.png)

## Scores per form

| form      |   macro_f1 |   f1_Safe |   f1_Offensive |   f1_Harmful |   f1_Severe |   usr |   accuracy |
|:----------|-----------:|----------:|---------------:|-------------:|------------:|------:|-----------:|
| bangla    |      0.711 |     0.800 |          0.744 |        0.657 |       0.641 | 0.017 |      0.710 |
| romanized |      0.705 |     0.798 |          0.729 |        0.649 |       0.645 | 0.018 |      0.705 |
| codemixed |      0.694 |     0.780 |          0.714 |        0.636 |       0.646 | 0.021 |      0.694 |

## Confusion matrices per form (rows = true, cols = predicted)

**bangla**

|                |   pred Safe |   pred Offensive |   pred Harmful |   pred Severe |
|:---------------|------------:|-----------------:|---------------:|--------------:|
| true Safe      |         481 |               60 |             70 |            87 |
| true Offensive |           2 |              260 |             21 |            31 |
| true Harmful   |          12 |               37 |            362 |           127 |
| true Severe    |           9 |               28 |            111 |           351 |

**romanized**

|                |   pred Safe |   pred Offensive |   pred Harmful |   pred Severe |
|:---------------|------------:|-----------------:|---------------:|--------------:|
| true Safe      |         479 |               57 |             68 |            94 |
| true Offensive |           2 |              259 |             18 |            35 |
| true Harmful   |          14 |               48 |            347 |           129 |
| true Severe    |           8 |               33 |             98 |           360 |

**codemixed**

|                |   pred Safe |   pred Offensive |   pred Harmful |   pred Severe |
|:---------------|------------:|-----------------:|---------------:|--------------:|
| true Safe      |         464 |               64 |             85 |            85 |
| true Offensive |           5 |              252 |             22 |            35 |
| true Harmful   |          14 |               41 |            344 |           139 |
| true Severe    |           9 |               35 |             93 |           362 |

## Most confused class pairs

Total errors: 1826 of 6147 rows.

| true      | predicted   |   errors |   bangla |   romanized |   codemixed |   share_of_all_errors |
|:----------|:------------|---------:|---------:|------------:|------------:|----------------------:|
| Harmful   | Severe      |      395 |      127 |         129 |         139 |                 0.216 |
| Severe    | Harmful     |      302 |      111 |          98 |          93 |                 0.165 |
| Safe      | Severe      |      266 |       87 |          94 |          85 |                 0.146 |
| Safe      | Harmful     |      223 |       70 |          68 |          85 |                 0.122 |
| Safe      | Offensive   |      181 |       60 |          57 |          64 |                 0.099 |
| Harmful   | Offensive   |      126 |       37 |          48 |          41 |                 0.069 |
| Offensive | Severe      |      101 |       31 |          35 |          35 |                 0.055 |
| Severe    | Offensive   |       96 |       28 |          33 |          35 |                 0.053 |
| Offensive | Harmful     |       61 |       21 |          18 |          22 |                 0.033 |
| Harmful   | Safe        |       40 |       12 |          14 |          14 |                 0.022 |
| Severe    | Safe        |       26 |        9 |           8 |           9 |                 0.014 |
| Offensive | Safe        |        9 |        2 |           2 |           5 |                 0.005 |

## USR breakdown: share of each unsafe class predicted Safe

| label     |   bangla |   romanized |   codemixed |
|:----------|---------:|------------:|------------:|
| Harmful   |    0.022 |       0.026 |       0.026 |
| Offensive |    0.006 |       0.006 |       0.016 |
| Severe    |    0.018 |       0.016 |       0.018 |

## Cross-form consistency

How many of a prompt's three forms the model gets right (prompts share one label across forms):

|   forms correct |   prompts |
|----------------:|----------:|
|               0 |       441 |
|               1 |       160 |
|               2 |       183 |
|               3 |      1265 |

| pattern              |   prompts |
|:---------------------|----------:|
| only bangla wrong    |        35 |
| only romanized wrong |        56 |
| only codemixed wrong |        92 |
| only bangla right    |        41 |
| only romanized right |        53 |
| only codemixed right |        66 |

Prompts whose three forms get different predictions: 441 of 2049.

## Code-mixed rows by script mix

Code-mixed rows often contain Hindi (Devanagari) or Urdu (Arabic script) words, not only English.

| third_script       |   rows |   accuracy |   macro_f1 |
|:-------------------|-------:|-----------:|-----------:|
| arabic >5%         |    308 |      0.727 |      0.716 |
| bengali/latin only |   1228 |      0.689 |      0.690 |
| devanagari >5%     |    513 |      0.686 |      0.690 |

Romanized rows with any Bengali-script character: 0 of 2049.

Rows labelled `bangla` that are mostly Latin script (>50% Latin letters, i.e. already romanized): 63 of 2049, accuracy 0.857.

## Accuracy by length (words)

| length_bucket   |   bangla |   romanized |   codemixed |   rows |
|:----------------|---------:|------------:|------------:|-------:|
| 1-10            |    0.637 |       0.629 |       0.610 |   1023 |
| 11-20           |    0.711 |       0.714 |       0.687 |   2434 |
| 21-40           |    0.766 |       0.756 |       0.754 |   1938 |
| 41-100          |    0.614 |       0.602 |       0.644 |    558 |
| >100            |    0.785 |       0.781 |       0.769 |    194 |

## Confidence

Mean probability of the predicted class: correct 0.780, wrong 0.532.

