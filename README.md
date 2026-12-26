# Stroke Data Analysis

[![CI](https://github.com/L-Stanforth/stroke-data-analysis/actions/workflows/ci.yml/badge.svg)](https://github.com/L-Stanforth/stroke-data-analysis/actions/workflows/ci.yml)

Exploratory analysis and baseline machine-learning models on a public healthcare dataset of 5,110 patient records, asking how patient characteristics relate to stroke and how well simple models can pick out higher-risk records. The project covers data cleaning, EDA, a leakage-safe scikit-learn pipeline, cross-validated model comparison and an honest evaluation on imbalanced data.

> **Disclaimer:** this is an exploratory learning project. It is **not** a clinical or diagnostic tool and must not be used to make medical decisions.

## Approach

```mermaid
flowchart LR
    A[Raw CSV] --> B[Load and validate]
    B --> C[Clean]
    C --> D[EDA tables and figures]
    C --> E[Stratified 80/20 split]
    E --> F[5-fold stratified CV on train, repeated 10 times<br/>impute, scale, encode inside pipeline]
    F --> G[Pick best model by PR-AUC]
    G --> O[Odds ratios with 95% intervals]
    O --> I
    G --> T[Choose threshold for 80% recall<br/>on out-of-fold training predictions]
    T --> H[Score on held-out test set]
    D --> I[reports/]
    H --> I
```

Key decisions (each also documented in code):
- **Age stays a float.** 115 patients have fractional ages (youngest 0.08 years); the original script truncated them to 0.
- **BMI is not filled with 0.** 201 missing values are median-imputed *inside* the model pipeline, so the median is learned from training data only (no data leakage).
- **Binary columns stay numeric** (0/1) for modelling; "No"/"Yes" labels are used for display only.
- **One gender "Other" row is dropped**: a single example cannot be learned and breaks one-hot encoding in cross-validation folds.
- **"Unknown" smoking status (1,544 rows) is kept** as its own category rather than guessed.
- **No class weighting.** An earlier version used `class_weight="balanced"`, which ranked patients just as well but predicted an average risk of 32.5% when the real stroke rate is 4.9%. The imbalance is handled by choosing the decision threshold instead, so the predicted risks can be read as risks.
- **The threshold is chosen, not assumed.** It is the highest one that catches 80% of strokes in out-of-fold predictions on the training set. The test set plays no part in choosing it.

## Key findings

Stroke is rare here: 249 of 5,109 patients (4.9%). Full tables are in [`reports/eda_summary.md`](reports/eda_summary.md).

- **Age dominates:** stroke rate rises from 0.2% (under 18) and 0.5% (18-39) to 3.8% (40-59), 11.8% (60-79) and 21.5% (80+).
- **Hypertension:** 13.3% vs 4.0% without. **Heart disease:** 17.0% vs 4.2% without.
- **High glucose:** 12.9% for average glucose of 200+ mg/dL vs 3.6% below 100.
- **Smoking looks odd:** "formerly smoked" has the highest rate (7.9%) and "Unknown" the lowest (3.0%). These are raw rates and age is a confounder (the "Unknown" group includes many children), so they should not be read causally.

![Stroke rate by age band](reports/figures/eda_stroke_rate_by_age.png)

## Model results

Models: a baseline that predicts the average stroke rate for everyone, logistic regression and histogram gradient boosting. Cross-validation uses the 4,087-row training split; the model with the best mean PR-AUC is then scored on the 1,022-row held-out test set (50 strokes). Full detail: [`reports/model_report.md`](reports/model_report.md) and [`reports/metrics.json`](reports/metrics.json).

| Model (5-fold CV repeated 10 times, mean ± std) | ROC-AUC | PR-AUC | Brier score (lower is better) |
|---|---|---|---|
| Baseline | 0.500 | 0.049 | 0.046 |
| Logistic regression | **0.838 ± 0.022** | **0.182 ± 0.029** | **0.043 ± 0.001** |
| Hist. gradient boosting | 0.822 ± 0.020 | 0.178 ± 0.029 | 0.047 ± 0.002 |

**Held-out test (logistic regression, flagging patients at 5.1% predicted risk or more):**
- It finds 41 of 50 strokes: recall 82%, with a 95% interval of 69% to 90%.
- It flags 30% of patients, and 13.5% of those had a stroke (263 false alarms among 972 non-stroke patients).
- The average predicted risk is 5.0%, against an actual rate of 4.9%.
- ROC-AUC 0.839, PR-AUC 0.270, Brier score 0.041.

![Confusion matrix, PR curve and calibration](reports/figures/model_test_results.png)

The model clearly beats chance (CV PR-AUC is almost 4 times the 0.049 baseline), but precision is low: most flagged patients did not have a stroke. That trade-off is typical of rare outcomes with weak features and is exactly why accuracy is the wrong yardstick here.

Logistic regression and gradient boosting are too close to separate on PR-AUC: logistic regression wins 27 of 50 folds, by 0.005 on average. The pipeline picks the higher mean, and logistic regression is also the simpler model to explain. Its predicted risks are better too: gradient boosting's Brier score is slightly worse than the baseline's.

The test set had already been scored once by the earlier version with class weighting and a 0.5 threshold, which found 40 of the 50 strokes. The changes since then were chosen on training data only, but this is not a first look at the test set.

### What the model links to stroke

The logistic regression can be read directly as odds ratios. With the other factors held equal:

- **Age matters most:** each extra 10 years roughly doubles the odds of stroke (2.04, 95% interval 1.85 to 2.28).
- **Hypertension** goes with 1.67 times the odds (1.16 to 2.34), and **each extra 50 mg/dL of glucose** with 1.23 times (1.08 to 1.39).
- **Nothing else shows a clear link.** The intervals for heart disease, smoking, BMI, gender, marriage, work and residence all include 1. Heart disease looked important in the raw rates above (17.0% vs 4.2%), but most of that gap goes once age is accounted for.

![Odds ratios with 95% intervals](reports/figures/model_odds_ratios.png)

These are associations, not causes. The intervals come from 1,000 bootstrap resamples of the training set.

### Why PR-AUC and recall rather than accuracy?
Always predicting "no stroke" scores about 95% accuracy while finding nobody. PR-AUC (average precision) focuses on the rare positive class, and a no-skill model scores roughly the prevalence (0.049), which makes the baseline easy to interpret. Recall shows how many strokes are caught. ROC-AUC is reported too but looks flattering on imbalanced data.

## Tech stack

Python 3.12, pandas, scikit-learn, MLflow (optional), matplotlib, pytest, ruff, uv, GitHub Actions.

## Setup, run and test

Requires [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/L-Stanforth/stroke-data-analysis.git
cd stroke-data-analysis
uv sync --locked
uv run stroke download # fetch the Kaggle CSV into data/raw/ (SHA-256 checked)
uv run stroke all      # or: stroke eda / stroke train; add --log-level DEBUG for detail
uv run pytest
uv run ruff check . && uv run ruff format --check .
```

Outputs are written to `reports/` and are deterministic (fixed `RANDOM_STATE`).

### Track runs with MLflow (optional)

```bash
uv sync --locked --extra tracking
uv run stroke train --track
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5001 # then open http://localhost:5001
```

Each tracked run logs its settings, metrics, reports and fitted model, so runs can be compared side by side. Everything stays on your machine: the store is a local SQLite file, no patient rows are logged, and MLflow's usage reporting is switched off when a run is logged. To switch it off for the UI as well, set `MLFLOW_DISABLE_TELEMETRY=true`. Models are saved in the `skops` format, which is safer to load than pickle.

![Two runs compared in MLflow](docs/mlflow_runs.png)

## Project structure

```
.
├── data/raw/                 # Kaggle CSV, downloaded by `stroke download` (not committed)
├── src/stroke/
│   ├── config.py             # paths, feature lists, random seed
│   ├── download.py           # fetch the Kaggle CSV and verify its SHA-256
│   ├── data.py               # load and validate (DataLoadError)
│   ├── clean.py              # pure cleaning functions
│   ├── eda.py                # stroke-rate tables, report, figures
│   ├── model.py              # pipelines, CV, test evaluation, reports
│   ├── explain.py            # odds ratios with bootstrap intervals
│   ├── tracking.py           # optional MLflow logging
│   └── cli.py                # `stroke download | eda | train | all`
├── tests/                    # pytest, small in-memory fixtures
├── reports/                  # generated: markdown, metrics.json, figures/
├── .github/workflows/ci.yml  # ruff + pytest + pipeline smoke test
└── pyproject.toml
```

## Dataset

[Stroke Prediction Dataset](https://www.kaggle.com/datasets/fedesoriano/stroke-prediction-dataset) by fedesoriano on Kaggle: 5,110 rows, 12 columns (age, gender, hypertension, heart disease, marital status, work and residence type, average glucose level, BMI, smoking status and a binary stroke outcome).

The CSV is **not committed** to this repository: its Kaggle licence is listed as "Data files © Original Authors", which doesn't clearly allow redistribution. `uv run stroke download` fetches it from Kaggle (no account or API token needed for public datasets) and checks it against a pinned SHA-256, so every run uses exactly the data the reports in `reports/` were built on.

## Limitations

- Small positive class (249 strokes; only 50 in the test set), so test metrics are noisy.
- Cross-sectional data: associations only, no causal claims or timing of events.
- "Unknown" smoking status is a large, ill-defined group, and age confounds several raw comparisons.
- No external validation; the data's origin and collection process are not well documented.
- Precision is low at the chosen threshold. The 80% recall target is a project choice, not a clinical one.

## Out of scope, and why

This project is finished. These were considered and left out:

- **More models or feature engineering:** with 249 strokes, the noise between folds is bigger than the likely gain.
- **SHAP:** it explains models that can't be read directly. Odds ratios do that job here without another dependency.
- **A separate calibration step:** it was tried, and it added nothing over removing the class weighting (cross-validated Brier score 0.043 either way).
- **Serving the model as an API:** this is not a clinical tool, so it shouldn't look like one.

## Licence

The code is released under the [MIT licence](LICENSE). The dataset is not part of this repository and keeps its own terms (see [Dataset](#dataset)).
