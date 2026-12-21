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
    E --> F[5-fold stratified CV on train<br/>impute, scale, encode inside pipeline]
    F --> G[Pick best model by PR-AUC]
    G --> H[Score once on held-out test set]
    D --> I[reports/]
    H --> I
```

Key decisions (each also documented in code):
- **Age stays a float.** 115 patients have fractional ages (youngest 0.08 years); the original script truncated them to 0.
- **BMI is not filled with 0.** 201 missing values are median-imputed *inside* the model pipeline, so the median is learned from training data only (no data leakage).
- **Binary columns stay numeric** (0/1) for modelling; "No"/"Yes" labels are used for display only.
- **One gender "Other" row is dropped**: a single example cannot be learned and breaks one-hot encoding in cross-validation folds.
- **"Unknown" smoking status (1,544 rows) is kept** as its own category rather than guessed.

## Key findings

Stroke is rare here: 249 of 5,109 patients (4.9%). Full tables are in [`reports/eda_summary.md`](reports/eda_summary.md).

- **Age dominates:** stroke rate rises from 0.2% (under 18) and 0.5% (18-39) to 3.8% (40-59), 11.8% (60-79) and 21.5% (80+).
- **Hypertension:** 13.3% vs 4.0% without. **Heart disease:** 17.0% vs 4.2% without.
- **High glucose:** 12.9% for average glucose of 200+ mg/dL vs 3.6% below 100.
- **Smoking looks odd:** "formerly smoked" has the highest rate (7.9%) and "Unknown" the lowest (3.0%). These are raw rates and age is a confounder (the "Unknown" group includes many children), so they should not be read causally.

![Stroke rate by age band](reports/figures/eda_stroke_rate_by_age.png)

## Model results

Models: a stratified dummy baseline, logistic regression (`class_weight="balanced"`) and histogram gradient boosting (`class_weight="balanced"`). Cross-validation uses the 4,087-row training split; the best model by mean CV PR-AUC is scored once on the 1,022-row held-out test set (50 strokes). Full detail: [`reports/model_report.md`](reports/model_report.md) and [`reports/metrics.json`](reports/metrics.json).

| Model (5-fold CV, mean) | ROC-AUC | PR-AUC | Recall | Precision |
|---|---|---|---|---|
| Dummy baseline | 0.502 | 0.049 | 0.050 | 0.053 |
| Logistic regression | **0.839** | **0.192** | 0.819 | 0.139 |
| Hist. gradient boosting | 0.815 | 0.182 | 0.271 | 0.194 |

**Held-out test (logistic regression, threshold 0.5):** ROC-AUC 0.839, PR-AUC 0.259, recall 0.800 (40 of 50 strokes found), precision 0.135 (257 false alarms among 972 non-stroke patients).

![Confusion matrix and PR curve](reports/figures/model_test_results.png)

The models clearly beat chance (CV PR-AUC about 4x the 0.049 baseline, 5x on the small test set), but precision is low: at this threshold most flagged patients did not have a stroke. That trade-off is typical of rare outcomes with weak features and is exactly why accuracy is the wrong yardstick here.

Logistic regression and gradient boosting are statistically indistinguishable on PR-AUC: the gap (0.192 vs 0.182) is about a quarter of one fold-to-fold standard deviation (0.044 and 0.036). The pipeline picks the higher mean, and logistic regression is also the simpler model to explain. Its much higher recall (0.82 vs 0.27) mostly reflects where the 0.5 threshold falls for each model, not a better model.

### Why PR-AUC and recall rather than accuracy?
Always predicting "no stroke" scores about 95% accuracy while finding nobody. PR-AUC (average precision) focuses on the rare positive class, and a no-skill model scores roughly the prevalence (0.049), which makes the baseline easy to interpret. Recall shows how many strokes are caught. ROC-AUC is reported too but looks flattering on imbalanced data.

## Tech stack

Python 3.12, pandas, scikit-learn, matplotlib, pytest, ruff, uv, GitHub Actions.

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
- Default 0.5 threshold with low precision; not tuned or calibrated.

## Next steps

- Track experiments with MLflow.
- Calibrate predicted probabilities and tune the decision threshold for a chosen recall target.
- Add SHAP explanations for the models.
- Repeat cross-validation with more seeds to quantify variance, and try regularisation or feature engineering.

## Licence

The code is released under the [MIT licence](LICENSE). The dataset is not part of this repository and keeps its own terms (see [Dataset](#dataset)).
