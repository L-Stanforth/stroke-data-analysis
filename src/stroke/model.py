"""Model pipelines, cross-validated comparison and held-out test evaluation.

Every transformation that learns from data (median imputation, scaling, one-hot
categories) lives inside a scikit-learn Pipeline, so it is fitted on training
data only. That prevents data leakage into cross-validation folds and the test set.
"""

import json
import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.compose import ColumnTransformer  # noqa: E402
from sklearn.dummy import DummyClassifier  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402
from sklearn.impute import SimpleImputer  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    ConfusionMatrixDisplay,
    PrecisionRecallDisplay,
    average_precision_score,
    confusion_matrix,
    f1_score,
    make_scorer,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.preprocessing import OneHotEncoder, StandardScaler  # noqa: E402

from stroke.config import (  # noqa: E402
    BINARY,
    CATEGORICAL,
    CV_FOLDS,
    FEATURES,
    NUMERIC,
    RANDOM_STATE,
    REPORTS_DIR,
    TARGET,
    TEST_SIZE,
)

logger = logging.getLogger(__name__)

SELECTION_METRIC = "pr_auc"
CV_SCORING = {
    "roc_auc": "roc_auc",
    "pr_auc": "average_precision",
    "recall": "recall",
    "precision": make_scorer(precision_score, zero_division=0),
    "f1": make_scorer(f1_score, zero_division=0),
}


def build_preprocessor() -> ColumnTransformer:
    """Impute and scale numerics, pass binaries through, one-hot encode categoricals."""
    numeric = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    return ColumnTransformer(
        [
            ("numeric", numeric, NUMERIC),
            ("binary", "passthrough", BINARY),
            ("categorical", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
        ]
    )


def build_models() -> dict[str, Pipeline]:
    """Return the candidate models, each as a full preprocessing + estimator pipeline."""
    estimators = {
        # Predicts at random in proportion to class frequency: the "no skill" reference.
        "dummy_baseline": DummyClassifier(strategy="stratified", random_state=RANDOM_STATE),
        "logistic_regression": LogisticRegression(
            class_weight="balanced", max_iter=1000, random_state=RANDOM_STATE
        ),
        "hist_gradient_boosting": HistGradientBoostingClassifier(
            class_weight="balanced", random_state=RANDOM_STATE
        ),
    }
    return {
        name: Pipeline([("preprocess", build_preprocessor()), ("model", est)])
        for name, est in estimators.items()
    }


def split_data(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Stratified train/test split so both sets keep the same stroke rate."""
    return train_test_split(
        df[FEATURES],
        df[TARGET],
        test_size=TEST_SIZE,
        stratify=df[TARGET],
        random_state=RANDOM_STATE,
    )


def cross_validate_models(
    models: dict[str, Pipeline], x_train: pd.DataFrame, y_train: pd.Series
) -> dict[str, dict[str, dict[str, float]]]:
    """Stratified 5-fold CV for each model. Returns mean and std per metric."""
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    results: dict[str, dict[str, dict[str, float]]] = {}
    for name, pipe in models.items():
        scores = cross_validate(pipe, x_train, y_train, cv=cv, scoring=CV_SCORING)
        results[name] = {
            metric: {
                "mean": round(float(scores[f"test_{metric}"].mean()), 4),
                "std": round(float(scores[f"test_{metric}"].std()), 4),
            }
            for metric in CV_SCORING
        }
        logger.info(
            "%s: CV PR-AUC %.3f, ROC-AUC %.3f, recall %.3f",
            name,
            results[name]["pr_auc"]["mean"],
            results[name]["roc_auc"]["mean"],
            results[name]["recall"]["mean"],
        )
    return results


def pick_best(cv_results: dict[str, dict[str, dict[str, float]]]) -> str:
    """Name of the model with the highest mean CV PR-AUC."""
    return max(cv_results, key=lambda name: cv_results[name][SELECTION_METRIC]["mean"])


def evaluate_on_test(pipe: Pipeline, x_test: pd.DataFrame, y_test: pd.Series) -> dict[str, object]:
    """Metrics at the 0.5 threshold plus the confusion matrix on the held-out test set."""
    proba = pipe.predict_proba(x_test)[:, 1]
    pred = (proba >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()
    return {
        "roc_auc": round(float(roc_auc_score(y_test, proba)), 4),
        "pr_auc": round(float(average_precision_score(y_test, proba)), 4),
        "recall": round(float(recall_score(y_test, pred)), 4),
        "precision": round(float(precision_score(y_test, pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_test, pred, zero_division=0)), 4),
        "confusion_matrix": {
            "true_negative": int(tn),
            "false_positive": int(fp),
            "false_negative": int(fn),
            "true_positive": int(tp),
        },
    }


def plot_test_results(
    pipe: Pipeline, x_test: pd.DataFrame, y_test: pd.Series, name: str, path: Path
) -> None:
    """Save a confusion matrix and precision-recall curve for the held-out test set."""
    fig, (ax_cm, ax_pr) = plt.subplots(1, 2, figsize=(10, 4.8), layout="constrained")
    ConfusionMatrixDisplay.from_estimator(
        pipe, x_test, y_test, display_labels=["No stroke", "Stroke"], cmap="Blues", ax=ax_cm
    )
    ax_cm.set_title(f"Confusion matrix (threshold 0.5)\n{name}, held-out test set")
    PrecisionRecallDisplay.from_estimator(pipe, x_test, y_test, ax=ax_pr, name=name)
    ax_pr.axhline(y_test.mean(), color="grey", linestyle="--", label="No-skill (prevalence)")
    ax_pr.set_title("Precision-recall curve, held-out test set")
    ax_pr.legend(loc="upper right")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def _fmt(cell: dict[str, float]) -> str:
    return f"{cell['mean']:.3f} ± {cell['std']:.3f}"


def write_model_report(metrics: dict[str, object], path: Path) -> None:
    """Write ``model_report.md`` summarising CV and test results."""
    cv = metrics["cv"]
    test = metrics["test"]
    cm = test["confusion_matrix"]
    cols = list(CV_SCORING)
    lines = [
        "# Model report",
        "",
        "Generated by `uv run stroke train`. Exploratory only; **not a clinical tool**.",
        "",
        "## Setup",
        "",
        f"- Train rows: {metrics['n_train']:,}; held-out test rows: {metrics['n_test']:,} "
        "(stratified split)",
        f"- Stroke prevalence: {metrics['prevalence']:.1%}, so a no-skill model has a "
        f"PR-AUC of about {metrics['prevalence']:.3f}",
        f"- {CV_FOLDS}-fold stratified cross-validation on the training set; the best model "
        f"is chosen by mean CV {SELECTION_METRIC} and then scored once on the test set",
        "- Imputation, scaling and encoding are inside the pipeline (fitted on training data only)",
        "- Threshold-based metrics (recall, precision, F1) use the default 0.5 threshold",
        "",
        "## Cross-validation (mean ± std over folds)",
        "",
        "| model | " + " | ".join(cols) + " |",
        "|---|" + "|".join("---" for _ in cols) + "|",
    ]
    for name, row in cv.items():
        lines.append(f"| {name} | " + " | ".join(_fmt(row[c]) for c in cols) + " |")
    lines += [
        "",
        f"## Held-out test set: `{metrics['best_model']}`",
        "",
        "| " + " | ".join(cols) + " |",
        "|" + "|".join("---" for _ in cols) + "|",
        "| " + " | ".join(f"{test[c]:.3f}" for c in cols) + " |",
        "",
        "| | Predicted no stroke | Predicted stroke |",
        "|---|---|---|",
        f"| **Actual no stroke** | {cm['true_negative']} | {cm['false_positive']} |",
        f"| **Actual stroke** | {cm['false_negative']} | {cm['true_positive']} |",
        "",
        "![Confusion matrix and PR curve](figures/model_test_results.png)",
        "",
        "## Why not accuracy?",
        "",
        f"Only about {metrics['prevalence']:.1%} of patients had a stroke, so a model that "
        "always predicts 'no stroke' would score about "
        f"{1 - metrics['prevalence']:.1%} accuracy while finding nobody. Accuracy rewards "
        "that. PR-AUC (average precision) is used for model selection because it focuses on "
        "the rare positive class, and recall shows how many strokes are caught. ROC-AUC is "
        "reported for completeness but can look flattering on imbalanced data.",
        "",
        "## Caveats",
        "",
        f"- The test set has only {cm['false_negative'] + cm['true_positive']} stroke cases, "
        "so test metrics are noisy; compare them with the CV spread above.",
        "- With class weighting and a 0.5 threshold, precision is low: most flagged patients "
        "did not have a stroke. A different threshold would trade recall against precision.",
        "- No external validation, so results may not generalise.",
        "",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def run_training(df: pd.DataFrame, reports_dir: Path = REPORTS_DIR) -> dict[str, object]:
    """Compare models by CV, evaluate the best on the test set, write all reports."""
    x_train, x_test, y_train, y_test = split_data(df)
    models = build_models()
    cv_results = cross_validate_models(models, x_train, y_train)
    best_name = pick_best(cv_results)
    best = models[best_name].fit(x_train, y_train)
    test_results = evaluate_on_test(best, x_test, y_test)
    logger.info("Best model by CV %s: %s. Test: %s", SELECTION_METRIC, best_name, test_results)

    metrics: dict[str, object] = {
        "random_state": RANDOM_STATE,
        "n_train": int(len(x_train)),
        "n_test": int(len(x_test)),
        "prevalence": round(float(df[TARGET].mean()), 4),
        "selection_metric": SELECTION_METRIC,
        "best_model": best_name,
        "cv": cv_results,
        "test": test_results,
    }
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", "utf-8")
    plot_test_results(
        best, x_test, y_test, best_name, reports_dir / "figures" / "model_test_results.png"
    )
    write_model_report(metrics, reports_dir / "model_report.md")
    return metrics
