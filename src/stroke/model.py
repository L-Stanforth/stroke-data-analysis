"""Model pipelines, cross-validated comparison and held-out test evaluation.

Every transformation that learns from data (median imputation, scaling, one-hot
categories) lives inside a scikit-learn Pipeline, so it is fitted on training
data only. That prevents data leakage into cross-validation folds and the test set.
"""

import json
import logging
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from sklearn.calibration import calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    PrecisionRecallDisplay,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    RepeatedStratifiedKFold,
    StratifiedKFold,
    cross_val_predict,
    cross_validate,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from stroke.config import (
    BINARY,
    CATEGORICAL,
    CV_FOLDS,
    CV_REPEATS,
    FEATURES,
    NUMERIC,
    RANDOM_STATE,
    REPORTS_DIR,
    TARGET,
    TARGET_RECALL,
    TEST_SIZE,
)
from stroke.explain import odds_ratios, plot_odds_ratios

plt.switch_backend("Agg")  # headless backend: no display needed (CI, servers)
logger = logging.getLogger(__name__)

SELECTION_METRIC = "pr_auc"
CV_SCORING = {
    "roc_auc": "roc_auc",
    "pr_auc": "average_precision",
    "brier": "neg_brier_score",
}
Scores = dict[str, dict[str, np.ndarray]]  # model name -> metric -> one score per fold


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
        # Predicts the average stroke rate for everyone: the "no skill" reference.
        "dummy_baseline": DummyClassifier(strategy="prior"),
        # No class_weight: it pushes the predicted risks far above the real stroke rate. The
        # imbalance is handled by choosing the decision threshold instead.
        "logistic_regression": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
        "hist_gradient_boosting": HistGradientBoostingClassifier(random_state=RANDOM_STATE),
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
) -> Scores:
    """Repeated stratified CV for each model. Every model is scored on the same folds."""
    cv = RepeatedStratifiedKFold(n_splits=CV_FOLDS, n_repeats=CV_REPEATS, random_state=RANDOM_STATE)
    results: Scores = {}
    for name, pipe in models.items():
        # One process per fold. Left alone, gradient boosting gives every small fit all the CPU
        # cores, and its threads then spend minutes waiting on each other.
        scores = cross_validate(pipe, x_train, y_train, cv=cv, scoring=CV_SCORING, n_jobs=-1)
        results[name] = {metric: scores[f"test_{metric}"] for metric in CV_SCORING}
        results[name]["brier"] = -results[name]["brier"]  # scikit-learn negates error metrics
        logger.info(
            "%s: CV PR-AUC %.3f, ROC-AUC %.3f, Brier %.4f",
            name,
            *(results[name][metric].mean() for metric in ("pr_auc", "roc_auc", "brier")),
        )
    return results


def summarise(scores: Scores) -> dict[str, dict[str, dict[str, float]]]:
    """Mean and standard deviation over the folds for each model and metric."""
    return {
        name: {
            metric: {"mean": round(float(folds.mean()), 4), "std": round(float(folds.std()), 4)}
            for metric, folds in metrics.items()
        }
        for name, metrics in scores.items()
    }


def pick_best(cv_results: dict[str, dict[str, dict[str, float]]]) -> str:
    """Name of the model with the highest mean CV PR-AUC."""
    return max(cv_results, key=lambda name: cv_results[name][SELECTION_METRIC]["mean"])


def compare_top_two(scores: Scores) -> dict[str, object]:
    """Fold-by-fold comparison of the two models with the highest mean CV PR-AUC."""
    ranked = sorted(scores, key=lambda name: scores[name][SELECTION_METRIC].mean(), reverse=True)
    best, runner_up = ranked[:2]
    difference = scores[best][SELECTION_METRIC] - scores[runner_up][SELECTION_METRIC]
    return {
        "best": best,
        "runner_up": runner_up,
        "mean_difference": round(float(difference.mean()), 4),
        "folds_won": int((difference > 0).sum()),
        "folds": len(difference),
    }


def threshold_for_recall(y_true: ArrayLike, proba: ArrayLike, target: float) -> float:
    """Highest threshold that still catches at least ``target`` of the positive cases."""
    _, recall, thresholds = precision_recall_curve(y_true, proba)
    # Recall falls as the threshold rises, and has one extra trailing value with no threshold.
    return float(thresholds[np.flatnonzero(recall[:-1] >= target)[-1]])


def choose_threshold(pipe: Pipeline, x_train: pd.DataFrame, y_train: pd.Series) -> float:
    """Pick the threshold from out-of-fold training predictions, never from the test set."""
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    proba = cross_val_predict(pipe, x_train, y_train, cv=cv, method="predict_proba")[:, 1]
    return threshold_for_recall(y_train, proba, TARGET_RECALL)


def wilson_interval(successes: int, total: int) -> tuple[float, float]:
    """95% Wilson score interval for a proportion. Reliable for small samples."""
    z = 1.96
    share = successes / total
    centre = share + z**2 / (2 * total)
    margin = z * math.sqrt(share * (1 - share) / total + z**2 / (4 * total**2))
    scale = 1 + z**2 / total
    return (centre - margin) / scale, (centre + margin) / scale


def evaluate_on_test(
    pipe: Pipeline, x_test: pd.DataFrame, y_test: pd.Series, threshold: float
) -> dict[str, object]:
    """Probability metrics, and classification metrics at ``threshold``, on the test set."""
    proba = pipe.predict_proba(x_test)[:, 1]
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()
    return {
        "roc_auc": round(float(roc_auc_score(y_test, proba)), 4),
        "pr_auc": round(float(average_precision_score(y_test, proba)), 4),
        "brier": round(float(brier_score_loss(y_test, proba)), 4),
        "mean_predicted_risk": round(float(proba.mean()), 4),
        "stroke_rate": round(float(y_test.mean()), 4),
        "recall": round(float(recall_score(y_test, pred)), 4),
        "recall_95_interval": [round(bound, 4) for bound in wilson_interval(int(tp), int(tp + fn))],
        "precision": round(float(precision_score(y_test, pred, zero_division=0)), 4),
        "flagged": round(float(pred.mean()), 4),
        "confusion_matrix": {
            "true_negative": int(tn),
            "false_positive": int(fp),
            "false_negative": int(fn),
            "true_positive": int(tp),
        },
    }


def plot_test_results(
    pipe: Pipeline, x_test: pd.DataFrame, y_test: pd.Series, threshold: float, path: Path
) -> None:
    """Save the confusion matrix, precision-recall curve and calibration for the test set."""
    proba = pipe.predict_proba(x_test)[:, 1]
    fig, (ax_cm, ax_pr, ax_cal) = plt.subplots(1, 3, figsize=(15, 4.8), layout="constrained")
    ConfusionMatrixDisplay.from_predictions(
        y_test,
        (proba >= threshold).astype(int),
        display_labels=["No stroke", "Stroke"],
        cmap="Blues",
        ax=ax_cm,
    )
    ax_cm.set_title(f"Confusion matrix (flag at {threshold:.1%} risk)")
    PrecisionRecallDisplay.from_predictions(y_test, proba, ax=ax_pr, name="Model")
    ax_pr.axhline(y_test.mean(), color="grey", linestyle="--", label="No-skill (stroke rate)")
    ax_pr.set_title("Precision-recall curve")
    ax_pr.legend(loc="upper right")
    # Five equal-sized groups: with only 50 strokes, more would leave some almost empty.
    actual, predicted = calibration_curve(y_test, proba, n_bins=5, strategy="quantile")
    limit = 1.1 * max(actual.max(), predicted.max())
    ax_cal.plot([0, limit], [0, limit], color="grey", linestyle="--", label="Perfect")
    ax_cal.plot(predicted, actual, marker="o", label="Model, by fifth of patients")
    ax_cal.set(
        title="Calibration", xlabel="Average predicted risk", ylabel="Share who had a stroke"
    )
    ax_cal.legend(loc="upper left")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def _fmt(cell: dict[str, float]) -> str:
    return f"{cell['mean']:.3f} ± {cell['std']:.3f}"


def write_model_report(metrics: dict[str, object], path: Path) -> None:
    """Write ``model_report.md`` summarising CV and test results."""
    cv = metrics["cv"]
    test = metrics["test"]
    versus = metrics["comparison"]
    cm = test["confusion_matrix"]
    strokes = cm["false_negative"] + cm["true_positive"]
    low, high = test["recall_95_interval"]
    prevalence = metrics["prevalence"]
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
        f"- Stroke prevalence: {prevalence:.1%}. The baseline predicts that rate for everyone, "
        f"which gives a PR-AUC of about {prevalence:.3f} and a Brier score of about "
        f"{prevalence * (1 - prevalence):.3f}",
        f"- {CV_FOLDS}-fold stratified cross-validation, repeated {CV_REPEATS} times, on the "
        f"training set; the best model is the one with the highest mean {SELECTION_METRIC}",
        "- Imputation, scaling and encoding are inside the pipeline (fitted on training data only)",
        "- No class weighting: it inflates the predicted risks far above the real stroke rate",
        "",
        "## Cross-validation (mean ± std over folds)",
        "",
        "Higher is better for ROC-AUC and PR-AUC. Lower is better for the Brier score, which "
        "measures how far the predicted risks are from what happened.",
        "",
        "| model | " + " | ".join(cols) + " |",
        "|---|" + "|".join("---" for _ in cols) + "|",
    ]
    for name, row in cv.items():
        lines.append(f"| {name} | " + " | ".join(_fmt(row[c]) for c in cols) + " |")
    lines += [
        "",
        f"`{versus['best']}` beat `{versus['runner_up']}` on PR-AUC in {versus['folds_won']} of "
        f"{versus['folds']} folds, by {versus['mean_difference']:.3f} on average.",
        "",
        "## Decision threshold",
        "",
        f"Patients are flagged at a predicted risk of **{metrics['threshold']:.1%}** or more. "
        f"That is the highest threshold that catches {metrics['target_recall']:.0%} of strokes in "
        "out-of-fold predictions on the training set. The test set played no part in choosing it.",
        "",
        f"## Held-out test set: `{metrics['best_model']}`",
        "",
        "| Measure | Result |",
        "|---|---|",
        f"| ROC-AUC | {test['roc_auc']:.3f} |",
        f"| PR-AUC | {test['pr_auc']:.3f} |",
        f"| Brier score | {test['brier']:.4f} |",
        f"| Average predicted risk | {test['mean_predicted_risk']:.1%} "
        f"(actual stroke rate {test['stroke_rate']:.1%}) |",
        f"| Recall | {test['recall']:.1%} (95% interval {low:.0%} to {high:.0%}) |",
        f"| Precision | {test['precision']:.1%} |",
        f"| Patients flagged | {test['flagged']:.1%} |",
        "",
        "| | Predicted no stroke | Predicted stroke |",
        "|---|---|---|",
        f"| **Actual no stroke** | {cm['true_negative']} | {cm['false_positive']} |",
        f"| **Actual stroke** | {cm['false_negative']} | {cm['true_positive']} |",
        "",
        "![Confusion matrix, PR curve and calibration](figures/model_test_results.png)",
        "",
        "## What the model links to stroke",
        "",
        "Odds ratios from the logistic regression, fitted on the training set, with 95% bootstrap "
        "intervals. Above 1 means higher odds of stroke with the other factors held equal. If the "
        "interval includes 1, the data doesn't show a clear link. Categories are compared with "
        "the most common one.",
        "",
        "| Factor | Odds ratio | 95% interval |",
        "|---|---|---|",
        *(
            f"| {row['factor']} | {row['odds_ratio']:.2f} | {row['low']:.2f} to {row['high']:.2f} |"
            for row in metrics["odds_ratios"]
        ),
        "",
        "![Odds ratios](figures/model_odds_ratios.png)",
        "",
        "These are associations, not causes: the data can't show that changing a factor would "
        "change the risk. The model also shrinks its estimates towards no link, so ratios for very "
        "small groups look more certain than they are.",
        "",
        "## Why not accuracy?",
        "",
        f"Only about {prevalence:.1%} of patients had a stroke, so a model that "
        "always predicts 'no stroke' would score about "
        f"{1 - prevalence:.1%} accuracy while finding nobody. Accuracy rewards "
        "that. PR-AUC (average precision) is used for model selection because it focuses on "
        "the rare positive class, and recall shows how many strokes are caught. ROC-AUC is "
        "reported for completeness but can look flattering on imbalanced data.",
        "",
        "## Caveats",
        "",
        f"- The test set has only {strokes} stroke cases, so test metrics are noisy. The recall "
        "interval above shows how much.",
        "- The test set had already been scored once, by an earlier version of this model that "
        "used class weighting and a 0.5 threshold. The changes since then were chosen on "
        "training data only, but this is not a first look at the test set.",
        "- Precision is low: most flagged patients did not have a stroke. A higher threshold "
        "would flag fewer patients and miss more strokes.",
        "- Repeated folds reuse the same patients, so the share of folds won is a description "
        "and not a significance test.",
        "- No external validation, so results may not generalise.",
        "",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def run_training(
    df: pd.DataFrame, reports_dir: Path = REPORTS_DIR, track: bool = False
) -> dict[str, object]:
    """Compare models by CV, choose a threshold, evaluate once on the test set, write reports.

    With ``track``, the run is also logged to a local MLflow store.
    """
    x_train, x_test, y_train, y_test = split_data(df)
    models = build_models()
    scores = cross_validate_models(models, x_train, y_train)
    cv_results = summarise(scores)
    best_name = pick_best(cv_results)
    threshold = choose_threshold(models[best_name], x_train, y_train)
    best = models[best_name].fit(x_train, y_train)
    test_results = evaluate_on_test(best, x_test, y_test, threshold)
    logger.info("Best model by CV %s: %s. Test: %s", SELECTION_METRIC, best_name, test_results)

    metrics: dict[str, object] = {
        "random_state": RANDOM_STATE,
        "n_train": int(len(x_train)),
        "n_test": int(len(x_test)),
        "prevalence": round(float(df[TARGET].mean()), 4),
        "selection_metric": SELECTION_METRIC,
        "best_model": best_name,
        "target_recall": TARGET_RECALL,
        "threshold": round(threshold, 4),
        "cv": cv_results,
        "comparison": compare_top_two(scores),
        "test": test_results,
        "odds_ratios": odds_ratios(models["logistic_regression"], x_train, y_train),
    }
    reports_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = reports_dir / "metrics.json"
    report_path = reports_dir / "model_report.md"
    results_figure = reports_dir / "figures" / "model_test_results.png"
    odds_figure = reports_dir / "figures" / "model_odds_ratios.png"
    metrics_path.write_text(json.dumps(metrics, indent=2) + "\n", "utf-8")
    plot_test_results(best, x_test, y_test, threshold, results_figure)
    plot_odds_ratios(metrics["odds_ratios"], odds_figure)
    write_model_report(metrics, report_path)
    if track:
        from stroke.tracking import log_run  # MLflow is optional and slow to import

        log_run(metrics, best, CV_REPEATS, [metrics_path, report_path, results_figure, odds_figure])
    return metrics
