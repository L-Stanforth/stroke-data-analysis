"""Turn the logistic regression into odds ratios that can be read without knowing the model."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.utils import resample
from sklearn.utils.parallel import Parallel, delayed

from stroke.config import CATEGORICAL, RANDOM_STATE

BOOTSTRAP_RESAMPLES = 1000
# The model sees numeric features in standard deviations. These steps are easier to picture.
NUMERIC_STEPS = {
    "age": (10, "Age, per 10 years"),
    "avg_glucose_level": (50, "Average glucose, per 50 mg/dL"),
    "bmi": (5, "BMI, per 5 points"),
}
BINARY_LABELS = {"hypertension": "Hypertension", "heart_disease": "Heart disease"}
CATEGORY_LABELS = {
    "gender": "Gender",
    "ever_married": "Ever married",
    "work_type": "Work type",
    "Residence_type": "Residence",
    "smoking_status": "Smoking",
}


def _log_odds(pipe: Pipeline, references: dict[str, str]) -> dict[str, float]:
    """Log odds ratio per factor. Each category is compared with its reference category."""
    preprocess = pipe.named_steps["preprocess"]
    names = preprocess.get_feature_names_out()
    coefficients = dict(zip(names, pipe.named_steps["model"].coef_[0], strict=True))
    scale = preprocess.named_transformers_["numeric"].named_steps["scale"].scale_

    result = {
        label: coefficients[f"numeric__{column}"] * step / deviation
        for (column, (step, label)), deviation in zip(NUMERIC_STEPS.items(), scale, strict=True)
    }
    for column, label in BINARY_LABELS.items():
        result[label] = coefficients[f"binary__{column}"]
    for column, label in CATEGORY_LABELS.items():
        prefix, reference = f"categorical__{column}_", references[column]
        for name, value in coefficients.items():
            category = name.removeprefix(prefix)
            if name.startswith(prefix) and category != reference:
                difference = value - coefficients[prefix + reference]
                result[f"{label}: {category} vs {reference}"] = difference
    return result


def _fit_resample(
    pipe: Pipeline, x: pd.DataFrame, y: pd.Series, references: dict[str, str], seed: int
) -> dict[str, float]:
    x_sample, y_sample = resample(x, y, stratify=y, random_state=seed)
    return _log_odds(clone(pipe).fit(x_sample, y_sample), references)


def odds_ratios(
    pipe: Pipeline, x: pd.DataFrame, y: pd.Series, resamples: int = BOOTSTRAP_RESAMPLES
) -> list[dict[str, object]]:
    """Odds ratios with 95% bootstrap intervals, largest first. Pass training data only."""
    references = {column: x[column].mode()[0] for column in CATEGORICAL}  # most common value
    estimate = _log_odds(clone(pipe).fit(x, y), references)
    samples = pd.DataFrame(
        Parallel(n_jobs=-1)(
            delayed(_fit_resample)(pipe, x, y, references, RANDOM_STATE + i)
            for i in range(resamples)
        )
    )
    rows = [
        {
            "factor": factor,
            "odds_ratio": round(float(np.exp(value)), 2),
            "low": round(float(np.exp(samples[factor].quantile(0.025))), 2),
            "high": round(float(np.exp(samples[factor].quantile(0.975))), 2),
        }
        for factor, value in estimate.items()
    ]
    return sorted(rows, key=lambda row: row["odds_ratio"], reverse=True)


def plot_odds_ratios(rows: list[dict[str, object]], path: Path) -> None:
    """Save a forest plot: one dot and interval per factor, against a line at 1 (no link)."""
    frame = pd.DataFrame(rows[::-1])  # matplotlib draws the first row at the bottom
    clear = (frame["low"] > 1) | (frame["high"] < 1)
    fig, ax = plt.subplots(figsize=(9, 6), layout="constrained")
    for mask, colour, label in [
        (clear, "#1f77b4", "Interval excludes 1"),
        (~clear, "#999999", "Interval includes 1: no clear link"),
    ]:
        part = frame[mask]
        errors = [part["odds_ratio"] - part["low"], part["high"] - part["odds_ratio"]]
        ax.errorbar(part["odds_ratio"], part.index, xerr=errors, fmt="o", color=colour, label=label)
    ax.axvline(1, color="black", linewidth=1, linestyle="--")
    ax.set_xscale("log")
    ticks = [0.25, 0.5, 1, 2, 4]
    ax.set_xticks(ticks, [str(tick) for tick in ticks])
    ax.minorticks_off()
    ax.set_yticks(frame.index, frame["factor"])
    ax.set_xlabel("Odds ratio (log scale), with 95% interval")
    ax.set_title("What the model links to stroke, other factors held equal")
    fig.legend(loc="outside lower center", ncols=2)  # below the axes, clear of the intervals
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)
