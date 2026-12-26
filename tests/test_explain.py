import numpy as np
import pandas as pd
import pytest
from joblib import parallel_config

from stroke.config import FEATURES, TARGET
from stroke.explain import odds_ratios
from stroke.model import build_models


@pytest.fixture(autouse=True)
def _use_threads():
    """Starting worker processes takes longer than these small fits. Results are the same."""
    with parallel_config(backend="threading"):
        yield


def _ratios(pipe, x, y) -> dict[str, float]:
    return {row["factor"]: row["odds_ratio"] for row in odds_ratios(pipe, x, y, resamples=2)}


def test_odds_ratio_matches_a_hand_worked_table():
    # Hypertension: 20 of 100 had a stroke. No hypertension: 10 of 100.
    # Odds ratio = (20 / 80) / (10 / 90) = 2.25. Everything else is constant.
    x = pd.DataFrame(
        {
            "age": 50.0,
            "avg_glucose_level": 100.0,
            "bmi": 25.0,
            "hypertension": [1] * 100 + [0] * 100,
            "heart_disease": 0,
            "gender": "Female",
            "ever_married": "Yes",
            "work_type": "Private",
            "Residence_type": "Urban",
            "smoking_status": "never smoked",
        }
    )[FEATURES]
    y = pd.Series([1] * 20 + [0] * 80 + [1] * 10 + [0] * 90)
    unregularised = build_models()["logistic_regression"].set_params(model__alpha=1e-6)
    assert _ratios(unregularised, x, y)["Hypertension"] == pytest.approx(2.25, abs=0.01)


@pytest.mark.parametrize(
    ("factor", "column", "before", "after"),
    [
        ("Age, per 10 years", "age", 50.0, 60.0),
        ("Average glucose, per 50 mg/dL", "avg_glucose_level", 100.0, 150.0),
        ("BMI, per 5 points", "bmi", 25.0, 30.0),
        ("Gender: Male vs Female", "gender", "Female", "Male"),
    ],
)
def test_odds_ratio_is_the_change_in_predicted_odds(synthetic_df, factor, column, before, after):
    x, y = synthetic_df[FEATURES], synthetic_df[TARGET]
    x = x.assign(gender=np.where(np.arange(len(x)) % 3 == 0, "Male", "Female"))
    pipe = build_models()["logistic_regression"]
    ratio = _ratios(pipe, x, y)[factor]

    patient = pd.concat([x.iloc[[0]]] * 2, ignore_index=True)
    patient[column] = [before, after]
    risk = pipe.fit(x, y).predict_proba(patient)[:, 1]
    odds = risk / (1 - risk)
    assert ratio == pytest.approx(odds[1] / odds[0], abs=0.01)


def test_intervals_contain_the_estimate_and_repeat_exactly(synthetic_df):
    x, y = synthetic_df[FEATURES], synthetic_df[TARGET]
    pipe = build_models()["logistic_regression"]
    rows = odds_ratios(pipe, x, y, resamples=50)
    assert rows == odds_ratios(pipe, x, y, resamples=50)
    assert all(row["low"] <= row["odds_ratio"] <= row["high"] for row in rows)
    # Age is the real signal in the fixture, so its interval must stay clear of 1.
    assert next(row["low"] for row in rows if row["factor"] == "Age, per 10 years") > 1
