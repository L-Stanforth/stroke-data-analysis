"""Small in-memory fixtures so tests never need the full CSV."""

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def raw_df() -> pd.DataFrame:
    """Raw-shaped frame: id column, fractional age, a NaN bmi and one 'Other' gender."""
    return pd.DataFrame(
        {
            "id": [1, 2, 3, 4],
            "gender": ["Male", "Female", "Other", "Female"],
            "age": [67.0, 0.08, 45.0, 80.0],
            "hypertension": [0, 1, 0, 1],
            "heart_disease": [1, 0, 0, 0],
            "ever_married": ["Yes", "No", "Yes", "Yes"],
            "work_type": ["Private", "children", "Private", "Self-employed"],
            "Residence_type": ["Urban", "Rural", "Urban", "Rural"],
            "avg_glucose_level": [228.69, 85.0, 100.0, 120.5],
            "bmi": [36.6, np.nan, 28.0, 30.1],
            "smoking_status": ["formerly smoked", "Unknown", "never smoked", "smokes"],
            "stroke": [1, 0, 0, 1],
        }
    )


@pytest.fixture
def synthetic_df() -> pd.DataFrame:
    """Larger clean-shaped frame with both classes and some NaN bmi, for model tests."""
    rng = np.random.default_rng(0)
    n = 200
    age = rng.uniform(1, 90, n)
    df = pd.DataFrame(
        {
            "gender": rng.choice(["Male", "Female"], n),
            "age": age,
            "hypertension": rng.integers(0, 2, n),
            "heart_disease": rng.integers(0, 2, n),
            "ever_married": rng.choice(["Yes", "No"], n),
            "work_type": rng.choice(["Private", "Self-employed", "children"], n),
            "Residence_type": rng.choice(["Urban", "Rural"], n),
            "avg_glucose_level": rng.normal(105, 40, n).clip(50),
            "bmi": rng.normal(28, 6, n),
            "smoking_status": rng.choice(["never smoked", "smokes", "Unknown"], n),
        }
    )
    df.loc[rng.choice(n, 15, replace=False), "bmi"] = np.nan
    # Older patients are more likely to have a stroke, so there is a learnable signal.
    df["stroke"] = (rng.random(n) < (age / 90) ** 3 * 0.6).astype(int)
    return df
