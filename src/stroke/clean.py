"""Pure cleaning functions. None of them mutate their input.

Imputation (e.g. of missing BMI) is deliberately NOT done here: it is part of the
model pipeline so statistics are learned from training folds only (no leakage).
"""

import logging

import pandas as pd

from stroke.config import BINARY, ID_COLUMN, TARGET

logger = logging.getLogger(__name__)

RARE_GENDER = "Other"


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Return a modelling-ready copy of the raw data.

    - age stays a float (115 patients have fractional ages, e.g. 0.08 years)
    - binary columns and the target stay as integer 0/1
    - ``id`` is dropped (an identifier, not a feature)
    - the single gender "Other" row is dropped (see :func:`drop_rare_gender`)
    - "Unknown" smoking status is kept as its own category
    - bmi NaNs are left alone
    """
    out = df.drop(columns=[ID_COLUMN]).copy()
    out["age"] = out["age"].astype(float)
    out[[*BINARY, TARGET]] = out[[*BINARY, TARGET]].astype(int)
    return drop_rare_gender(out).reset_index(drop=True)


def drop_rare_gender(df: pd.DataFrame) -> pd.DataFrame:
    """Drop rows with gender "Other".

    The raw data has exactly one such row. A single example cannot be learned from,
    and with stratified cross-validation it appears in only some folds, so the
    one-hot encoder meets an unseen category in the others. Dropping it is simpler
    and more honest than pretending we can model it.
    """
    mask = df["gender"] == RARE_GENDER
    if mask.any():
        logger.info("Dropping %d row(s) with gender=%r", int(mask.sum()), RARE_GENDER)
    return df.loc[~mask].copy()


def to_display_labels(df: pd.DataFrame) -> pd.DataFrame:
    """Map 0/1 columns to "No"/"Yes" for human-readable EDA tables only.

    Never feed the result to a model: keep the numeric columns for that.
    """
    out = df.copy()
    for col in [*BINARY, TARGET]:
        if col in out.columns:
            out[col] = out[col].map({0: "No", 1: "Yes"})
    return out
