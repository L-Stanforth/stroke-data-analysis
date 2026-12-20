import numpy as np
import pytest

from stroke.config import FEATURES, TARGET
from stroke.model import build_models, build_preprocessor, evaluate_on_test, pick_best, split_data


def test_preprocessor_imputes_bmi_and_has_no_nan(synthetic_df):
    assert synthetic_df["bmi"].isna().any()
    out = build_preprocessor().fit_transform(synthetic_df[FEATURES])
    assert not np.isnan(out).any()


def test_preprocessor_uses_train_median_only(synthetic_df):
    train = synthetic_df[FEATURES].iloc[:100].copy()
    test = synthetic_df[FEATURES].iloc[100:110].copy()
    train["bmi"] = 20.0
    test["bmi"] = np.nan
    other = test.copy()
    other["bmi"] = 100.0  # test-set values that must not influence the median

    pre = build_preprocessor().fit(train)
    numeric = pre.named_transformers_["numeric"]
    assert numeric.named_steps["impute"].statistics_[2] == pytest.approx(20.0)

    # A NaN test bmi becomes the train median (20), which is scaled with train stats,
    # so it should equal the transformed value of an explicit bmi of 20.
    explicit = test.copy()
    explicit["bmi"] = 20.0
    nan_out = pre.transform(test)
    explicit_out = pre.transform(explicit)
    np.testing.assert_allclose(nan_out, explicit_out)
    assert not np.allclose(pre.transform(other), nan_out)


def test_unseen_category_is_ignored(synthetic_df):
    pre = build_preprocessor().fit(synthetic_df[FEATURES])
    new = synthetic_df[FEATURES].head(3).copy()
    new["work_type"] = "Never_worked"
    assert pre.transform(new).shape[0] == 3


@pytest.mark.parametrize(
    "name", ["dummy_baseline", "logistic_regression", "hist_gradient_boosting"]
)
def test_pipeline_fits_and_predicts_probabilities(synthetic_df, name):
    assert synthetic_df[TARGET].nunique() == 2
    pipe = build_models()[name].fit(synthetic_df[FEATURES], synthetic_df[TARGET])
    proba = pipe.predict_proba(synthetic_df[FEATURES])
    assert proba.shape == (len(synthetic_df), 2)
    assert np.allclose(proba.sum(axis=1), 1.0)


def test_split_is_stratified(synthetic_df):
    _, _, y_train, y_test = split_data(synthetic_df)
    assert y_train.mean() == pytest.approx(y_test.mean(), abs=0.02)


def test_pick_best_uses_pr_auc():
    cv = {"a": {"pr_auc": {"mean": 0.1}}, "b": {"pr_auc": {"mean": 0.3}}}
    assert pick_best(cv) == "b"


def test_evaluate_on_test_returns_confusion_matrix(synthetic_df):
    x, y = synthetic_df[FEATURES], synthetic_df[TARGET]
    pipe = build_models()["logistic_regression"].fit(x, y)
    res = evaluate_on_test(pipe, x, y)
    cm = res["confusion_matrix"]
    assert sum(cm.values()) == len(y)
    assert 0 <= res["pr_auc"] <= 1
