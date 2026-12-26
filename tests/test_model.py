import json
from functools import partial

import numpy as np
import pytest

from stroke.config import FEATURES, TARGET
from stroke.explain import odds_ratios
from stroke.model import (
    build_models,
    build_preprocessor,
    compare_top_two,
    evaluate_on_test,
    pick_best,
    run_training,
    split_data,
    threshold_for_recall,
    wilson_interval,
)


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


def test_threshold_is_the_highest_that_reaches_the_recall_target():
    y = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1])
    proba = np.array([0.1, 0.2, 0.3, 0.4, 0.55, 0.05, 0.35, 0.5, 0.6, 0.7])
    assert threshold_for_recall(y, proba, target=0.8) == 0.35  # 4 of the 5 positives
    assert threshold_for_recall(y, proba, target=0.6) == 0.5
    assert threshold_for_recall(y, proba, target=1.0) == 0.05


def test_wilson_interval_matches_a_known_value():
    low, high = wilson_interval(40, 50)
    assert low == pytest.approx(0.670, abs=0.001)
    assert high == pytest.approx(0.888, abs=0.001)


def test_compare_top_two_counts_folds_won():
    scores = {
        "a": {"pr_auc": np.array([0.3, 0.1, 0.3, 0.3])},
        "b": {"pr_auc": np.array([0.2, 0.2, 0.2, 0.2])},
        "c": {"pr_auc": np.array([0.0, 0.0, 0.0, 0.0])},
    }
    assert compare_top_two(scores) == {
        "best": "a",
        "runner_up": "b",
        "mean_difference": 0.05,
        "folds_won": 3,
        "folds": 4,
    }


def test_evaluate_on_test_uses_the_given_threshold(synthetic_df):
    x, y = synthetic_df[FEATURES], synthetic_df[TARGET]
    pipe = build_models()["logistic_regression"].fit(x, y)
    everyone = evaluate_on_test(pipe, x, y, threshold=0.0)
    nobody = evaluate_on_test(pipe, x, y, threshold=1.1)
    assert (everyone["recall"], everyone["flagged"]) == (1.0, 1.0)
    assert (nobody["recall"], nobody["flagged"]) == (0.0, 0.0)
    assert sum(everyone["confusion_matrix"].values()) == len(y)


def test_logistic_regression_probabilities_match_the_stroke_rate(synthetic_df):
    x, y = synthetic_df[FEATURES], synthetic_df[TARGET]
    proba = build_models()["logistic_regression"].fit(x, y).predict_proba(x)[:, 1]
    assert proba.mean() == pytest.approx(y.mean(), abs=0.01)


def test_run_training_end_to_end_never_uses_test_rows_to_choose(
    synthetic_df, tmp_path, monkeypatch
):
    # Fewer repeats are enough here, and much faster.
    monkeypatch.setattr("stroke.model.CV_REPEATS", 2)
    monkeypatch.setattr("stroke.model.odds_ratios", partial(odds_ratios, resamples=20))
    metrics = run_training(synthetic_df, tmp_path)

    assert json.loads((tmp_path / "metrics.json").read_text()) == metrics
    assert metrics["best_model"] in (tmp_path / "model_report.md").read_text()
    assert (tmp_path / "figures" / "model_test_results.png").stat().st_size > 0

    # Scramble the test patients' features only. Everything chosen must stay the same.
    changed = synthetic_df.copy()
    _, x_test, _, _ = split_data(changed)
    changed.loc[x_test.index, "age"] = 1.0
    after = run_training(changed, tmp_path)
    for key in ("cv", "comparison", "best_model", "threshold", "odds_ratios"):
        assert after[key] == metrics[key]
    assert after["test"] != metrics["test"]
