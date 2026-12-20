import pandas as pd

from stroke.clean import clean, to_display_labels


def test_keeps_fractional_age(raw_df):
    out = clean(raw_df)
    assert pd.api.types.is_float_dtype(out["age"])
    assert 0.08 in out["age"].tolist()


def test_binary_and_target_stay_numeric(raw_df):
    out = clean(raw_df)
    for col in ["hypertension", "heart_disease", "stroke"]:
        assert pd.api.types.is_integer_dtype(out[col])
        assert set(out[col]) <= {0, 1}


def test_drops_id_and_other_gender(raw_df):
    out = clean(raw_df)
    assert "id" not in out.columns
    assert "Other" not in set(out["gender"])
    assert len(out) == len(raw_df) - 1


def test_does_not_touch_bmi_nan(raw_df):
    out = clean(raw_df)
    assert out["bmi"].isna().sum() == 1  # the NaN row is not the "Other" row


def test_keeps_unknown_smoking(raw_df):
    assert "Unknown" in set(clean(raw_df)["smoking_status"])


def test_does_not_mutate_input(raw_df):
    before = raw_df.copy()
    clean(raw_df)
    pd.testing.assert_frame_equal(raw_df, before)


def test_display_labels_only_changes_copy(raw_df):
    cleaned = clean(raw_df)
    shown = to_display_labels(cleaned)
    assert set(shown["stroke"]) <= {"No", "Yes"}
    assert pd.api.types.is_integer_dtype(cleaned["stroke"])
