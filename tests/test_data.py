import pandas as pd
import pytest

from stroke.data import DataLoadError, load_raw


def test_missing_file_raises(tmp_path):
    with pytest.raises(DataLoadError, match="not found"):
        load_raw(tmp_path / "nope.csv")


def test_missing_columns_raises(tmp_path):
    path = tmp_path / "bad.csv"
    pd.DataFrame({"id": [1], "age": [5]}).to_csv(path, index=False)
    with pytest.raises(DataLoadError, match="Missing expected columns"):
        load_raw(path)


def test_empty_file_raises(tmp_path):
    path = tmp_path / "empty.csv"
    path.write_text("")
    with pytest.raises(DataLoadError):
        load_raw(path)


def test_loads_valid_file_and_parses_na_bmi(tmp_path, raw_df):
    path = tmp_path / "ok.csv"
    raw_df.assign(bmi=raw_df["bmi"].astype(object).fillna("N/A")).to_csv(path, index=False)
    loaded = load_raw(path)
    assert len(loaded) == len(raw_df)
    assert loaded["bmi"].isna().sum() == 1
