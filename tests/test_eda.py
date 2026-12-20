import pandas as pd

from stroke.clean import clean
from stroke.eda import age_band, build_tables, glucose_band, stroke_rate_by, to_markdown_table


def test_age_band_edges():
    ages = pd.Series([0.08, 17, 17.9, 18, 39.99, 40, 60, 79.9, 80, 82])
    bands = age_band(ages).astype(str).tolist()
    assert bands == [
        "0-17",
        "0-17",
        "0-17",
        "18-39",
        "18-39",
        "40-59",
        "60-79",
        "60-79",
        "80+",
        "80+",
    ]


def test_glucose_band_edges():
    bands = glucose_band(pd.Series([99.9, 100, 125.9, 126, 200])).astype(str).tolist()
    assert bands == ["<100", "100-125", "100-125", "126-199", "200+"]


def test_stroke_rate_by():
    df = pd.DataFrame({"hypertension": [0, 0, 1, 1], "stroke": [0, 1, 1, 1]})
    table = stroke_rate_by(df, "hypertension")
    assert table.loc[0, "stroke_rate_pct"] == 50.0
    assert table.loc[1, "stroke_rate_pct"] == 100.0


def test_build_tables_and_markdown(raw_df):
    tables = build_tables(clean(raw_df))
    assert "Age band" in tables
    md = to_markdown_table(tables["Age band"])
    assert md.startswith("| age_band |")
    assert "|---|" in md
