"""Exploratory data analysis: stroke-rate tables, a markdown report and figures."""

import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless backend: no display needed (CI, servers)
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from stroke.config import FIGURES_DIR, REPORTS_DIR, TARGET  # noqa: E402

logger = logging.getLogger(__name__)

AGE_BINS = [0, 18, 40, 60, 80, float("inf")]
AGE_LABELS = ["0-17", "18-39", "40-59", "60-79", "80+"]
GLUCOSE_BINS = [0, 100, 126, 200, float("inf")]
GLUCOSE_LABELS = ["<100", "100-125", "126-199", "200+"]


def age_band(age: pd.Series) -> pd.Series:
    """Bin ages into 0-17, 18-39, 40-59, 60-79 and 80+ (lower bound inclusive)."""
    return pd.cut(age, bins=AGE_BINS, labels=AGE_LABELS, right=False)


def glucose_band(glucose: pd.Series) -> pd.Series:
    """Bin average glucose (mg/dL) into <100, 100-125, 126-199 and 200+.

    The cut-offs are conventional fasting-glucose thresholds used purely for
    grouping; they are not a diagnosis.
    """
    return pd.cut(glucose, bins=GLUCOSE_BINS, labels=GLUCOSE_LABELS, right=False)


def stroke_rate_by(df: pd.DataFrame, group: pd.Series | str) -> pd.DataFrame:
    """Patients, strokes and stroke rate (%) per group, in the group's natural order."""
    key = df[group] if isinstance(group, str) else group
    grouped = df.groupby(key, observed=True)[TARGET].agg(patients="count", strokes="sum")
    grouped["stroke_rate_pct"] = (grouped["strokes"] / grouped["patients"] * 100).round(2)
    grouped.index.name = key.name
    return grouped


def build_tables(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Compute all stroke-rate tables from the cleaned (numeric 0/1) data."""
    return {
        "Age band": stroke_rate_by(df, age_band(df["age"]).rename("age_band")),
        "Hypertension": stroke_rate_by(df, "hypertension"),
        "Heart disease": stroke_rate_by(df, "heart_disease"),
        "Smoking status": stroke_rate_by(df, "smoking_status"),
        "Average glucose (mg/dL)": stroke_rate_by(
            df, glucose_band(df["avg_glucose_level"]).rename("glucose_band")
        ),
    }


def to_markdown_table(df: pd.DataFrame) -> str:
    """Render a DataFrame (index included) as a GitHub markdown table, no extra deps."""
    frame = df.reset_index()
    header = "| " + " | ".join(str(c) for c in frame.columns) + " |"
    divider = "|" + "|".join("---" for _ in frame.columns) + "|"
    rows = ["| " + " | ".join(str(v) for v in row) + " |" for row in frame.itertuples(index=False)]
    return "\n".join([header, divider, *rows])


def _bar(table: pd.DataFrame, title: str, xlabel: str, path: Path, overall: float) -> None:
    """Save a bar chart of stroke rate per group with the overall rate as a reference."""
    fig, ax = plt.subplots(figsize=(7, 4))
    labels = [str(i) for i in table.index]
    bars = ax.bar(labels, table["stroke_rate_pct"], color="#3b6ea5")
    ax.bar_label(bars, fmt="%.1f%%", padding=2)
    ax.axhline(overall, color="#c0392b", linestyle="--", label=f"Overall ({overall:.1f}%)")
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Stroke rate (%)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def make_figures(
    df: pd.DataFrame, tables: dict[str, pd.DataFrame], out_dir: Path = FIGURES_DIR
) -> list[Path]:
    """Write the EDA figures and return their paths."""
    out_dir.mkdir(parents=True, exist_ok=True)
    overall = df[TARGET].mean() * 100
    paths = []

    specs = [
        ("Age band", "eda_stroke_rate_by_age.png", "Stroke rate by age band", "Age band (years)"),
        (
            "Average glucose (mg/dL)",
            "eda_stroke_rate_by_glucose.png",
            "Stroke rate by average glucose level",
            "Average glucose (mg/dL)",
        ),
        (
            "Smoking status",
            "eda_stroke_rate_by_smoking.png",
            "Stroke rate by smoking status",
            "Smoking status",
        ),
    ]
    for key, filename, title, xlabel in specs:
        path = out_dir / filename
        _bar(tables[key], title, xlabel, path, overall)
        paths.append(path)

    # Hypertension and heart disease side by side (0 = no, 1 = yes).
    fig, axes = plt.subplots(1, 2, figsize=(8, 4), sharey=True)
    for ax, key in zip(axes, ["Hypertension", "Heart disease"], strict=True):
        table = tables[key].rename(index={0: "No", 1: "Yes"})
        bars = ax.bar([str(i) for i in table.index], table["stroke_rate_pct"], color="#3b6ea5")
        ax.bar_label(bars, fmt="%.1f%%", padding=2)
        ax.axhline(overall, color="#c0392b", linestyle="--")
        ax.set_title(key)
        ax.set_xlabel("Condition present")
    axes[0].set_ylabel("Stroke rate (%)")
    fig.suptitle("Stroke rate by hypertension and heart disease (dashed = overall rate)")
    fig.tight_layout()
    path = out_dir / "eda_stroke_rate_by_conditions.png"
    fig.savefig(path, dpi=130)
    plt.close(fig)
    paths.append(path)
    return paths


def write_report(df: pd.DataFrame, tables: dict[str, pd.DataFrame], path: Path) -> None:
    """Write ``eda_summary.md`` with dataset overview and every stroke-rate table."""
    n_pos = int(df[TARGET].sum())
    lines = [
        "# Exploratory data analysis",
        "",
        "Generated by `uv run stroke eda`. Not a clinical analysis.",
        "",
        "## Overview",
        "",
        f"- Patients (after cleaning): **{len(df):,}**",
        f"- Strokes: **{n_pos}** ({n_pos / len(df) * 100:.1f}%): heavily imbalanced classes",
        f"- Missing BMI: **{int(df['bmi'].isna().sum())}** (left as NaN; imputed in the model)",
        f"- Age range: {df['age'].min():.2f} to {df['age'].max():.0f} years",
        "",
        "## Numeric summary",
        "",
        to_markdown_table(
            df[["age", "avg_glucose_level", "bmi"]].describe().round(2).T.rename_axis("feature")
        ),
        "",
        "## Stroke rate by group",
        "",
        "Rates are descriptive, not causal: groups differ in age and other factors.",
        "",
    ]
    for title, table in tables.items():
        lines += [f"### {title}", "", to_markdown_table(table), ""]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def run_eda(df: pd.DataFrame, reports_dir: Path = REPORTS_DIR) -> dict[str, pd.DataFrame]:
    """Run the full EDA: tables, markdown report and figures. Returns the tables."""
    tables = build_tables(df)
    write_report(df, tables, reports_dir / "eda_summary.md")
    figures = make_figures(df, tables, reports_dir / "figures")
    logger.info("Wrote EDA report and %d figures to %s", len(figures), reports_dir)
    return tables
