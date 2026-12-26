"""Project-wide paths, constants and feature lists."""

from pathlib import Path

# Resolved from this file, so the CLI works from any working directory.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_CSV = PROJECT_ROOT / "data" / "raw" / "healthcare-dataset-stroke-data.csv"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

RANDOM_STATE = 42
TEST_SIZE = 0.2
CV_FOLDS = 5
CV_REPEATS = 10
TARGET_RECALL = 0.8  # the decision threshold is chosen to catch this share of strokes

TARGET = "stroke"
NUMERIC = ["age", "avg_glucose_level", "bmi"]
BINARY = ["hypertension", "heart_disease"]
CATEGORICAL = ["gender", "ever_married", "work_type", "Residence_type", "smoking_status"]
FEATURES = NUMERIC + BINARY + CATEGORICAL

ID_COLUMN = "id"
EXPECTED_COLUMNS = [ID_COLUMN, *FEATURES, TARGET]
