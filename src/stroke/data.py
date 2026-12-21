"""Loading and validating the raw stroke CSV."""

import logging
from pathlib import Path

import pandas as pd

from stroke.config import EXPECTED_COLUMNS, RAW_CSV

logger = logging.getLogger(__name__)


class DataLoadError(Exception):
    """Raised when the raw data file is missing, unreadable or has the wrong schema."""


def load_raw(path: Path = RAW_CSV) -> pd.DataFrame:
    """Read the raw CSV and check that all expected columns are present.

    The CSV marks missing BMI as the string ``N/A``; pandas parses that as NaN.

    Raises:
        DataLoadError: if the file is missing, empty, unparsable or lacks columns.
    """
    path = Path(path)
    try:
        df = pd.read_csv(path)
    except FileNotFoundError as exc:
        raise DataLoadError(f"Data file not found: {path}. Run `stroke download` first.") from exc
    except (pd.errors.EmptyDataError, pd.errors.ParserError) as exc:
        raise DataLoadError(f"Could not read {path}: {exc}") from exc

    missing = [col for col in EXPECTED_COLUMNS if col not in df.columns]
    if missing:
        raise DataLoadError(f"Missing expected columns in {path.name}: {missing}")

    logger.info("Loaded %d rows and %d columns from %s", len(df), df.shape[1], path.name)
    return df
