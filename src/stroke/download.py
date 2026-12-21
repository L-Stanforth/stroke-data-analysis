"""Download the raw Kaggle CSV into ``data/raw/``.

The CSV isn't committed: its Kaggle licence is listed as "Data files © Original Authors", which
doesn't clearly allow redistribution. Kaggle serves public datasets without an API
token, so this only needs the standard library. The file is checked against a pinned
SHA-256, so every run (and CI) uses exactly the data the committed reports were built on.
"""

import hashlib
import io
import logging
import urllib.request
import zipfile
from pathlib import Path

from stroke.config import RAW_CSV
from stroke.data import DataLoadError

logger = logging.getLogger(__name__)

KAGGLE_DATASET = "fedesoriano/stroke-prediction-dataset"
DOWNLOAD_URL = f"https://www.kaggle.com/api/v1/datasets/download/{KAGGLE_DATASET}"
EXPECTED_SHA256 = "644d473b05d2797006bd94865e4f8bb057f0c721617911613c82c8fcfc707420"
TIMEOUT_SECONDS = 60


def sha256_of(data: bytes) -> str:
    """Return the hex SHA-256 digest of ``data``."""
    return hashlib.sha256(data).hexdigest()


def extract_csv(archive: bytes, member: str, expected_sha256: str | None = None) -> bytes:
    """Pull ``member`` out of a zip archive and check its SHA-256.

    ``expected_sha256`` defaults to the pinned ``EXPECTED_SHA256``.

    Raises:
        DataLoadError: if the archive is invalid, lacks the file or the checksum differs.
    """
    try:
        with zipfile.ZipFile(io.BytesIO(archive)) as zf:
            if member not in zf.namelist():
                raise DataLoadError(f"{member} not found in archive: {zf.namelist()}")
            data = zf.read(member)
    except zipfile.BadZipFile as exc:
        raise DataLoadError(f"Download is not a valid zip archive: {exc}") from exc
    expected = expected_sha256 or EXPECTED_SHA256
    actual = sha256_of(data)
    if actual != expected:
        raise DataLoadError(
            f"Checksum mismatch for {member}: expected {expected}, got {actual}. "
            "The upstream dataset may have changed."
        )
    return data


def verify_raw(path: Path = RAW_CSV) -> Path:
    """Check that the CSV at ``path`` matches the pinned SHA-256, so a run can't use other data.

    Raises:
        DataLoadError: if the file is missing or doesn't match.
    """
    path = Path(path)
    if not path.is_file():
        raise DataLoadError(f"Raw data file not found: {path}. Run `stroke download` first.")
    actual = sha256_of(path.read_bytes())
    if actual != EXPECTED_SHA256:
        raise DataLoadError(
            f"{path} doesn't match the pinned SHA-256 (got {actual}). "
            "Re-run `stroke download --force` to replace it with a fresh download."
        )
    return path


def download_raw(dest: Path = RAW_CSV, url: str = DOWNLOAD_URL, force: bool = False) -> Path:
    """Download and verify the raw CSV, writing it to ``dest``.

    When ``dest`` already exists and ``force`` isn't set, the existing file is checked
    against the pinned SHA-256 instead of downloading it again.
    The file is written to a temporary name first, so a failed run never leaves a
    partial CSV behind.

    Raises:
        DataLoadError: if the download fails, or the downloaded or existing file doesn't verify.
    """
    dest = Path(dest)
    if dest.exists() and not force:
        verify_raw(dest)
        logger.info("%s already exists and verifies; skipping download", dest.name)
        return dest
    logger.info("Downloading %s from Kaggle", KAGGLE_DATASET)
    try:
        with urllib.request.urlopen(url, timeout=TIMEOUT_SECONDS) as response:
            archive = response.read()
    except OSError as exc:
        raise DataLoadError(f"Could not download {url}: {exc}") from exc
    data = extract_csv(archive, dest.name)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(dest)
    logger.info("Wrote %s (%d bytes, SHA-256 verified)", dest, len(data))
    return dest
