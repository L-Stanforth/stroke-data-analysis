"""Download tests use an in-memory zip and a fake urlopen, so they never hit the network."""

import io
import zipfile

import pytest

from stroke import cli, download
from stroke.data import DataLoadError

CSV_BYTES = b"col_a,col_b\n1,2\n"
CSV_SHA = download.sha256_of(CSV_BYTES)


def make_zip(name: str, data: bytes) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as zf:
        zf.writestr(name, data)
    return buffer.getvalue()


def test_extract_csv_returns_verified_bytes():
    assert download.extract_csv(make_zip("data.csv", CSV_BYTES), "data.csv", CSV_SHA) == CSV_BYTES


def test_extract_csv_rejects_checksum_mismatch():
    with pytest.raises(DataLoadError, match="Checksum mismatch"):
        download.extract_csv(make_zip("data.csv", CSV_BYTES), "data.csv", "0" * 64)


def test_extract_csv_rejects_missing_member():
    with pytest.raises(DataLoadError, match="not found in archive"):
        download.extract_csv(make_zip("other.csv", CSV_BYTES), "data.csv", CSV_SHA)


def test_extract_csv_rejects_non_zip():
    with pytest.raises(DataLoadError, match="not a valid zip"):
        download.extract_csv(b"<html>not a zip</html>", "data.csv", CSV_SHA)


class FakeResponse(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def test_download_raw_writes_file(tmp_path, monkeypatch):
    dest = tmp_path / "raw" / "data.csv"
    archive = make_zip("data.csv", CSV_BYTES)
    monkeypatch.setattr(
        download.urllib.request, "urlopen", lambda url, timeout: FakeResponse(archive)
    )
    monkeypatch.setattr(download, "EXPECTED_SHA256", CSV_SHA)
    assert download.download_raw(dest) == dest
    assert dest.read_bytes() == CSV_BYTES
    assert not dest.with_suffix(".csv.tmp").exists()


def fail_if_called(*args, **kwargs):
    raise AssertionError("should not download")


def test_download_raw_skips_existing_verified_file(tmp_path, monkeypatch):
    dest = tmp_path / "data.csv"
    dest.write_bytes(CSV_BYTES)
    monkeypatch.setattr(download.urllib.request, "urlopen", fail_if_called)
    monkeypatch.setattr(download, "EXPECTED_SHA256", CSV_SHA)
    assert download.download_raw(dest) == dest
    assert dest.read_bytes() == CSV_BYTES


def test_download_raw_rejects_existing_file_that_does_not_verify(tmp_path, monkeypatch):
    dest = tmp_path / "data.csv"
    dest.write_bytes(b"edited")
    monkeypatch.setattr(download.urllib.request, "urlopen", fail_if_called)
    monkeypatch.setattr(download, "EXPECTED_SHA256", CSV_SHA)
    with pytest.raises(DataLoadError, match="--force"):
        download.download_raw(dest)
    assert dest.read_bytes() == b"edited"


def test_download_raw_force_replaces_existing_file(tmp_path, monkeypatch):
    dest = tmp_path / "data.csv"
    dest.write_bytes(b"edited")
    archive = make_zip("data.csv", CSV_BYTES)
    monkeypatch.setattr(
        download.urllib.request, "urlopen", lambda url, timeout: FakeResponse(archive)
    )
    monkeypatch.setattr(download, "EXPECTED_SHA256", CSV_SHA)
    download.download_raw(dest, force=True)
    assert dest.read_bytes() == CSV_BYTES


def test_download_raw_wraps_network_errors(tmp_path, monkeypatch):
    def offline(url, timeout):
        raise OSError("network down")

    monkeypatch.setattr(download.urllib.request, "urlopen", offline)
    with pytest.raises(DataLoadError, match="Could not download"):
        download.download_raw(tmp_path / "data.csv")


def test_verify_raw_accepts_matching_file(tmp_path, monkeypatch):
    path = tmp_path / "data.csv"
    path.write_bytes(CSV_BYTES)
    monkeypatch.setattr(download, "EXPECTED_SHA256", CSV_SHA)
    assert download.verify_raw(path) == path


def test_verify_raw_rejects_edited_file(tmp_path, monkeypatch):
    path = tmp_path / "data.csv"
    path.write_bytes(b"edited")
    monkeypatch.setattr(download, "EXPECTED_SHA256", CSV_SHA)
    with pytest.raises(DataLoadError, match="--force"):
        download.verify_raw(path)


def test_verify_raw_rejects_missing_file(tmp_path):
    with pytest.raises(DataLoadError, match="stroke download"):
        download.verify_raw(tmp_path / "missing.csv")


def test_cli_all_stops_when_csv_does_not_verify(monkeypatch):
    # Whether or not data/raw holds the real CSV, it can't match this hash.
    monkeypatch.setattr(download, "EXPECTED_SHA256", "0" * 64)
    assert cli.main(["all"]) == 1
