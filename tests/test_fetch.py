"""Fetching the observational catalogues: verified or not kept."""

from __future__ import annotations

import hashlib
import zipfile
from importlib.resources import files
from pathlib import Path

import pytest

from cosmoebl.io.fetch import (
    CATALOGUES,
    fetch_catalogues,
    sha256_manifest_lines,
    sha256_of,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
RAW = REPO_ROOT / "data" / "raw"


def test_the_manifest_in_code_is_the_manifest_on_disk():
    """data/raw.sha256 is the sha256sum export of CATALOGUES, not a second truth."""
    recorded = {}
    for line in (REPO_ROOT / "data" / "raw.sha256").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        digest, name = line.split()
        recorded[name.lstrip("*")] = digest
    assert {item.name: item.sha256 for item in CATALOGUES} == recorded
    assert sorted(sha256_manifest_lines()) == sorted(
        f"{digest} *{name}" for name, digest in recorded.items()
    )


def test_every_fetchable_file_has_a_size_and_every_derived_file_a_note():
    for item in CATALOGUES:
        if item.fetchable:
            assert item.size_bytes and item.size_bytes > 0, item.name
        else:
            assert item.note, item.name


@pytest.fixture
def small_file():
    """The smallest fetchable catalogue, with its real bytes if we have them."""
    item = min((f for f in CATALOGUES if f.fetchable), key=lambda f: f.size_bytes or 0)
    path = RAW / item.name
    if not path.exists():
        pytest.skip("observational catalogues not available")
    return item, path.read_bytes()


def test_a_wrong_download_is_removed_and_a_right_one_kept(tmp_path, small_file):
    item, payload = small_file

    def wrong(url, destination: Path):
        destination.write_bytes(b"not the file")

    def right(url, destination: Path):
        destination.write_bytes(payload)

    [result] = fetch_catalogues(tmp_path, only=[item.name], downloader=wrong)
    assert result.status == "hash_mismatch"
    assert not (tmp_path / item.name).exists()
    assert not list(tmp_path.glob("*.part"))

    [result] = fetch_catalogues(tmp_path, only=[item.name], downloader=right)
    assert result.status == "downloaded"
    assert sha256_of(tmp_path / item.name) == item.sha256

    # Present and correct: the downloader must not even be called.
    def never(url, destination: Path):
        raise AssertionError("re-downloaded a verified file")

    [result] = fetch_catalogues(tmp_path, only=[item.name], downloader=never)
    assert result.status == "present"

    # Unless forced.
    [result] = fetch_catalogues(tmp_path, only=[item.name], downloader=right, force=True)
    assert result.status == "downloaded"


def test_derived_files_are_reported_not_downloaded(tmp_path):
    calls: list[str] = []

    def spy(url, destination: Path):
        calls.append(url)

    results = fetch_catalogues(tmp_path, only=["Hz_data_32points.xlsx"], downloader=spy)
    assert [r.status for r in results] == ["manual"]
    assert "catalogues.zip" in results[0].detail
    assert calls == []


def test_derived_files_ship_where_the_note_says():
    archive = files("cosmoebl.data").joinpath("catalogues.zip")
    with archive.open("rb") as stream, zipfile.ZipFile(stream) as bundle:
        for item in CATALOGUES:
            if not item.fetchable:
                assert hashlib.sha256(bundle.read(item.name)).hexdigest() == item.sha256


def test_a_present_derived_file_with_the_wrong_hash_is_flagged(tmp_path):
    (tmp_path / "quasar_lusso2020_real.csv").write_text("z,logF_UV\n", encoding="utf-8")
    [result] = fetch_catalogues(tmp_path, only=["quasar_lusso2020_real.csv"])
    assert result.status == "hash_mismatch"
    assert not result.ok


def test_a_download_failure_is_an_outcome(tmp_path):
    def offline(url, destination: Path):
        raise OSError("offline")

    [result] = fetch_catalogues(tmp_path, only=["data_MM20.dat"], downloader=offline)
    assert result.status == "failed"
    assert "offline" in result.detail
    assert list(tmp_path.iterdir()) == []


def test_unknown_names_are_refused(tmp_path):
    with pytest.raises(ValueError, match="Unknown catalogue"):
        fetch_catalogues(tmp_path, only=["nope.dat"])
