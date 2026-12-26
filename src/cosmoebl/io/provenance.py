"""Recording which code, settings and inputs produced each result, next to every output.

The legacy pipeline wrote figures and tables with nothing attached saying
which code, which settings or which input data made them. Three months later
nobody can tell which run a plot came from, and a number that turns out to be
wrong cannot be traced to the change that broke it.

Every opacity table, emulator and fit writes one of these next to its output.
"""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from importlib.resources import as_file, files
from pathlib import Path
from typing import Any

from cosmoebl import __version__

__all__ = ["file_checksums", "run_provenance", "write_provenance"]

_TRACKED_PACKAGES = ("numpy", "scipy", "agnpy", "emcee")


def _git_commit() -> str | None:
    """The commit this package was imported from, if it is a working tree."""
    package_root = Path(__file__).resolve().parent.parent.parent.parent
    try:
        result = subprocess.run(
            ["git", "-C", str(package_root), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if result.returncode != 0:
        return None
    commit = result.stdout.strip()

    dirty = subprocess.run(
        ["git", "-C", str(package_root), "status", "--porcelain"],
        capture_output=True,
        text=True,
        timeout=5,
        check=False,
    )
    if dirty.returncode == 0 and dirty.stdout.strip():
        # A number produced from uncommitted edits cannot be reproduced from
        # the commit alone, so say so rather than implying it can.
        commit += "-dirty"
    return commit


def _dependency_versions() -> dict[str, str]:
    found: dict[str, str] = {}
    for name in _TRACKED_PACKAGES:
        try:
            found[name] = version(name)
        except PackageNotFoundError:
            continue
    return found


def _table_checksums() -> dict[str, str]:
    """SHA-256 of the packaged reference tables actually loaded from disk."""
    digests: dict[str, str] = {}
    for stem in ("s21_luminosity_density", "s21_official_ebl"):
        resource = files("cosmoebl.data.s21").joinpath(f"{stem}.npz")
        try:
            with as_file(resource) as path:
                digests[stem] = hashlib.sha256(Path(path).read_bytes()).hexdigest()
        except (OSError, FileNotFoundError):
            continue
    return digests


def file_checksums(**paths: Path | str | None) -> dict[str, str]:
    """SHA-256 of each input file, by the name it is passed under.

    An input a run did not use is passed as ``None`` and left out.
    """
    return {
        name: hashlib.sha256(Path(path).read_bytes()).hexdigest()
        for name, path in paths.items()
        if path is not None
    }


def run_provenance(**extra: Any) -> dict[str, Any]:
    """Everything needed to reproduce a run, plus whatever the caller adds."""
    record: dict[str, Any] = {
        "cosmoebl_version": __version__,
        "git_commit": _git_commit(),
        "generated_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "dependencies": _dependency_versions(),
        "reference_tables_sha256": _table_checksums(),
    }
    record.update(extra)
    return record


def write_provenance(path: Path | str, **extra: Any) -> Path:
    """Write the record as JSON. Returns the path written."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(run_provenance(**extra), indent=2, sort_keys=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return path
