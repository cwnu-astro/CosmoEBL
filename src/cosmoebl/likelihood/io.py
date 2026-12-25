"""Finding and conditioning the observational data files.

Explicit paths and local catalogues take precedence over the versioned data
bundled with the package. The search order lives here once.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from numpy.typing import NDArray

__all__ = ["DATA_SEARCH_DIRECTORIES", "invert_covariance", "resolve_data_file"]

DATA_SEARCH_DIRECTORIES: tuple[str, ...] = (".", "data/raw", "data", "../data")
"""Where a data file is looked for, relative to the search root, in order."""


def resolve_data_file(name: str | Path, *, search_from: Path | None = None) -> Path:
    """Locate a catalogue by name, or explain where it was looked for."""
    candidate = Path(name)
    if candidate.is_absolute():
        if candidate.exists():
            return candidate
        raise FileNotFoundError(f"{candidate} does not exist.")

    roots = [Path.cwd()]
    if search_from is not None:
        roots.insert(0, Path(search_from))
    # The repository root, so a checkout works without setting anything.
    roots.append(Path(__file__).resolve().parents[3])

    tried: list[Path] = []
    for root in roots:
        for directory in DATA_SEARCH_DIRECTORIES:
            path = (root / directory / candidate).resolve()
            if path in tried:
                continue
            tried.append(path)
            if path.exists():
                return path

    from cosmoebl.io.bundled import default_catalogue_directory
    from cosmoebl.io.fetch import CATALOGUES

    if str(candidate) in {item.name for item in CATALOGUES}:
        return default_catalogue_directory() / candidate

    raise FileNotFoundError(
        f"Cannot find {candidate}. Looked in:\n  "
        + "\n  ".join(str(path) for path in tried[:12])
        + "\n\nSee data/README.md for where these catalogues come from."
    )


def invert_covariance(
    covariance: NDArray[np.float64], *, label: str = "covariance"
) -> tuple[NDArray[np.float64], dict[str, float | str]]:
    """Invert a symmetric covariance and report how well it went.

    A chi-square built on a badly conditioned inverse is wrong in a way that
    produces plausible numbers, so the conditioning is measured and returned
    rather than assumed. Falls back to a pseudo-inverse only when the direct
    inverse fails outright.
    """
    covariance = np.asarray(covariance, dtype=float)
    if covariance.ndim != 2 or covariance.shape[0] != covariance.shape[1]:
        raise ValueError(f"{label}: expected a square matrix, got shape {covariance.shape}.")
    if not np.allclose(covariance, covariance.T, atol=1e-10, rtol=0.0):
        raise ValueError(f"{label} is not symmetric.")

    try:
        inverse = np.linalg.inv(covariance)
        method = "inverse"
    except np.linalg.LinAlgError:
        inverse = np.linalg.pinv(covariance)
        method = "pseudo_inverse"

    identity_error = float(np.max(np.abs(inverse @ covariance - np.eye(covariance.shape[0]))))
    diagnostics: dict[str, float | str] = {
        "condition_number": float(np.linalg.cond(covariance)),
        "identity_error": identity_error,
        "method": method,
    }
    if identity_error > 1e-6:
        raise ValueError(
            f"{label}: inverting it leaves |C^-1 C - I| = {identity_error:.3g}, "
            f"condition number {diagnostics['condition_number']:.3g}. A chi-square built "
            "on this would be quietly wrong."
        )
    return np.asarray(inverse, dtype=np.float64), diagnostics
