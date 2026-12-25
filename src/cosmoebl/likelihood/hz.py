"""Cosmic-chronometer H(z) likelihood: 32 points, with the Moresco covariance where it applies.

Thirty-two points, split by provenance rather than by convenience: the
fifteen from Moresco et al. share stellar-population systematics and carry a
covariance built from them, while the other seventeen are independent
measurements and use their quoted errors alone.

    chi2 = sum_i (dH_i / sigma_i)^2  +  dH^T C_Moresco^-1 dH

The split matters. Treating all thirty-two as independent understates the
Moresco errors, and applying the covariance to all of them overstates the
others'. The counts are asserted on load, because a mis-parsed Reference
column would silently move points between the two treatments.

This term needs no nuisance parameters: H(z) constrains the expansion history
directly.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from cosmoebl.cosmology import Cosmology
from cosmoebl.likelihood.base import LogLikelihood
from cosmoebl.likelihood.io import invert_covariance, resolve_data_file

__all__ = [
    "DEFAULT_MORESCO_COMPONENTS",
    "HubbleData",
    "HubbleLikelihood",
    "build_moresco_covariance",
    "load_hubble_data",
]

DEFAULT_MORESCO_COMPONENTS: tuple[str, ...] = ("diag", "imf", "spsooo")
"""Systematic components summed into the Moresco covariance.

The published table also carries `slib` (stellar library) and `sps`
(population-synthesis model), which the original analysis left out; only
the diagonal, the initial-mass-function term and the "SPS other" term are
included. Kept as a default argument so the choice is visible and can be
varied, rather than being a constant nobody notices.
"""

_EXPECTED_MORESCO = 15
_EXPECTED_OTHER = 17


def _load_systematics(path: Path) -> dict[str, NDArray[np.float64]]:
    """Read the Moresco systematic-error table (percentages against redshift)."""
    table = np.loadtxt(path, comments="#")
    if table.ndim != 2 or table.shape[1] < 5:
        raise ValueError(f"{path.name}: expected at least 5 columns, got shape {table.shape}.")
    return {
        "z": table[:, 0],
        "imf": table[:, 1],
        "slib": table[:, 2],
        "sps": table[:, 3],
        "spsooo": table[:, 4],
    }


def build_moresco_covariance(
    redshift: NDArray[np.float64],
    hubble: NDArray[np.float64],
    sigma: NDArray[np.float64],
    systematics_path: Path,
    components: Sequence[str] = DEFAULT_MORESCO_COMPONENTS,
) -> NDArray[np.float64]:
    """Diagonal statistical errors plus fully correlated systematic terms.

    Each systematic is quoted as a percentage of ``H`` at a given redshift and
    is taken to move every point together, so it enters as an outer product
    ``s s^T`` rather than on the diagonal.
    """
    if np.any(sigma <= 0.0):
        raise ValueError("Statistical H(z) errors must be positive.")

    systematics = _load_systematics(systematics_path)
    available: dict[str, NDArray[np.float64]] = {"diag": np.diag(sigma**2)}
    for key in ("imf", "slib", "sps", "spsooo"):
        fraction = np.interp(redshift, systematics["z"], systematics[key]) / 100.0
        scaled = hubble * fraction
        available[key] = np.asarray(np.outer(scaled, scaled), dtype=np.float64)

    unknown = [name for name in components if name not in available]
    if unknown:
        raise ValueError(
            f"Unknown Moresco covariance components {unknown}; have {sorted(available)}."
        )

    covariance = np.zeros_like(available["diag"])
    for name in components:
        covariance += available[name]

    if not np.allclose(covariance, covariance.T, atol=1e-10):
        raise ValueError("The Moresco covariance came out asymmetric.")
    return covariance


@dataclass(frozen=True)
class HubbleData:
    """The 32 measurements, already split by treatment."""

    redshift_other: NDArray[np.float64]
    hubble_other: NDArray[np.float64]
    sigma_other: NDArray[np.float64]
    redshift_moresco: NDArray[np.float64]
    hubble_moresco: NDArray[np.float64]
    moresco_inverse_covariance: NDArray[np.float64]
    source: str

    @property
    def n_points(self) -> int:
        return self.redshift_other.size + self.redshift_moresco.size

    @property
    def max_redshift(self) -> float:
        return float(max(self.redshift_other.max(), self.redshift_moresco.max()))


def load_hubble_data(
    measurements: str | Path = "Hz_data_32points.xlsx",
    systematics: str | Path = "data_MM20.dat",
    *,
    search_from: Path | None = None,
    components: Sequence[str] = DEFAULT_MORESCO_COMPONENTS,
) -> HubbleData:
    """Read the H(z) compilation and build the Moresco covariance."""
    import pandas as pd

    path = resolve_data_file(measurements, search_from=search_from)
    systematics_path = resolve_data_file(systematics, search_from=search_from)

    frame = pd.read_excel(path)
    frame.columns = [str(column).strip() for column in frame.columns]
    renames = {
        "z": "z",
        "redshift": "z",
        "Redshift": "z",
        "Hz": "H",
        "H(z)": "H",
        "H_obs": "H",
        "Hobs": "H",
        "errHz": "sigma",
        "sigma_H": "sigma",
        "errH": "sigma",
        "Reference": "reference",
        "reference": "reference",
    }
    frame = frame.rename(columns={c: renames[c] for c in frame.columns if c in renames})

    required = ["z", "H", "sigma", "reference"]
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise ValueError(f"{path.name} is missing columns {missing}; has {list(frame.columns)}.")

    frame = frame[required].copy()
    for column in ("z", "H", "sigma"):
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame["reference"] = frame["reference"].astype(str).str.strip()
    frame = frame.dropna().sort_values("z").reset_index(drop=True)

    is_moresco = frame["reference"].str.startswith("Moresco")
    moresco = frame[is_moresco]
    other = frame[~is_moresco]
    if len(moresco) != _EXPECTED_MORESCO or len(other) != _EXPECTED_OTHER:
        raise ValueError(
            f"{path.name}: expected {_EXPECTED_MORESCO} Moresco and {_EXPECTED_OTHER} other "
            f"points, got {len(moresco)} and {len(other)}. The Reference column decides which "
            "error treatment a point gets, so a parsing change here silently changes the fit."
        )

    covariance = build_moresco_covariance(
        moresco["z"].to_numpy(float),
        moresco["H"].to_numpy(float),
        moresco["sigma"].to_numpy(float),
        systematics_path,
        components=components,
    )
    inverse, _ = invert_covariance(covariance, label="Moresco H(z) covariance")

    return HubbleData(
        redshift_other=other["z"].to_numpy(float),
        hubble_other=other["H"].to_numpy(float),
        sigma_other=other["sigma"].to_numpy(float),
        redshift_moresco=moresco["z"].to_numpy(float),
        hubble_moresco=moresco["H"].to_numpy(float),
        moresco_inverse_covariance=inverse,
        source=str(path),
    )


class HubbleLikelihood:
    """Gaussian in H(z), with the Moresco subset correlated."""

    name = "hz"
    parameter_names: tuple[str, ...] = ()

    def __init__(self, data: HubbleData) -> None:
        self._data = data

    @property
    def data(self) -> HubbleData:
        return self._data

    @property
    def n_points(self) -> int:
        return self._data.n_points

    def __call__(self, cosmology: Cosmology, parameters: Mapping[str, float]) -> LogLikelihood:
        data = self._data
        try:
            predicted_other = cosmology.hubble_parameter(data.redshift_other)
            predicted_moresco = cosmology.hubble_parameter(data.redshift_moresco)
        except ValueError as error:
            return LogLikelihood.rejected(self.name, f"cosmology rejected the redshifts: {error}")

        if np.any(predicted_other <= 0.0) or np.any(predicted_moresco <= 0.0):
            return LogLikelihood.rejected(self.name, "non-positive H(z)")
        if not (np.all(np.isfinite(predicted_other)) and np.all(np.isfinite(predicted_moresco))):
            return LogLikelihood.rejected(self.name, "non-finite H(z)")

        residual_other = data.hubble_other - predicted_other
        chi2_other = float(np.sum((residual_other / data.sigma_other) ** 2))

        residual_moresco = data.hubble_moresco - predicted_moresco
        chi2_moresco = float(residual_moresco @ data.moresco_inverse_covariance @ residual_moresco)

        chi_square = chi2_other + chi2_moresco
        if not np.isfinite(chi_square):
            return LogLikelihood.rejected(self.name, "non-finite chi-square")

        return LogLikelihood(
            name=self.name,
            value=-0.5 * chi_square,
            chi_square=chi_square,
            n_points=data.n_points,
            diagnostics={
                "chi2_independent": chi2_other,
                "chi2_moresco": chi2_moresco,
                "n_independent": float(data.redshift_other.size),
                "n_moresco": float(data.redshift_moresco.size),
            },
        )

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"HubbleLikelihood({self.n_points} points)"
