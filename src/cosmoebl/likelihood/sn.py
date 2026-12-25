"""Pantheon+ / SH0ES type Ia supernova likelihood with the full statistical+systematic covariance.

Standardisable candles give a distance modulus, and the full statistical plus
systematic covariance ties them together:

    mu_obs = m_b_corr - M_B
    chi2   = (mu_obs - mu_th)^T C^-1 (mu_obs - mu_th)

Two conventions worth stating rather than leaving in the algebra.

The theoretical distance uses two redshifts, not one:

    D_L = (1 + zHEL) * c * integral_0^zHD dz / H(z)

``zHD`` is the Hubble-diagram redshift, corrected to the CMB frame and for
peculiar velocities, and is what the expansion history should be integrated
over. ``zHEL`` is heliocentric and belongs in the ``(1 + z)`` prefactor, which
is a relativistic beaming factor in the observer's frame. Using one for both
is a real, if small, error.

``M_B`` is degenerate with ``H_0`` in supernova data alone -- the pair is
constrained only in the combination that sets the absolute distance scale --
so it is sampled as a nuisance parameter and only becomes separable when
another dataset pins the expansion rate.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from cosmoebl.cosmology import Cosmology
from cosmoebl.likelihood.base import LogLikelihood
from cosmoebl.likelihood.io import invert_covariance, resolve_data_file

__all__ = ["MINIMUM_REDSHIFT", "SupernovaData", "SupernovaLikelihood", "load_supernova_data"]

MINIMUM_REDSHIFT = 0.01
"""Lowest Hubble-diagram redshift kept.

Below this the peculiar-velocity correction dominates the cosmological
signal, so Pantheon+ analyses cut there.
"""

_EXPECTED_AFTER_CUT = 1590


@dataclass(frozen=True)
class SupernovaData:
    """A supernova sample: redshifts, apparent magnitudes, errors and inverse covariance."""

    redshift_hubble_diagram: NDArray[np.float64]
    redshift_heliocentric: NDArray[np.float64]
    apparent_magnitude: NDArray[np.float64]
    diagonal_error: NDArray[np.float64]
    inverse_covariance: NDArray[np.float64]
    source: str
    covariance_source: str

    @property
    def n_points(self) -> int:
        return self.redshift_hubble_diagram.size

    @property
    def max_redshift(self) -> float:
        return float(self.redshift_hubble_diagram.max())


def load_supernova_data(
    catalogue: str | Path = "Pantheon+SH0ES.dat",
    covariance: str | Path | None = "Pantheon+SH0ES_STAT+SYS.cov",
    *,
    search_from: Path | None = None,
    minimum_redshift: float = MINIMUM_REDSHIFT,
) -> SupernovaData:
    """Read the catalogue and the matching covariance sub-matrix.

    The covariance is published for the full sample, so the redshift cut has
    to select the same rows and columns out of it -- which is why the original
    row indices are tracked rather than the post-cut ones.
    """
    import pandas as pd

    path = resolve_data_file(catalogue, search_from=search_from)
    table = pd.read_csv(path, sep=r"\s+", comment="#")

    required = ["zHD", "zHEL", "m_b_corr", "m_b_corr_err_DIAG"]
    missing = [column for column in required if column not in table.columns]
    if missing:
        raise ValueError(f"{path.name} is missing columns {missing}.")

    table = table.reset_index(names="original_row")
    for column in required:
        table[column] = pd.to_numeric(table[column], errors="coerce")
    table = table.dropna(subset=required).reset_index(drop=True)
    n_full = len(table)

    kept = table[table["zHD"].to_numpy(float) >= minimum_redshift].reset_index(drop=True)
    if kept.empty:
        raise ValueError(f"No supernovae survive the zHD >= {minimum_redshift} cut.")
    if np.any(kept["m_b_corr_err_DIAG"].to_numpy(float) <= 0.0):
        raise ValueError("Diagonal magnitude errors must be positive.")
    if len(kept) != _EXPECTED_AFTER_CUT:
        raise ValueError(
            f"{path.name}: {len(kept)} supernovae after the zHD >= {minimum_redshift} cut, "
            f"expected {_EXPECTED_AFTER_CUT}. A different data release changes the fit, so "
            "this is an error rather than a warning."
        )

    if covariance is None:
        matrix = np.diag(kept["m_b_corr_err_DIAG"].to_numpy(float) ** 2)
        covariance_source = "diagonal only (no covariance file)"
    else:
        covariance_path = resolve_data_file(covariance, search_from=search_from)
        full = _read_covariance(covariance_path)
        if full.shape[0] == n_full:
            keep = kept["original_row"].to_numpy(int)
            matrix = full[np.ix_(keep, keep)]
        elif full.shape[0] == len(kept):
            matrix = full
        else:
            raise ValueError(
                f"Covariance is {full.shape[0]}x{full.shape[0]} but the catalogue has "
                f"{n_full} rows ({len(kept)} after the cut)."
            )
        covariance_source = str(covariance_path)

    inverse, _ = invert_covariance(matrix, label="Pantheon+ covariance")

    return SupernovaData(
        redshift_hubble_diagram=kept["zHD"].to_numpy(float),
        redshift_heliocentric=kept["zHEL"].to_numpy(float),
        apparent_magnitude=kept["m_b_corr"].to_numpy(float),
        diagonal_error=kept["m_b_corr_err_DIAG"].to_numpy(float),
        inverse_covariance=inverse,
        source=str(path),
        covariance_source=covariance_source,
    )


def _read_covariance(path: Path) -> NDArray[np.float64]:
    """Read the Pantheon+ covariance: a leading dimension, then N*N entries."""
    values = np.loadtxt(path)
    values = np.atleast_1d(values).ravel()
    dimension = int(values[0])
    if values.size == dimension * dimension + 1:
        return values[1:].reshape(dimension, dimension)
    if values.size == dimension * dimension:
        return values.reshape(dimension, dimension)
    side = round(float(np.sqrt(values.size)))
    if side * side == values.size:
        return values.reshape(side, side)
    raise ValueError(
        f"{path.name}: {values.size} numbers do not form a square matrix "
        f"(leading dimension reads as {dimension})."
    )


class SupernovaLikelihood:
    """Gaussian in distance modulus with the full published covariance."""

    name = "sn"
    parameter_names: tuple[str, ...] = ("MB",)

    def __init__(self, data: SupernovaData) -> None:
        self._data = data

    @property
    def data(self) -> SupernovaData:
        return self._data

    @property
    def n_points(self) -> int:
        return self._data.n_points

    def distance_modulus(self, cosmology: Cosmology) -> NDArray[np.float64]:
        """``5 log10(D_L / Mpc) + 25`` in the Pantheon+ two-redshift convention."""
        data = self._data
        comoving = cosmology.comoving_distance(data.redshift_hubble_diagram)
        luminosity = (1.0 + data.redshift_heliocentric) * comoving
        return 5.0 * np.log10(luminosity) + 25.0

    def __call__(self, cosmology: Cosmology, parameters: Mapping[str, float]) -> LogLikelihood:
        absolute_magnitude = float(parameters["MB"])
        if not np.isfinite(absolute_magnitude):
            return LogLikelihood.rejected(self.name, "non-finite M_B")

        try:
            predicted = self.distance_modulus(cosmology)
        except ValueError as error:
            return LogLikelihood.rejected(self.name, f"cosmology rejected the redshifts: {error}")
        if not np.all(np.isfinite(predicted)):
            return LogLikelihood.rejected(self.name, "non-finite distance modulus")

        residual = (self._data.apparent_magnitude - absolute_magnitude) - predicted
        chi_square = float(residual @ self._data.inverse_covariance @ residual)
        if not np.isfinite(chi_square):
            return LogLikelihood.rejected(self.name, "non-finite chi-square")

        return LogLikelihood(
            name=self.name,
            value=-0.5 * chi_square,
            chi_square=chi_square,
            n_points=self._data.n_points,
            diagnostics={"rms_residual": float(np.sqrt(np.mean(residual**2)))},
        )

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"SupernovaLikelihood({self.n_points} supernovae)"
