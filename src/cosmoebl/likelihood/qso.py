"""Quasars as standardisable candles through the L_X - L_UV relation.

X-ray and ultraviolet luminosities of quasars follow a non-linear relation.
Because the slope is not one, the relation between the *fluxes* carries the
luminosity distance and can be turned into a distance indicator -- one that
reaches z ~ 7, well beyond where supernovae stop.

In flux form, with the Type-I three-dimensional relation that adds a redshift
term:

    log10 F_X = beta + gamma log10 F_UV + alpha ln(a_bar + z)
                + (gamma - 1) log10(4 pi D_L^2)

The distance enters only through ``gamma - 1``. A relation with unit slope
would carry no cosmological information at all, and the constraint weakens as
``gamma`` approaches one -- worth remembering when reading how well this term
does.

The likelihood is D'Agostini's, for a relation with scatter and errors on both
variables:

    s_i^2 = delta^2 + sigma_{log F_X,i}^2 + gamma^2 sigma_{log F_UV,i}^2

Because ``s_i`` depends on the fitted ``delta`` and ``gamma``, the Gaussian
normalisation is *not* constant and has to be carried:

    ln L = -0.5 sum_i [ residual_i^2 / s_i^2 + ln(2 pi s_i^2) ]

Dropping it would push the fit towards ever larger scatter.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from cosmoebl.constants import MPC_CM
from cosmoebl.cosmology import Cosmology
from cosmoebl.likelihood.base import LogLikelihood
from cosmoebl.likelihood.io import resolve_data_file

__all__ = ["DEFAULT_A_BAR", "QuasarData", "QuasarLikelihood", "load_quasar_data"]

DEFAULT_A_BAR = 5.0
"""The offset in the `ln(a_bar + z)` evolution term of the Type-I relation."""


@dataclass(frozen=True)
class QuasarData:
    """A quasar sample: redshifts and UV and X-ray log fluxes with their uncertainties."""

    redshift: NDArray[np.float64]
    log_flux_uv: NDArray[np.float64]
    sigma_log_flux_uv: NDArray[np.float64]
    log_flux_x: NDArray[np.float64]
    sigma_log_flux_x: NDArray[np.float64]
    source: str

    @property
    def n_points(self) -> int:
        return self.redshift.size

    @property
    def max_redshift(self) -> float:
        return float(self.redshift.max())


def load_quasar_data(
    catalogue: str | Path = "quasar_lusso2020_real.csv",
    *,
    search_from: Path | None = None,
) -> QuasarData:
    """Read the Lusso et al. (2020) quasar sample."""
    import pandas as pd

    path = resolve_data_file(catalogue, search_from=search_from)
    table = pd.read_csv(path)
    table.columns = [str(column).strip() for column in table.columns]

    required = ["z", "logF_UV", "sigma_logF_UV", "logF_X", "sigma_logF_X"]
    missing = [column for column in required if column not in table.columns]
    if missing:
        raise ValueError(f"{path.name} is missing columns {missing}; has {list(table.columns)}.")

    for column in required:
        table[column] = pd.to_numeric(table[column], errors="coerce")
    table = table.dropna(subset=required).reset_index(drop=True)
    if table.empty:
        raise ValueError(f"{path.name} has no usable rows.")
    if np.any(table["sigma_logF_X"].to_numpy(float) < 0.0) or np.any(
        table["sigma_logF_UV"].to_numpy(float) < 0.0
    ):
        raise ValueError("Flux uncertainties cannot be negative.")

    return QuasarData(
        redshift=table["z"].to_numpy(float),
        log_flux_uv=table["logF_UV"].to_numpy(float),
        sigma_log_flux_uv=table["sigma_logF_UV"].to_numpy(float),
        log_flux_x=table["logF_X"].to_numpy(float),
        sigma_log_flux_x=table["sigma_logF_X"].to_numpy(float),
        source=str(path),
    )


class QuasarLikelihood:
    """D'Agostini likelihood for the Type-I three-dimensional relation."""

    name = "qso"
    parameter_names: tuple[str, ...] = ("delta", "beta", "gamma", "alpha")

    def __init__(self, data: QuasarData, *, a_bar: float = DEFAULT_A_BAR) -> None:
        self._data = data
        self._a_bar = float(a_bar)

    @property
    def data(self) -> QuasarData:
        return self._data

    @property
    def a_bar(self) -> float:
        return self._a_bar

    @property
    def n_points(self) -> int:
        return self._data.n_points

    def predicted_log_flux_x(
        self, cosmology: Cosmology, *, beta: float, gamma: float, alpha: float
    ) -> NDArray[np.float64]:
        data = self._data
        distance_cm = cosmology.luminosity_distance(data.redshift) * MPC_CM
        if np.any(distance_cm <= 0.0) or not np.all(np.isfinite(distance_cm)):
            raise ValueError("Non-positive or non-finite quasar luminosity distance.")
        log_area = np.log10(4.0 * np.pi * distance_cm**2)
        return (
            beta
            + gamma * data.log_flux_uv
            + alpha * np.log(self._a_bar + data.redshift)
            + (gamma - 1.0) * log_area
        )

    def __call__(self, cosmology: Cosmology, parameters: Mapping[str, float]) -> LogLikelihood:
        scatter = float(parameters["delta"])
        beta = float(parameters["beta"])
        gamma = float(parameters["gamma"])
        alpha = float(parameters["alpha"])

        if not np.all(np.isfinite([scatter, beta, gamma, alpha])):
            return LogLikelihood.rejected(self.name, "non-finite relation parameters")
        if scatter <= 0.0:
            return LogLikelihood.rejected(self.name, "intrinsic scatter must be positive")
        if gamma <= 0.0:
            return LogLikelihood.rejected(self.name, "relation slope must be positive")

        try:
            predicted = self.predicted_log_flux_x(cosmology, beta=beta, gamma=gamma, alpha=alpha)
        except ValueError as error:
            return LogLikelihood.rejected(self.name, str(error))

        data = self._data
        residual = data.log_flux_x - predicted
        variance = scatter**2 + data.sigma_log_flux_x**2 + gamma**2 * data.sigma_log_flux_uv**2
        if np.any(variance <= 0.0) or not np.all(np.isfinite(variance)):
            return LogLikelihood.rejected(self.name, "non-positive total variance")

        chi_square = float(np.sum(residual**2 / variance))
        # Not a constant: the variance depends on delta and gamma, so leaving
        # this out would reward inflating the scatter.
        normalisation = float(np.sum(np.log(2.0 * np.pi * variance)))
        value = -0.5 * (chi_square + normalisation)
        if not np.isfinite(value):
            return LogLikelihood.rejected(self.name, "non-finite log-likelihood")

        return LogLikelihood(
            name=self.name,
            value=value,
            chi_square=chi_square,
            n_points=data.n_points,
            diagnostics={
                "log_normalisation": normalisation,
                "rms_residual": float(np.sqrt(np.mean(residual**2))),
            },
        )

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"QuasarLikelihood({self.n_points} quasars, a_bar={self._a_bar:g})"
