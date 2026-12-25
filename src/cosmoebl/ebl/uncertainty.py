"""Propagating the quoted S21 luminosity-density errors into the opacity.

S21 publish a 1-sigma error per wavelength per redshift, but not a covariance.
Following the 2024 analysis, the 15 original redshift bins are treated as
independent and the wavelength dependence inside a bin is moved coherently --
one standard-normal coefficient per bin. That is the strongest assumption in
this module, and it is a consequence of what was released, not a modelling
preference.

Both the EBL integral and the opacity integral are linear in ``j_nu``, so the
error propagates exactly: perturb bin *b* by its 1-sigma field, push it
through the same chain, and

    sigma_tau(E)^2 = sum_b [Delta tau_b(E)]^2

with no Monte Carlo needed.

Cost
----
That is sixteen chains rather than one, and in the legacy engine it was the
dominant expense -- 53.66 s for a single likelihood call at its *cheapest*
settings, against 3.48 s for the central curve alone. But the sixteen share
everything that is expensive: the same integration paths, and a cross-section
that does not depend on ``j_nu`` at all. Evaluated as a stack, they cost
roughly what the central curve costs on its own.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from cosmoebl.cosmology import Cosmology
from cosmoebl.ebl.luminosity_density import (
    S21_BIN_CENTERS,
    RescaledLuminosityDensity,
    redshift_hat_basis,
)
from cosmoebl.ebl.opacity import (
    DEFAULT_N_MU,
    DEFAULT_REDSHIFT_STEP,
    OpacityGrid,
    _differential_opacity,
    build_redshift_grid,
)
from cosmoebl.ebl.spectrum import DEFAULT_N_INTEGRATION, ebl_intensity_fields

__all__ = [
    "OpacityWithUncertainty",
    "optical_depth_with_uncertainty",
    "repair_sigma_table",
    "uncertainty_response_fields",
]


def repair_sigma_table(
    wavelength_um: ArrayLike, sigma: ArrayLike
) -> tuple[NDArray[np.float64], int]:
    """Fill negative and non-finite entries in the published error table.

    The release carries a handful of interpolation artefacts -- three, in the
    luminosity-density table. They are replaced by log-linear interpolation in
    wavelength between the neighbouring positive errors, within the same
    redshift column, so the repair never mixes redshifts.

    Returns the repaired table and how many entries were touched. That count
    is worth logging: if it ever changes, the input data changed.
    """
    wavelength_um = np.asarray(wavelength_um, dtype=float)
    repaired = np.array(sigma, dtype=float, copy=True)
    if repaired.shape[0] != wavelength_um.size:
        raise ValueError(
            f"sigma has {repaired.shape[0]} wavelength rows, expected {wavelength_um.size}."
        )

    log_wavelength = np.log(wavelength_um)
    repaired_count = 0

    for i_z in range(repaired.shape[1]):
        column = repaired[:, i_z]
        invalid = (~np.isfinite(column)) | (column < 0.0)
        repaired_count += int(np.count_nonzero(invalid))
        if not np.any(invalid):
            continue

        good = np.isfinite(column) & (column > 0.0)
        if np.count_nonzero(good) < 2:
            # Nothing to interpolate between; a zero error contributes nothing
            # rather than contributing a made-up number.
            column[invalid] = 0.0
        else:
            column[invalid] = np.exp(
                np.interp(log_wavelength[invalid], log_wavelength[good], np.log(column[good]))
            )
        repaired[:, i_z] = column

    return repaired, repaired_count


def uncertainty_response_fields(
    wavelength_um: ArrayLike, redshift: ArrayLike, sigma: ArrayLike
) -> tuple[NDArray[np.float64], int]:
    """The 15 independent 1-sigma perturbation fields.

    Field *b* is the published error evaluated at bin centre *b*, spread over
    redshift by that bin's hat function: coherent in wavelength within the bin,
    zero outside it. Shape ``[bin, wavelength, redshift]``.
    """
    wavelength_um = np.asarray(wavelength_um, dtype=float)
    redshift = np.asarray(redshift, dtype=float)

    repaired, repaired_count = repair_sigma_table(wavelength_um, sigma)

    # (n_bins, n_wavelength): the error at each bin centre.
    sigma_at_centers = np.empty((S21_BIN_CENTERS.size, wavelength_um.size), dtype=float)
    for i_lambda in range(wavelength_um.size):
        sigma_at_centers[:, i_lambda] = np.interp(S21_BIN_CENTERS, redshift, repaired[i_lambda, :])

    basis = redshift_hat_basis(redshift, S21_BIN_CENTERS)  # (n_z, n_bins)
    fields = sigma_at_centers[:, :, None] * basis.T[:, None, :]

    if np.any(~np.isfinite(fields)) or np.any(fields < 0.0):
        raise RuntimeError("Invalid values in the S21 uncertainty response fields.")
    return fields, repaired_count


@dataclass(frozen=True)
class OpacityWithUncertainty:
    """Central opacity plus its propagated S21 observational uncertainty."""

    grid: OpacityGrid
    #: Per-bin 1-sigma opacity response, ``[bin, energy, redshift]``.
    responses: NDArray[np.float64]
    #: Quadrature sum of the responses, ``[energy, redshift]``.
    sigma_tau: NDArray[np.float64]
    #: How many entries the published error table needed repairing.
    repaired_sigma_count: int

    @property
    def energy_tev(self) -> NDArray[np.float64]:
        return self.grid.energy_tev

    @property
    def redshift(self) -> NDArray[np.float64]:
        return self.grid.redshift

    def at_source_redshift(
        self, z_source: ArrayLike
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Return ``(tau, sigma_tau)``, each ``[source, energy]``."""
        z_source = np.atleast_1d(np.asarray(z_source, dtype=float))
        tau = self.grid.at_source_redshift(z_source)

        sigma = np.empty_like(tau)
        for i_energy in range(self.energy_tev.size):
            sigma[:, i_energy] = np.interp(z_source, self.redshift, self.sigma_tau[i_energy])
        return tau, sigma

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return (
            f"OpacityWithUncertainty({self.responses.shape[0]} response bins, "
            f"{self.energy_tev.size} energies, {self.redshift.size} redshifts)"
        )


def optical_depth_with_uncertainty(
    luminosity_density: RescaledLuminosityDensity,
    energy_tev: ArrayLike,
    *,
    z_max: float,
    source_redshifts: ArrayLike | None = None,
    redshift_step: float = DEFAULT_REDSHIFT_STEP,
    n_mu: int = DEFAULT_N_MU,
    n_integration: int = DEFAULT_N_INTEGRATION,
) -> OpacityWithUncertainty:
    """The central opacity and its S21 uncertainty, in one pass.

    The central field and the 15 perturbation fields go through the chain
    together, so this costs little more than the central curve alone.
    """
    cosmology: Cosmology = luminosity_density.cosmology
    energy_tev = np.atleast_1d(np.asarray(energy_tev, dtype=float))
    grid_z = build_redshift_grid(z_max, redshift_step, source_redshifts)

    response_j, repaired_count = uncertainty_response_fields(
        luminosity_density.wavelength_um,
        luminosity_density.redshift,
        luminosity_density.sigma,
    )
    # Field 0 is the central luminosity density; 1..15 are the perturbations.
    stacked_j = np.concatenate([luminosity_density.central[None, :, :], response_j], axis=0)

    ebl_stack = ebl_intensity_fields(
        luminosity_density.wavelength_um,
        luminosity_density.redshift,
        stacked_j,
        grid_z,
        cosmology,
        n_integration=n_integration,
    )
    tau_stack, d_tau_dz_stack = _differential_opacity(
        np.asarray(luminosity_density.wavelength_um, dtype=float),
        grid_z,
        ebl_stack,
        energy_tev,
        cosmology,
        n_mu=n_mu,
    )

    responses = tau_stack[1:]
    grid = OpacityGrid(
        energy_tev=energy_tev,
        redshift=grid_z,
        tau=tau_stack[0],
        d_tau_dz=d_tau_dz_stack[0],
        cosmology=cosmology,
    )
    return OpacityWithUncertainty(
        grid=grid,
        responses=responses,
        sigma_tau=np.sqrt(np.sum(responses**2, axis=0)),
        repaired_sigma_count=repaired_count,
    )
