"""Gamma-gamma pair-production opacity along the line of sight.

A gamma ray of observed energy ``E`` arriving from redshift ``z_s`` has
survived

    tau(E, z_s) = int_0^{z_s} dl/dz int_0^2 (mu/2) dmu
                  int n(epsilon, z) sigma_gg(E(1+z), epsilon, mu) depsilon dz

with ``mu = 1 - cos(theta)`` over the collision angle. The cosmology enters
twice: through the EBL photon field, and directly through the path element
``dl/dz = c / [(1+z) H(z)]``.

One grid, every source
----------------------
The integral is cumulative in redshift, so a single pass to ``z_max`` yields
``tau`` at *every* redshift below it. The legacy engine nevertheless built its
grid up to one source's redshift and repeated the whole calculation per
source, which for 332 blazars is 332 times the necessary work:

    single source, z = 1.68, 40 energies, science settings   15.16 s
    shared grid,   z <= 3.5, 60 energies, all 332 sources     91.8 s

`optical_depth` computes the grid once; `OpacityGrid.at_source_redshift`
interpolates each source out of it. Same integrals, same numbers.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.integrate import cumulative_trapezoid

from cosmoebl.constants import (
    C_M_S,
    ELECTRON_REST_ENERGY_J,
    PLANCK_J_S,
    TEV_TO_J,
    THOMSON_CROSS_SECTION_M2,
)
from cosmoebl.cosmology import Cosmology
from cosmoebl.ebl.luminosity_density import RescaledLuminosityDensity
from cosmoebl.ebl.photon_field import proper_spectral_photon_density
from cosmoebl.ebl.spectrum import (
    DEFAULT_N_INTEGRATION,
    ebl_intensity,
)

__all__ = [
    "ACCURACY_PROFILES",
    "DEFAULT_N_MU",
    "DEFAULT_REDSHIFT_STEP",
    "OpacityGrid",
    "build_redshift_grid",
    "optical_depth",
    "optical_depth_from_ebl",
    "pair_production_cross_section",
]

DEFAULT_N_MU = 24
"""Gauss-Legendre order on mu in [0, 2]."""
DEFAULT_REDSHIFT_STEP = 0.02
"""Spacing of the line-of-sight redshift grid."""

ACCURACY_PROFILES: dict[str, dict[str, float | int]] = {
    "quick": {"redshift_step": 0.08, "n_mu": 12, "n_integration": 140},
    "standard": {"redshift_step": 0.04, "n_mu": 16, "n_integration": 300},
    "science": {"redshift_step": 0.02, "n_mu": 24, "n_integration": 600},
}
"""Numerical accuracy settings, carried over from the legacy engine's own three profiles.

Keeping them means results stay comparable. These buy less than the legacy
code assumed. At z = 1.68, tau(1 TeV) comes out 17.633 / 17.640 / 17.641 for
quick / standard / science -- quick is within 5e-4 of science, on a quantity
whose S21 uncertainty is percent level. The cost, meanwhile, is 4x. Reach for
`science` when something actually needs it, not by default.
"""


def pair_production_cross_section(beta: ArrayLike) -> NDArray[np.float64]:
    """Breit-Wheeler cross-section in m^2, zero below threshold.

    ``beta`` is the pair speed in the centre-of-momentum frame,
    ``sqrt(1 - epsilon_threshold / epsilon)``.
    """
    beta = np.asarray(beta, dtype=float)
    valid = (beta > 0.0) & (beta < 1.0)

    # beta = 1 is the ultra-relativistic limit where the logarithm diverges but
    # the (1 - beta^2) prefactor wins; clipping keeps the intermediate finite.
    safe = np.clip(beta, 0.0, 1.0 - 1.0e-14)
    bracket = (3.0 - safe**4) * np.log((1.0 + safe) / (1.0 - safe)) - 2.0 * safe * (2.0 - safe**2)
    sigma = 3.0 * THOMSON_CROSS_SECTION_M2 / 16.0 * (1.0 - safe**2) * bracket
    return np.where(valid, sigma, 0.0)


def build_redshift_grid(
    z_max: float, step: float, required: ArrayLike | None = None
) -> NDArray[np.float64]:
    """A line-of-sight grid to ``z_max`` that contains every required redshift.

    Source redshifts are inserted as nodes rather than interpolated between
    neighbours, so each source lands on an exact integration endpoint.
    """
    if z_max <= 0.0:
        raise ValueError("z_max must be positive.")
    if step <= 0.0:
        raise ValueError("step must be positive.")

    regular = np.arange(0.0, z_max + 0.5 * step, step, dtype=float)
    pieces = [regular, np.array([0.0, z_max], dtype=float)]
    if required is not None:
        required = np.atleast_1d(np.asarray(required, dtype=float))
        if np.any(required < 0.0) or np.any(required > z_max):
            raise ValueError("A required redshift lies outside [0, z_max].")
        pieces.append(required)
    return np.unique(np.concatenate(pieces))


@dataclass(frozen=True)
class OpacityGrid:
    """``tau(E, z)`` on a shared line-of-sight grid.

    ``tau`` and ``d_tau_dz`` are indexed ``[energy, redshift]``. Energies are
    as observed at z = 0.
    """

    energy_tev: NDArray[np.float64]
    redshift: NDArray[np.float64]
    tau: NDArray[np.float64]
    d_tau_dz: NDArray[np.float64]
    cosmology: Cosmology

    def at_source_redshift(self, z_source: ArrayLike) -> NDArray[np.float64]:
        """Interpolate to source redshifts; returns ``[source, energy]``."""
        z_source = np.atleast_1d(np.asarray(z_source, dtype=float))
        if np.any(z_source < self.redshift[0]) or np.any(z_source > self.redshift[-1]):
            raise ValueError(
                f"Source redshifts must lie within the grid "
                f"[{self.redshift[0]:g}, {self.redshift[-1]:g}]."
            )
        out = np.empty((z_source.size, self.energy_tev.size), dtype=float)
        for i_energy in range(self.energy_tev.size):
            out[:, i_energy] = np.interp(z_source, self.redshift, self.tau[i_energy])
        return out

    def attenuation(self, z_source: ArrayLike) -> NDArray[np.float64]:
        """``exp(-tau)``, the surviving fraction."""
        return np.exp(-self.at_source_redshift(z_source))

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return (
            f"OpacityGrid({self.energy_tev.size} energies "
            f"{self.energy_tev[0]:.3g}-{self.energy_tev[-1]:.3g} TeV, "
            f"{self.redshift.size} redshifts to z={self.redshift[-1]:g})"
        )


def optical_depth_from_ebl(
    wavelength_um: ArrayLike,
    redshift: ArrayLike,
    lambda_i_lambda_nw: ArrayLike,
    energy_tev: ArrayLike,
    cosmology: Cosmology,
    *,
    n_mu: int = DEFAULT_N_MU,
) -> OpacityGrid:
    """Integrate a precomputed evolving EBL into ``tau(E, z)``.

    ``lambda_i_lambda_nw`` is shaped ``[redshift, wavelength]`` in
    nW m^-2 sr^-1, comoving-normalised.
    """
    wavelength_um = np.asarray(wavelength_um, dtype=float)
    redshift = np.asarray(redshift, dtype=float)
    energy_tev = np.atleast_1d(np.asarray(energy_tev, dtype=float))
    ebl = np.asarray(lambda_i_lambda_nw, dtype=float)

    expected = (redshift.size, wavelength_um.size)
    if ebl.shape != expected:
        raise ValueError(f"EBL grid has shape {ebl.shape}, expected {expected}.")
    if n_mu < 4:
        raise ValueError("n_mu must be at least 4.")
    if np.any(np.diff(redshift) <= 0.0):
        raise ValueError("redshift must be strictly increasing.")
    if np.any(np.diff(wavelength_um) <= 0.0):
        raise ValueError("wavelength_um must be strictly increasing.")
    if np.any(energy_tev <= 0.0) or np.any(~np.isfinite(energy_tev)):
        raise ValueError("Gamma-ray energies must be finite and positive.")

    tau, d_tau_dz = _differential_opacity(
        wavelength_um, redshift, ebl[None, :, :], energy_tev, cosmology, n_mu=n_mu
    )
    return OpacityGrid(
        energy_tev=energy_tev,
        redshift=redshift,
        tau=tau[0],
        d_tau_dz=d_tau_dz[0],
        cosmology=cosmology,
    )


def _trapezoid_weights(x: NDArray[np.float64]) -> NDArray[np.float64]:
    """Quadrature weights making ``sum(w * f)`` the trapezoid rule on ``x``.

    Writing the wavelength integral as a weighted sum turns it into a
    contraction, so many EBL fields can share one cross-section evaluation.
    """
    weights = np.empty_like(x)
    weights[0] = 0.5 * (x[1] - x[0])
    weights[-1] = 0.5 * (x[-1] - x[-2])
    weights[1:-1] = 0.5 * (x[2:] - x[:-2])
    return weights


def _differential_opacity(
    wavelength_um: NDArray[np.float64],
    redshift: NDArray[np.float64],
    ebl_fields: NDArray[np.float64],
    energy_tev: NDArray[np.float64],
    cosmology: Cosmology,
    *,
    n_mu: int,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """``tau`` and ``d_tau_dz`` for a stack of EBL fields.

    ``ebl_fields`` is ``[field, redshift, wavelength]``; both results are
    ``[field, energy, redshift]``.

    The cross-section does not depend on the EBL at all -- it is a function of
    energy, angle, wavelength and redshift only. Evaluating it once per
    redshift and contracting every field against it is what makes the 15
    uncertainty responses nearly free on top of the central curve.
    """
    wavelength_m = wavelength_um * 1.0e-6
    energy_joule = energy_tev * TEV_TO_J
    lambda_weights = _trapezoid_weights(wavelength_m)

    # Gauss-Legendre on mu = 1 - cos(theta) in [0, 2]. Mapping from [-1, 1]
    # has unit Jacobian, so only the nodes shift.
    nodes, mu_weights = np.polynomial.legendre.leggauss(n_mu)
    mu = nodes + 1.0
    angular_weights = mu_weights * mu / 2.0

    n_fields = ebl_fields.shape[0]
    d_tau_dz = np.zeros((n_fields, energy_tev.size, redshift.size), dtype=float)

    for i_z, z_value in enumerate(redshift):
        z_value = float(z_value)
        local_energy = energy_joule * (1.0 + z_value)

        # Pair production needs epsilon >= 2 (m_e c^2)^2 / (E' mu), i.e.
        # wavelengths below lambda_th = h c / epsilon_th.
        lambda_threshold = (PLANCK_J_S * C_M_S * local_energy[:, None] * mu[None, :]) / (
            2.0 * ELECTRON_REST_ENERGY_J**2
        )
        ratio = wavelength_m[None, None, :] / lambda_threshold[:, :, None]
        beta = np.sqrt(np.clip(1.0 - ratio, 0.0, 1.0))
        sigma = pair_production_cross_section(beta) * (ratio < 1.0)

        # (n_fields, n_lambda)
        density = proper_spectral_photon_density(ebl_fields[:, i_z, :], z_value)
        weighted = density * lambda_weights[None, :]

        # (n_fields, n_energy, n_mu)
        wavelength_integral = np.tensordot(weighted, sigma, axes=([1], [2]))
        angular_integral = np.sum(wavelength_integral * angular_weights[None, None, :], axis=2)

        # dl/dz in metres: c |dt/dz|, with |dt/dz| already in seconds.
        path_element_m = C_M_S * float(cosmology.abs_dt_dz(z_value))
        d_tau_dz[:, :, i_z] = path_element_m * angular_integral

    tau = cumulative_trapezoid(d_tau_dz, x=redshift, axis=2, initial=0.0)
    return tau, d_tau_dz


def optical_depth(
    luminosity_density: RescaledLuminosityDensity,
    energy_tev: ArrayLike,
    *,
    z_max: float,
    source_redshifts: ArrayLike | None = None,
    redshift_step: float = DEFAULT_REDSHIFT_STEP,
    n_mu: int = DEFAULT_N_MU,
    n_integration: int = DEFAULT_N_INTEGRATION,
) -> OpacityGrid:
    """Run the whole chain once, for every source below ``z_max``.

    Build the grid to the highest source redshift in the sample and read all
    of them out of the result; there is no reason to repeat the integral per
    source.
    """
    cosmology = luminosity_density.cosmology
    grid = build_redshift_grid(z_max, redshift_step, source_redshifts)
    ebl = ebl_intensity(luminosity_density, grid, n_integration=n_integration)
    return optical_depth_from_ebl(
        luminosity_density.wavelength_um,
        grid,
        ebl,
        energy_tev,
        cosmology,
        n_mu=n_mu,
    )
