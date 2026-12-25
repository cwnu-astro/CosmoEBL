"""Moving the S21 luminosity density onto a different cosmology.

S21 measured galaxy fluxes and turned them into a comoving luminosity density
under one particular flat LCDM. Two steps of that conversion depend on the
background: ``L = 4 pi D_L^2 F`` sets the intrinsic luminosity, and the
comoving volume of a redshift shell sets what you divide by. Change the
cosmology and both move, so the published ``j_nu`` is not a
cosmology-independent measurement -- which is exactly why an opacity table
computed once under one background cannot simply be reused under another.

For redshift bin *b*,

    S_b = [D_L^new(z_b) / D_L^fid(z_b)]^2 * [dV^fid_b / dV^new_b]
    j^new(lambda, z_b) = S_b * j^fid(lambda, z_b)

``S_b`` is wavelength independent, and the quoted 1-sigma errors take the same
factor: the rescaling is a change of geometry applied to fixed observed
fluxes, not a new measurement.

The factors are evaluated at the 15 original S21 bin centres and spread onto
the published smooth redshift grid with a piecewise-linear partition of unity,
because the bins are where the measurement actually lives.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from cosmoebl.cosmology import Cosmology, s21_fiducial
from cosmoebl.io.tables import S21Table, load_luminosity_density

__all__ = [
    "S21_BIN_CENTERS",
    "S21_BIN_EDGES",
    "RescaledLuminosityDensity",
    "redshift_hat_basis",
    "rescale_to_cosmology",
    "rescaling_factors",
]

S21_BIN_EDGES: NDArray[np.float64] = np.array(
    [0.0, 0.20, 0.35, 0.55, 0.85, 1.25, 1.65, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0],
    dtype=float,
)
"""Edges of the 15 non-overlapping redshift bins S21 fitted in.

Uncertainties are quoted per bin and treated as independent between bins
downstream. Read-only.
"""
S21_BIN_CENTERS: NDArray[np.float64] = 0.5 * (S21_BIN_EDGES[:-1] + S21_BIN_EDGES[1:])
"""Midpoints of `S21_BIN_EDGES`, one per bin. Read-only."""
S21_BIN_EDGES.setflags(write=False)
S21_BIN_CENTERS.setflags(write=False)


@dataclass(frozen=True)
class RescaledLuminosityDensity:
    """``j_nu(lambda, z)`` moved onto a given cosmology.

    ``central`` and ``sigma`` are indexed ``[wavelength, redshift]`` in
    erg s^-1 Mpc^-3 Hz^-1. ``scale_per_bin`` holds the 15 ``S_b`` that were
    applied, kept so a run can report the geometry correction it made rather
    than burying it.
    """

    wavelength_um: NDArray[np.float64]
    redshift: NDArray[np.float64]
    central: NDArray[np.float64]
    sigma: NDArray[np.float64]
    scale_per_bin: NDArray[np.float64]
    cosmology: Cosmology

    @property
    def unit(self) -> str:
        return "erg s^-1 Mpc^-3 Hz^-1"

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return (
            f"RescaledLuminosityDensity({self.wavelength_um.size} wavelengths x "
            f"{self.redshift.size} redshifts, S_b in "
            f"[{self.scale_per_bin.min():.4f}, {self.scale_per_bin.max():.4f}])"
        )


def redshift_hat_basis(
    z_grid: NDArray[np.float64], centers: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Piecewise-linear partition of unity on ``centers``, evaluated at ``z_grid``.

    Rows sum to one, and the value is held constant outside the first and last
    centre rather than extrapolated -- the bins are a measurement, so beyond
    their span there is nothing to extrapolate from.
    """
    z_grid = np.asarray(z_grid, dtype=float)
    centers = np.asarray(centers, dtype=float)
    if centers.size < 2 or np.any(np.diff(centers) <= 0.0):
        raise ValueError("centers must be strictly increasing and hold at least two points.")

    basis = np.zeros((z_grid.size, centers.size), dtype=float)
    right = np.searchsorted(centers, z_grid, side="right")

    below = z_grid <= centers[0]
    above = z_grid >= centers[-1]
    inside = ~(below | above)

    basis[below, 0] = 1.0
    basis[above, -1] = 1.0

    if np.any(inside):
        hi = right[inside]
        lo = hi - 1
        fraction = (z_grid[inside] - centers[lo]) / (centers[hi] - centers[lo])
        rows = np.nonzero(inside)[0]
        basis[rows, lo] = 1.0 - fraction
        basis[rows, hi] = fraction

    if not np.allclose(basis.sum(axis=1), 1.0):
        raise RuntimeError("The redshift basis is not a partition of unity.")
    return basis


def rescaling_factors(
    cosmology: Cosmology, *, fiducial: Cosmology | None = None
) -> NDArray[np.float64]:
    """The 15 per-bin geometry factors ``S_b``.

    ``fiducial`` defaults to the cosmology S21 assumed; passing the same
    cosmology for both returns ones, which is what makes reproducing their
    published curve a meaningful check of everything downstream.
    """
    fiducial = s21_fiducial() if fiducial is None else fiducial

    z_low = S21_BIN_EDGES[:-1]
    z_high = S21_BIN_EDGES[1:]

    distance_ratio = cosmology.luminosity_distance(S21_BIN_CENTERS) / fiducial.luminosity_distance(
        S21_BIN_CENTERS
    )
    shell_new = cosmology.comoving_shell_volume(z_low, z_high)
    shell_fid = fiducial.comoving_shell_volume(z_low, z_high)

    if np.any(shell_new <= 0.0) or np.any(shell_fid <= 0.0):
        raise ValueError("A redshift bin has non-positive comoving volume.")
    # z_low[0] is exactly 0, so D_L there is 0 and the ratio is 0/0. The bin
    # centre is what enters S_b, and no centre sits at z = 0.
    if np.any(~np.isfinite(distance_ratio)) or np.any(distance_ratio <= 0.0):
        raise ValueError("A redshift bin centre has non-positive luminosity distance.")

    return distance_ratio**2 * (shell_fid / shell_new)


def rescale_to_cosmology(
    cosmology: Cosmology,
    *,
    table: S21Table | None = None,
    fiducial: Cosmology | None = None,
) -> RescaledLuminosityDensity:
    """Apply the geometry correction to the packaged S21 table."""
    table = load_luminosity_density() if table is None else table

    scale_per_bin = rescaling_factors(cosmology, fiducial=fiducial)
    basis = redshift_hat_basis(table.redshift, S21_BIN_CENTERS)
    scale_grid = basis @ scale_per_bin

    return RescaledLuminosityDensity(
        wavelength_um=table.wavelength_um,
        redshift=table.redshift,
        central=table.central * scale_grid[None, :],
        sigma=table.sigma * scale_grid[None, :],
        scale_per_bin=scale_per_bin,
        cosmology=cosmology,
    )
