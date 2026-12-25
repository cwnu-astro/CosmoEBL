"""Flat LambdaCDM: the cosmology S21 assumed, and the reference PAge is checked against.

Present for two reasons, neither of them "the default cosmology":

* S21 derived their luminosity density under a specific flat LCDM, and undoing
  that geometry is the first step of rescaling their table to anything else.
  `s21_fiducial` is that cosmology.
* It gives `cosmoebl.cosmology.page` something independent to be checked
  against, since PAge and LCDM agree closely for suitable parameters.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

from cosmoebl.constants import S21_FIDUCIAL_H0, S21_FIDUCIAL_OMEGA_M
from cosmoebl.cosmology.base import DEFAULT_N_DISTANCE_GRID, FlatCosmology
from cosmoebl.cosmology.page import DEFAULT_Z_MAX

__all__ = ["FlatLambdaCDM", "s21_fiducial"]


class FlatLambdaCDM(FlatCosmology):
    """Flat LCDM with matter and a cosmological constant, no radiation.

    Radiation is omitted deliberately: the tables this is used with stop at
    z = 6, where the radiation term is below 1e-3 of the matter term and far
    under the numerical tolerance the rest of the chain works to.
    """

    __slots__ = (
        "_distance_nodes",
        "_distance_z_nodes",
        "_h0",
        "_n_distance_grid",
        "_omega_m",
        "_z_max",
    )

    def __init__(
        self,
        h0: float,
        omega_m: float,
        *,
        z_max: float = DEFAULT_Z_MAX,
        n_distance_grid: int = DEFAULT_N_DISTANCE_GRID,
    ) -> None:
        h0, omega_m = float(h0), float(omega_m)
        if not np.all(np.isfinite([h0, omega_m])):
            raise ValueError("LCDM parameters must be finite.")
        if h0 <= 0.0:
            raise ValueError("H0 must be positive.")
        if not 0.0 < omega_m <= 1.0:
            raise ValueError("omega_m must lie in (0, 1].")
        if z_max <= 0.0:
            raise ValueError("z_max must be positive.")

        self._h0 = h0
        self._omega_m = omega_m
        self._z_max = float(z_max)
        self._n_distance_grid = int(n_distance_grid)
        self._distance_z_nodes, self._distance_nodes = self._tabulate_comoving_distance(
            self._z_max, self._n_distance_grid
        )

        self._freeze()

    @property
    def h0(self) -> float:
        return self._h0

    @property
    def omega_m(self) -> float:
        return self._omega_m

    @property
    def z_max(self) -> float:
        return self._z_max

    def hubble_parameter(self, z: ArrayLike) -> NDArray[np.float64]:
        z = np.asarray(z, dtype=float)
        if np.any(~np.isfinite(z)) or np.any(z < 0.0):
            raise ValueError("hubble_parameter: redshift must be finite and non-negative.")
        return self._h0 * np.sqrt(self._omega_m * np.power(1.0 + z, 3.0) + (1.0 - self._omega_m))

    def comoving_distance(self, z: ArrayLike) -> NDArray[np.float64]:
        z = self._check_within(z, self._z_max, "comoving_distance")
        return np.interp(z, self._distance_z_nodes, self._distance_nodes)

    def _key(self) -> tuple[float, float, float, int]:
        return (self._h0, self._omega_m, self._z_max, self._n_distance_grid)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, FlatLambdaCDM):
            return NotImplemented
        return self._key() == other._key()

    def __hash__(self) -> int:
        return hash((type(self).__name__, self._key()))

    def __repr__(self) -> str:
        return f"FlatLambdaCDM(h0={self._h0:g}, omega_m={self._omega_m:g}, z_max={self._z_max:g})"


def s21_fiducial(
    *, z_max: float = DEFAULT_Z_MAX, n_distance_grid: int = DEFAULT_N_DISTANCE_GRID
) -> FlatLambdaCDM:
    """The cosmology S21 assumed: flat LCDM, H0 = 70, Omega_m = 0.3.

    Every rescaling of their luminosity density divides by this geometry, so it
    is a property of the published table, not a choice.
    """
    return FlatLambdaCDM(
        S21_FIDUCIAL_H0,
        S21_FIDUCIAL_OMEGA_M,
        z_max=z_max,
        n_distance_grid=n_distance_grid,
    )
