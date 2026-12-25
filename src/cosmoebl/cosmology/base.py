"""The cosmology interface every other module depends on.

This is the one abstraction that makes the package what it is: the EBL and
opacity chain never names a specific expansion history, so PAge, flat LCDM,
wCDM or a tabulated ``H(z)`` are all interchangeable inputs rather than
assumptions baked into a precomputed table.

Units are fixed by this protocol and are not negotiable per implementation,
because the EBL integrals combine several of these quantities:

===========================  ==================  ============================
quantity                     unit                note
===========================  ==================  ============================
``hubble_parameter``         km s^-1 Mpc^-1      the observational convention
``comoving_distance``        Mpc                 line-of-sight, flat geometry
``luminosity_distance``      Mpc                 ``(1 + z) * D_C``
``abs_dt_dz``                s                   ``|dt/dz| = 1/[(1+z)H(z)]``
``comoving_shell_volume``    Mpc^3               all-sky shell between two z
===========================  ==================  ============================

``abs_dt_dz`` is returned in seconds rather than Gyr because it is multiplied
by a luminosity density in erg s^-1 Mpc^-3 Hz^-1 inside the EBL integral; the
conversion belongs here, once, rather than at every call site.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from functools import lru_cache
from typing import Protocol, runtime_checkable

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.integrate import cumulative_trapezoid

from cosmoebl.constants import C_KM_S, MPC_KM

__all__ = ["DEFAULT_N_DISTANCE_GRID", "Cosmology", "FlatCosmology"]

DEFAULT_N_DISTANCE_GRID = 20_001
"""Trapezoid nodes for the comoving-distance lookup, spaced uniformly in sqrt(z).

See `FlatCosmology._tabulate_comoving_distance` for why sqrt.
"""

_FOUR_PI_OVER_THREE = 4.0 * np.pi / 3.0


@lru_cache(maxsize=8)
def _distance_nodes(z_max: float, n_grid: int) -> NDArray[np.float64]:
    """Redshift nodes for the distance lookup, shared across instances.

    They depend only on the range and the resolution, not on the cosmology, so
    every instance built with the same settings can use the same array.
    """
    nodes = np.linspace(0.0, np.sqrt(z_max), n_grid) ** 2
    # sqrt(z_max)**2 lands a couple of ulp above z_max, which the range guard
    # then rejects. Pin the endpoint rather than widen the guard.
    nodes[-1] = z_max
    nodes.setflags(write=False)
    return nodes


@runtime_checkable
class Cosmology(Protocol):
    """Everything the EBL and opacity chain needs from a background model."""

    def hubble_parameter(self, z: ArrayLike) -> NDArray[np.float64]:
        """H(z) in km s^-1 Mpc^-1."""
        ...

    def comoving_distance(self, z: ArrayLike) -> NDArray[np.float64]:
        """Line-of-sight comoving distance in Mpc."""
        ...

    def luminosity_distance(self, z: ArrayLike) -> NDArray[np.float64]:
        """Luminosity distance in Mpc."""
        ...

    def abs_dt_dz(self, z: ArrayLike) -> NDArray[np.float64]:
        """|dt/dz| in seconds."""
        ...

    def comoving_shell_volume(self, z_low: ArrayLike, z_high: ArrayLike) -> NDArray[np.float64]:
        """All-sky comoving volume between two redshifts, in Mpc^3."""
        ...


class FlatCosmology(ABC):
    """Base class for spatially flat models.

    A subclass supplies ``hubble_parameter`` and ``comoving_distance``; the
    remaining three quantities follow from flat geometry and are implemented
    here so that no subclass can derive them inconsistently.

    Instances are immutable: a subclass calls `_freeze` at the end of its
    ``__init__``, after which any attribute assignment raises. Interpolation
    tables are therefore built once and never rebuilt, which is what allows a
    cosmology object to be shared between worker processes without the
    global-state hazards of the original scripts -- there, a forward model
    reconfigured 13 module-level globals per sample and was safe only because
    every MCMC worker happened to be a separate process.

    Subclasses must declare ``__slots__``; with the empty slots here that keeps
    instances free of a ``__dict__``, so the freeze cannot be sidestepped by
    setting an attribute nobody declared.
    """

    __slots__ = ("_frozen",)

    #: Speed of light, km s^-1.
    C_KM_S: float = C_KM_S
    #: Megaparsec in km.
    MPC_KM: float = MPC_KM

    # -- immutability --------------------------------------------------------

    def _freeze(self) -> None:
        """Seal the instance. Call once, at the end of ``__init__``."""
        object.__setattr__(self, "_frozen", True)

    def __setattr__(self, name: str, value: object) -> None:
        if getattr(self, "_frozen", False):
            raise AttributeError(
                f"{type(self).__name__} is immutable; build a new instance instead of "
                f"assigning to {name!r}."
            )
        object.__setattr__(self, name, value)

    def __delattr__(self, name: str) -> None:
        if getattr(self, "_frozen", False):
            raise AttributeError(f"{type(self).__name__} is immutable; cannot delete {name!r}.")
        object.__delattr__(self, name)

    @abstractmethod
    def hubble_parameter(self, z: ArrayLike) -> NDArray[np.float64]:
        """H(z) in km s^-1 Mpc^-1."""

    @abstractmethod
    def comoving_distance(self, z: ArrayLike) -> NDArray[np.float64]:
        """Line-of-sight comoving distance in Mpc."""

    def luminosity_distance(self, z: ArrayLike) -> NDArray[np.float64]:
        z = np.asarray(z, dtype=float)
        return (1.0 + z) * self.comoving_distance(z)

    def abs_dt_dz(self, z: ArrayLike) -> NDArray[np.float64]:
        z = np.asarray(z, dtype=float)
        # H is per Mpc; dividing by MPC_KM turns km s^-1 Mpc^-1 into s^-1.
        hubble_per_second = self.hubble_parameter(z) / MPC_KM
        return 1.0 / ((1.0 + z) * hubble_per_second)

    def comoving_shell_volume(self, z_low: ArrayLike, z_high: ArrayLike) -> NDArray[np.float64]:
        low = self.comoving_distance(z_low)
        high = self.comoving_distance(z_high)
        return _FOUR_PI_OVER_THREE * (high**3 - low**3)

    # -- shared machinery ----------------------------------------------------

    def _tabulate_comoving_distance(
        self, z_max: float, n_grid: int
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Return ``(z_nodes, D_C nodes)`` for a cumulative-trapezoid lookup.

        Nodes are uniform in sqrt(z), not in z. The integrand c/H(z) varies
        fastest near z=0, so a uniform-in-z grid spends most of its nodes where
        nothing happens and under-resolves the part that matters. Measured
        against a 4e6-node reference over z in [1e-3, 8.5]:

            uniform z,      120,001 nodes  ->  4.3e-7
            uniform sqrt z,   8,001 nodes  ->  4.3e-8
            uniform sqrt z,  20,001 nodes  ->  6.8e-9

        Six times fewer nodes for sixty times the accuracy, which is why the
        legacy grids (8,000 piecewise nodes in one file, 120,001 uniform in the
        other) are not carried over.
        """
        if n_grid < 3:
            raise ValueError("n_grid must be at least 3.")
        nodes = _distance_nodes(float(z_max), int(n_grid))
        integrand = C_KM_S / self.hubble_parameter(nodes)
        distance = cumulative_trapezoid(integrand, x=nodes, initial=0.0)
        return nodes, distance

    @staticmethod
    def _check_within(z: ArrayLike, z_max: float, what: str) -> NDArray[np.float64]:
        """Reject out-of-range redshifts instead of extrapolating silently.

        The legacy code clipped to the top of its grid, so a query past the end
        returned the boundary value and looked like a plausible number.
        """
        z = np.asarray(z, dtype=float)
        if np.any(~np.isfinite(z)):
            raise ValueError(f"{what}: redshift must be finite.")
        if np.any(z < 0.0):
            raise ValueError(f"{what}: redshift must be non-negative.")
        if np.any(z > z_max):
            raise ValueError(
                f"{what}: redshift up to {float(np.max(z)):g} requested, but this "
                f"cosmology was tabulated only to z_max={z_max:g}. Rebuild it with "
                f"a larger z_max rather than extrapolating."
            )
        return z
