"""The PAge background: three numbers instead of a dark-energy model.

PAge (Parameterisation based on cosmic Age, Huang 2020) describes the whole
late-time expansion history with the cosmic age ``t0``, the Hubble constant
``H0`` and the present-day deceleration ``q0``, without committing to a form
for dark energy. Writing ``p_age = H0 t0`` and

    eta   = 1 - (3/2) p_age^2 (1 + q0)
    a(x)  = x^(2/3) exp[(x - 1)(eta x + 3 p_age - eta - 2) / 3]
    H(x)  = H0 [1 + (2 / 3 p_age)(1 - eta x)(1/x - 1)]

with ``x = t / t0``, redshift follows from ``a(x) = 1 / (1 + z)``, which has no
closed-form inverse and is inverted here through a monotonic lookup.

This replaces two independent implementations of the same equations: ``class
PAge`` in ``PAge_SED_EBL_visualization_on.py`` and the module-level ``page_*``
functions in ``s21_page_tau_exact_core.py``. They were measured to agree to
0.3 ppm in D_L, so the merge fixes a maintenance hazard rather than a wrong
number -- but they differed in three ways worth recording:

* the visualisation script hard-coded ``Gyr_per_H0 = 977.792`` where the exact
  value is 977.7922216807891, so the SED branch and the EBL branch were running
  marginally different cosmologies;
* their inversion lookups used 20,000 and 200,000 nodes;
* their distance grids used 8,000 piecewise and 120,001 uniform nodes.

None of those choices was written down or justified anywhere. The defaults
here were picked from a convergence study and are stated in the constants
below.

Instances are immutable and hashable, so they can be used as cache keys and
passed to worker processes. That is the point: the legacy engine reconfigured
13 module-level globals per sample and was safe only because every MCMC worker
happened to be a separate process.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from numpy.typing import ArrayLike, NDArray

from cosmoebl.constants import GYR_PER_INVERSE_H0
from cosmoebl.cosmology.base import DEFAULT_N_DISTANCE_GRID, FlatCosmology

__all__ = ["DEFAULT_N_TIME_LOOKUP", "DEFAULT_Z_MAX", "PageCosmology"]

DEFAULT_N_TIME_LOOKUP = 50_000
"""Nodes used to invert a(x) = 1/(1+z).

Measured against a 4e6-node reference at z in {0.1, 1, 1.68, 3, 6, 8.5}:

      5,000 -> 1.0e-06        50,000 -> 9.8e-09   (this default)
     20,000 -> 6.8e-08       200,000 -> 6.9e-10

Combined with the distance grid this lands near 1e-8 overall, two orders
below anything the data can resolve. An instance costs 0.99 ms to build,
which an MCMC over the background pays once per proposal -- see
`_time_nodes` for why it is not twice that.
"""

DEFAULT_Z_MAX = 10.0
"""Highest redshift the background is tabulated to.

The SED, SN and quasar branches reach z ~ 7.5; the EBL tables stop at z = 6.
Ten covers everything with room to spare.
"""

# a(x) is evaluated from here up to x = 1 (the present). The lower bound is
# early enough that a(x) -> x^(2/3) to well below numerical precision.
_X_MIN = 1.0e-5


@lru_cache(maxsize=8)
def _time_nodes(n: int) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """The ``x`` grid and ``x^(2/3)``, neither of which depends on the parameters.

    Without this an instance costs 1.89 ms, of which 0.94 ms is recomputing
    these two arrays -- bit-identical every time. Caching them brings it to
    0.99 ms, and changes no result.

    It matters because an MCMC over the background builds one instance per
    proposal, and once the opacity is emulated (112 us) the cosmology is the
    dominant cost of a likelihood call. The remaining 0.54 ms is the
    exponential, which genuinely depends on the parameters.

    Handed out read-only, so a caller cannot corrupt the shared arrays.
    """
    nodes = np.asarray(np.geomspace(_X_MIN, 1.0, n), dtype=np.float64)
    power = np.asarray(np.power(nodes, 2.0 / 3.0), dtype=np.float64)
    nodes.setflags(write=False)
    power.setflags(write=False)
    return nodes, power


class PageCosmology(FlatCosmology):
    """A PAge background specified by ``(t0, H0, q0)``.

    Parameters
    ----------
    t0_gyr
        Cosmic age today, in Gyr.
    h0
        Hubble constant today, in km s^-1 Mpc^-1.
    q0
        Present-day deceleration parameter.
    z_max
        Highest redshift this instance may be queried at. Queries beyond it
        raise rather than extrapolate.
    n_time_lookup, n_distance_grid
        Resolution of the two internal lookups. The defaults come from the
        convergence study quoted above; raise them only with a measurement.

    Raises
    ------
    ValueError
        If the parameters are unphysical, or if they give a non-monotonic
        ``a(x)`` -- which happens for extreme ``(t0, H0, q0)`` combinations and
        means the expansion history is not invertible, not that the code is
        wrong.
    """

    __slots__ = (
        "_distance_nodes",
        "_distance_z_nodes",
        "_eta",
        "_h0",
        "_n_distance_grid",
        "_n_time_lookup",
        "_p_age",
        "_q0",
        "_t0_gyr",
        "_x_nodes",
        "_z_max",
        "_z_nodes_of_x",
    )

    def __init__(
        self,
        t0_gyr: float,
        h0: float,
        q0: float,
        *,
        z_max: float = DEFAULT_Z_MAX,
        n_time_lookup: int = DEFAULT_N_TIME_LOOKUP,
        n_distance_grid: int = DEFAULT_N_DISTANCE_GRID,
    ) -> None:
        t0_gyr, h0, q0 = float(t0_gyr), float(h0), float(q0)
        if not np.all(np.isfinite([t0_gyr, h0, q0])):
            raise ValueError("PAge parameters must be finite.")
        if t0_gyr <= 0.0 or h0 <= 0.0:
            raise ValueError("t0 and H0 must be positive.")
        if z_max <= 0.0:
            raise ValueError("z_max must be positive.")

        self._t0_gyr = t0_gyr
        self._h0 = h0
        self._q0 = q0
        self._z_max = float(z_max)
        self._n_time_lookup = int(n_time_lookup)
        self._n_distance_grid = int(n_distance_grid)

        self._p_age = (h0 / GYR_PER_INVERSE_H0) * t0_gyr
        self._eta = 1.0 - 1.5 * self._p_age**2 * (1.0 + q0)
        if self._p_age <= 0.0 or not np.isfinite(self._eta):
            raise ValueError("PAge parameters give a non-finite p_age or eta.")

        x_nodes, x_power = _time_nodes(self._n_time_lookup)
        a_nodes = self._scale_factor(x_nodes, x_power)
        if np.any(~np.isfinite(a_nodes)) or np.any(np.diff(a_nodes) <= 0.0):
            raise ValueError(
                f"PAge parameters t0={t0_gyr:g}, H0={h0:g}, q0={q0:g} do not give a "
                "monotonic scale factor, so a(x) = 1/(1+z) cannot be inverted."
            )

        # Stored increasing in z, which is the direction every query runs.
        self._z_nodes_of_x = 1.0 / a_nodes[::-1] - 1.0
        self._x_nodes = x_nodes[::-1]
        if self._z_nodes_of_x[-1] < self._z_max:
            raise ValueError(
                f"The a(x) lookup reaches only z={self._z_nodes_of_x[-1]:.4g}, below the "
                f"requested z_max={self._z_max:g}."
            )

        self._distance_z_nodes, self._distance_nodes = self._tabulate_comoving_distance(
            self._z_max, self._n_distance_grid
        )

        self._freeze()

    # -- parameters ----------------------------------------------------------

    @property
    def t0_gyr(self) -> float:
        return self._t0_gyr

    @property
    def h0(self) -> float:
        return self._h0

    @property
    def q0(self) -> float:
        return self._q0

    @property
    def z_max(self) -> float:
        return self._z_max

    @property
    def p_age(self) -> float:
        """``H0 * t0``, dimensionless."""
        return self._p_age

    @property
    def eta(self) -> float:
        """``1 - (3/2) p_age^2 (1 + q0)``."""
        return self._eta

    # -- the analytic relations ---------------------------------------------

    def _scale_factor(
        self, x: NDArray[np.float64], x_power: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        """``a(x)`` given ``x`` and ``x^(2/3)`` already computed.

        The one place the formula lives. ``__init__`` reaches it with the
        cached power from `_time_nodes`; `scale_factor` computes
        the power for an arbitrary argument.
        """
        exponent = (x - 1.0) * (self._eta * x + 3.0 * self._p_age - self._eta - 2.0) / 3.0
        return x_power * np.exp(exponent)

    def scale_factor(self, x: ArrayLike) -> NDArray[np.float64]:
        """``a(x)`` for ``x = t/t0``, normalised so ``a(1) = 1``."""
        x = np.asarray(x, dtype=float)
        if np.any(x <= 0.0):
            raise ValueError("PAge time fractions must be positive.")
        return self._scale_factor(x, np.power(x, 2.0 / 3.0))

    def hubble_ratio(self, x: ArrayLike) -> NDArray[np.float64]:
        """``H(x) / H0`` for ``x = t/t0``."""
        x = np.asarray(x, dtype=float)
        if np.any(x <= 0.0):
            raise ValueError("PAge time fractions must be positive.")
        return 1.0 + (2.0 / (3.0 * self._p_age)) * (1.0 - self._eta * x) * (1.0 / x - 1.0)

    def time_fraction(self, z: ArrayLike) -> NDArray[np.float64]:
        """Invert ``a(x) = 1/(1+z)`` and return ``x = t/t0``."""
        z = self._check_within(z, self._z_max, "time_fraction")
        return np.interp(z, self._z_nodes_of_x, self._x_nodes)

    # -- the Cosmology interface --------------------------------------------

    def hubble_parameter(self, z: ArrayLike) -> NDArray[np.float64]:
        return self._h0 * self.hubble_ratio(self.time_fraction(z))

    def comoving_distance(self, z: ArrayLike) -> NDArray[np.float64]:
        z = self._check_within(z, self._z_max, "comoving_distance")
        return np.interp(z, self._distance_z_nodes, self._distance_nodes)

    # -- value semantics -----------------------------------------------------

    def _key(self) -> tuple[float, float, float, float, int, int]:
        return (
            self._t0_gyr,
            self._h0,
            self._q0,
            self._z_max,
            self._n_time_lookup,
            self._n_distance_grid,
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, PageCosmology):
            return NotImplemented
        return self._key() == other._key()

    def __hash__(self) -> int:
        return hash((type(self).__name__, self._key()))

    def __repr__(self) -> str:
        return (
            f"PageCosmology(t0_gyr={self._t0_gyr:g}, h0={self._h0:g}, "
            f"q0={self._q0:g}, z_max={self._z_max:g})"
        )
