"""A fast stand-in for the opacity chain, with its error measured.

Inside an MCMC that samples the background, every proposal carries a different
``(t0, H0, q0)`` and the exact chain has to run again. Even at the speeds the
rest of this package reaches, that is seconds per likelihood call against the
microseconds a sampler needs.

But tau depends on cosmology through exactly three numbers, and smoothly. So
evaluate the exact chain on a grid over the parameter box once, and
interpolate. The legacy engine had such an emulator and removed it in favour
of exactness -- understandably, since an unquantified interpolation error in
the middle of a likelihood is indefensible.

The resolution is not to choose. `OpacityEmulator.validate` runs the
exact chain at random points the grid never saw and reports the error, so the
approximation is a measured quantity rather than a hope. Emulate when the
measured error is far below the S21 uncertainty already carried through the
same calculation; fall back to exact when it is not.

The grid holds ``tau(E, z)`` on the shared line-of-sight grid rather than
per-source values -- it is far smaller, and it serves any source redshift
below ``z_max`` rather than a fixed list.

Measured
--------
Relative error against the exact chain at points the grid never saw, over
comparisons where ``tau > 0.01``:

===========================  =====  ========  ==========  =========
box                          nodes  method    median      max
===========================  =====  ========  ==========  =========
posterior scale              3^3    linear    2.0e-04     1.1e-03
posterior scale              4^3    cubic     3.3e-06     2.1e-05
full prior box               4^3    cubic     4.4e-04     1.5e-03
===========================  =====  ========  ==========  =========

``sigma_tau`` is interpolated separately, so its error is measured
separately. Full prior box, 4^3 cubic, ``standard`` accuracy, 12 exact chains
the grid never saw, 43,506 comparisons at ``tau > 0.01``:

===========  ==========  =========
quantity     median      max
===========  ==========  =========
tau          1.9e-04     3.0e-03
sigma_tau    2.2e-04     3.1e-03
===========  ==========  =========

For context, the S21 observational uncertainty already carried through the
same calculation is ``sigma_tau/tau`` of 7-14%. Four nodes per axis puts the
interpolation error of both quantities 20-40x below that at worst and two to
three orders of magnitude below it typically, across the whole prior box.

A lookup costs about 75 microseconds, or 112 with source-redshift
interpolation, against 1.36 s for the exact chain and 53.66 s for the legacy
engine at the same settings.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.interpolate import RegularGridInterpolator

from cosmoebl.cosmology import PageCosmology
from cosmoebl.ebl.luminosity_density import rescale_to_cosmology
from cosmoebl.ebl.opacity import (
    ACCURACY_PROFILES,
    DEFAULT_N_MU,
    DEFAULT_REDSHIFT_STEP,
    build_redshift_grid,
)
from cosmoebl.ebl.spectrum import DEFAULT_N_INTEGRATION
from cosmoebl.ebl.uncertainty import optical_depth_with_uncertainty

__all__ = ["OpacityEmulator", "PageBounds"]

_log = logging.getLogger(__name__)


@dataclass(frozen=True)
class PageBounds:
    """The parameter box an emulator covers.

    Queries outside it raise. An emulator is only as good as the box it was
    trained on, and silently extrapolating a likelihood is how a sampler ends
    up exploring numbers nobody computed.
    """

    t0_gyr: tuple[float, float]
    h0: tuple[float, float]
    q0: tuple[float, float]

    def __post_init__(self) -> None:
        for name in ("t0_gyr", "h0", "q0"):
            low, high = getattr(self, name)
            if not np.isfinite([low, high]).all() or low >= high:
                raise ValueError(f"{name} bounds must be finite with low < high, got {low, high}.")

    def as_dict(self) -> dict[str, list[float]]:
        return {
            "t0_gyr": list(self.t0_gyr),
            "h0": list(self.h0),
            "q0": list(self.q0),
        }

    def sample(self, n: int, rng: np.random.Generator) -> NDArray[np.float64]:
        """Uniform points inside the box, for validation."""
        return np.column_stack(
            [
                rng.uniform(*self.t0_gyr, n),
                rng.uniform(*self.h0, n),
                rng.uniform(*self.q0, n),
            ]
        )


class OpacityEmulator:
    """Interpolates ``tau(E, z)`` and ``sigma_tau(E, z)`` over ``(t0, H0, q0)``."""

    def __init__(
        self,
        *,
        bounds: PageBounds,
        nodes: tuple[NDArray, NDArray, NDArray],
        energy_tev: NDArray[np.float64],
        redshift: NDArray[np.float64],
        tau: NDArray[np.float64],
        sigma_tau: NDArray[np.float64],
        metadata: dict[str, Any],
    ) -> None:
        self.bounds = bounds
        self.nodes = tuple(np.asarray(axis, dtype=float) for axis in nodes)
        self.energy_tev = np.asarray(energy_tev, dtype=float)
        self.redshift = np.asarray(redshift, dtype=float)
        self.metadata = dict(metadata)

        # Cubic needs four nodes per axis; fall back rather than fail, and say
        # which was used so the reported error can be read in context.
        method = "cubic" if min(axis.size for axis in self.nodes) >= 4 else "linear"
        self.method = method
        self._tau = RegularGridInterpolator(self.nodes, tau, method=method, bounds_error=True)
        self._sigma = RegularGridInterpolator(
            self.nodes, sigma_tau, method=method, bounds_error=True
        )

    # -- construction --------------------------------------------------------

    @classmethod
    def build(
        cls,
        bounds: PageBounds,
        energy_tev: ArrayLike,
        *,
        z_max: float,
        n_nodes: int | tuple[int, int, int] = 5,
        accuracy: str = "standard",
        redshift_step: float | None = None,
        n_mu: int | None = None,
        n_integration: int | None = None,
        progress: bool = False,
    ) -> OpacityEmulator:
        """Run the exact chain on a grid over the box.

        Cost is the product of the node counts, so a 5x5x5 grid is 125 exact
        chains. They are independent; nothing here parallelises them, but
        nothing stops a caller from doing so.
        """
        if accuracy not in ACCURACY_PROFILES:
            raise ValueError(f"Unknown accuracy profile {accuracy!r}.")
        settings = ACCURACY_PROFILES[accuracy]
        step = float(settings["redshift_step"] if redshift_step is None else redshift_step)
        mu = int(settings["n_mu"] if n_mu is None else n_mu)
        integration = int(settings["n_integration"] if n_integration is None else n_integration)

        counts = (n_nodes, n_nodes, n_nodes) if isinstance(n_nodes, int) else tuple(n_nodes)
        if len(counts) != 3 or any(c < 2 for c in counts):
            raise ValueError("n_nodes must give at least 2 nodes on each of the three axes.")

        axes = (
            np.linspace(*bounds.t0_gyr, counts[0]),
            np.linspace(*bounds.h0, counts[1]),
            np.linspace(*bounds.q0, counts[2]),
        )
        energy_tev = np.atleast_1d(np.asarray(energy_tev, dtype=float))
        redshift = build_redshift_grid(z_max, step)

        shape = (*counts, energy_tev.size, redshift.size)
        tau = np.empty(shape, dtype=float)
        sigma = np.empty(shape, dtype=float)

        total = counts[0] * counts[1] * counts[2]
        done = 0
        for i, t0 in enumerate(axes[0]):
            for j, h0 in enumerate(axes[1]):
                for k, q0 in enumerate(axes[2]):
                    result = _exact_grid(
                        float(t0),
                        float(h0),
                        float(q0),
                        energy_tev,
                        z_max=z_max,
                        redshift_step=step,
                        n_mu=mu,
                        n_integration=integration,
                    )
                    tau[i, j, k] = result.grid.tau
                    sigma[i, j, k] = result.sigma_tau
                    done += 1
                    if progress:
                        _log.info("emulator node %d/%d", done, total)

        return cls(
            bounds=bounds,
            nodes=axes,
            energy_tev=energy_tev,
            redshift=redshift,
            tau=tau,
            sigma_tau=sigma,
            metadata={
                "n_nodes": list(counts),
                "accuracy": accuracy,
                "redshift_step": step,
                "n_mu": mu,
                "n_integration": integration,
                "z_max": float(z_max),
            },
        )

    # -- use -----------------------------------------------------------------

    def __call__(
        self, t0_gyr: float, h0: float, q0: float
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Return ``(tau, sigma_tau)`` on the ``(energy, redshift)`` grid."""
        point = np.array([[t0_gyr, h0, q0]], dtype=float)
        try:
            tau = self._tau(point)[0]
            sigma = self._sigma(point)[0]
        except ValueError as exc:
            raise ValueError(
                f"({t0_gyr:g}, {h0:g}, {q0:g}) lies outside the emulator box "
                f"{self.bounds.as_dict()}; rebuild over a box that contains it "
                f"rather than extrapolating."
            ) from exc
        # Cubic interpolation can undershoot into small negatives where tau is
        # essentially zero. Negative opacity is not a thing.
        return np.maximum(tau, 0.0), np.maximum(sigma, 0.0)

    def at_source_redshift(
        self, t0_gyr: float, h0: float, q0: float, z_source: ArrayLike
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """``(tau, sigma_tau)`` at source redshifts, each ``[source, energy]``."""
        tau_grid, sigma_grid = self(t0_gyr, h0, q0)
        z_source = np.atleast_1d(np.asarray(z_source, dtype=float))
        if np.any(z_source < self.redshift[0]) or np.any(z_source > self.redshift[-1]):
            raise ValueError(
                f"Source redshifts must lie in [{self.redshift[0]:g}, {self.redshift[-1]:g}]."
            )
        tau = np.empty((z_source.size, self.energy_tev.size), dtype=float)
        sigma = np.empty_like(tau)
        for i_energy in range(self.energy_tev.size):
            tau[:, i_energy] = np.interp(z_source, self.redshift, tau_grid[i_energy])
            sigma[:, i_energy] = np.interp(z_source, self.redshift, sigma_grid[i_energy])
        return tau, sigma

    # -- honesty about the approximation -------------------------------------

    def validate(
        self,
        n_samples: int = 8,
        *,
        seed: int = 0,
        tau_floor: float = 0.01,
    ) -> dict[str, float | str]:
        """Compare against the exact chain at points the grid never saw.

        ``tau_floor`` excludes the regime where tau is negligible and relative
        error is meaningless: exp(-1e-8) is 1 whatever the emulator says.

        Returns median and maximum relative error for tau and sigma_tau, and
        the number of comparisons that went into them.
        """
        rng = np.random.default_rng(seed)
        points = self.bounds.sample(n_samples, rng)

        tau_errors: list[NDArray[np.float64]] = []
        sigma_errors: list[NDArray[np.float64]] = []
        for t0, h0, q0 in points:
            exact = _exact_grid(
                float(t0),
                float(h0),
                float(q0),
                self.energy_tev,
                z_max=float(self.redshift[-1]),
                redshift_step=float(self.metadata["redshift_step"]),
                n_mu=int(self.metadata["n_mu"]),
                n_integration=int(self.metadata["n_integration"]),
            )
            emulated_tau, emulated_sigma = self(float(t0), float(h0), float(q0))

            matters = exact.grid.tau > tau_floor
            if not np.any(matters):
                continue
            tau_errors.append(np.abs(emulated_tau[matters] / exact.grid.tau[matters] - 1.0))
            sigma_matters = matters & (exact.sigma_tau > 0.0)
            sigma_errors.append(
                np.abs(emulated_sigma[sigma_matters] / exact.sigma_tau[sigma_matters] - 1.0)
            )

        if not tau_errors:
            raise RuntimeError("No comparison points exceeded tau_floor.")
        tau_all = np.concatenate(tau_errors)
        sigma_all = np.concatenate(sigma_errors)
        return {
            "n_points": float(n_samples),
            "n_comparisons": float(tau_all.size),
            "tau_median_relative_error": float(np.median(tau_all)),
            "tau_max_relative_error": float(tau_all.max()),
            "sigma_tau_median_relative_error": float(np.median(sigma_all)),
            "sigma_tau_max_relative_error": float(sigma_all.max()),
            "method": self.method,
        }

    # -- persistence ---------------------------------------------------------

    def save(self, path: Path | str) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            t0_nodes=self.nodes[0],
            h0_nodes=self.nodes[1],
            q0_nodes=self.nodes[2],
            energy_tev=self.energy_tev,
            redshift=self.redshift,
            tau=self._tau.values,
            sigma_tau=self._sigma.values,
            bounds=json.dumps(self.bounds.as_dict()),
            metadata=json.dumps(self.metadata),
        )
        return path

    @classmethod
    def load(cls, path: Path | str) -> OpacityEmulator:
        with np.load(Path(path), allow_pickle=False) as payload:
            bounds = json.loads(str(payload["bounds"]))
            return cls(
                bounds=PageBounds(
                    t0_gyr=tuple(bounds["t0_gyr"]),
                    h0=tuple(bounds["h0"]),
                    q0=tuple(bounds["q0"]),
                ),
                nodes=(payload["t0_nodes"], payload["h0_nodes"], payload["q0_nodes"]),
                energy_tev=payload["energy_tev"],
                redshift=payload["redshift"],
                tau=payload["tau"],
                sigma_tau=payload["sigma_tau"],
                metadata=json.loads(str(payload["metadata"])),
            )

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        counts = "x".join(str(axis.size) for axis in self.nodes)
        return (
            f"OpacityEmulator({counts} nodes, {self.energy_tev.size} energies, "
            f"{self.redshift.size} redshifts, method={self.method!r})"
        )


def _exact_grid(
    t0_gyr: float,
    h0: float,
    q0: float,
    energy_tev: NDArray[np.float64],
    *,
    z_max: float,
    redshift_step: float = DEFAULT_REDSHIFT_STEP,
    n_mu: int = DEFAULT_N_MU,
    n_integration: int = DEFAULT_N_INTEGRATION,
):
    cosmology = PageCosmology(t0_gyr, h0, q0, z_max=max(10.0, z_max))
    return optical_depth_with_uncertainty(
        rescale_to_cosmology(cosmology),
        energy_tev,
        z_max=z_max,
        redshift_step=redshift_step,
        n_mu=n_mu,
        n_integration=n_integration,
    )
