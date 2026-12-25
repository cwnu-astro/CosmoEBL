"""The BL Lac SED likelihood: an intrinsic one-zone Syn+SSC spectrum attenuated by exp(-tau).

The model is an intrinsic one-zone Syn+SSC spectrum attenuated in transit:

    F_model = F_int(theta_SSC) exp[-(1 + delta_comp) tau(E, z)]

and the variance carries two independent contributions -- the quoted flux
errors, and the S21 luminosity-density uncertainty propagated through the
opacity:

    s_i^2 = sigma_obs,i^2 + (F_model,i sigma_tau,eff,i)^2
    ln L  = -0.5 sum_i [ (F_obs,i - F_model,i)^2 / s_i^2 + ln(2 pi s_i^2) ]

The second term follows from first-order propagation through
``F = F_int exp(-tau)``, where ``|dF/dtau| = F``. Because ``s_i`` depends on
the model, the Gaussian normalisation is not constant and has to be carried.

Where tau comes from
--------------------
The opacity is supplied by an `OpacitySource`, so the same likelihood
runs against the exact chain or the emulator without knowing which. That is
what makes "how much does the emulator cost us?" a measurement rather than an
argument -- see `ExactOpacity` and `EmulatedOpacity`.

A caution about delta_comp
--------------------------
It multiplies an optical depth that reaches ~20 at 1 TeV for a z ~ 1.7 source,
so it is an exponentially strong lever on the highest-energy points. A fit
that prefers it strongly negative is saying those points cannot be reproduced
any other way, which may be a statement about the EBL, about a missing
emission component, or about those points. The likelihood cannot distinguish
those; it only reports the number.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray

from cosmoebl.cosmology import Cosmology, PageCosmology
from cosmoebl.ebl import (
    ACCURACY_PROFILES,
    OpacityEmulator,
    optical_depth_with_uncertainty,
    rescale_to_cosmology,
)
from cosmoebl.likelihood.base import LogLikelihood
from cosmoebl.likelihood.sed_quality import SedQuality, describe_sed_table

__all__ = [
    "MINIMUM_ATTENUATED_ENERGY_TEV",
    "EmulatedOpacity",
    "ExactOpacity",
    "OpacitySource",
    "SedData",
    "SedLikelihood",
    "load_sed",
]

MINIMUM_ATTENUATED_ENERGY_TEV = 1.0e-3
"""Energy in TeV below which the EBL opacity is not computed.

Below 1 GeV there is no EBL photon energetic enough to pair-produce against
a gamma ray, so tau is set to exactly zero rather than computed. Keeps the
expensive chain off points where the answer is known.
"""

#: Planck's constant in eV s, for the frequency-to-energy conversion the SED
#: catalogues need.
_PLANCK_EV_S = 4.135667696e-15

_EV_PER_TEV = 1.0e12


@dataclass(frozen=True)
class SedData:
    """One source's multiwavelength spectrum.

    ``energy_ev`` and ``flux`` are the detections that enter the likelihood.
    Upper limits are kept separately: they are not Gaussian measurements and
    turning them into one would invent flux that was never observed.
    """

    source_name: str
    redshift: float
    energy_ev: NDArray[np.float64]
    flux: NDArray[np.float64]
    flux_error: NDArray[np.float64]
    upper_limit_energy_ev: NDArray[np.float64]
    upper_limit_flux: NDArray[np.float64]
    source: str
    #: What the file said about itself -- catalogues, significances, epochs.
    #: Written to provenance; never read by the likelihood.
    quality: SedQuality | None = None

    @property
    def n_points(self) -> int:
        return self.energy_ev.size

    @property
    def energy_tev(self) -> NDArray[np.float64]:
        return self.energy_ev / _EV_PER_TEV

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return (
            f"SedData({self.source_name!r}, z={self.redshift:g}, "
            f"{self.n_points} detections, {self.upper_limit_energy_ev.size} upper limits, "
            f"{self.energy_ev.min():.3g}-{self.energy_ev.max():.3g} eV)"
        )


def load_sed(path: str | Path, *, source_name: str, redshift: float) -> SedData:
    """Read a per-source SED CSV.

    A row is a detection when it has a positive error **and** is not flagged as
    an upper limit. The original loader tested only the error, ignoring the
    ``is_upper`` column the files already carry -- so any catalogue quoting an
    upper limit alongside a nonzero error would have been fitted as a
    detection.
    """
    import pandas as pd

    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"SED file not found: {path}")

    table = pd.read_csv(path, skipinitialspace=True)
    table.columns = table.columns.str.strip()

    frequency_column = next(
        (name for name in ("freq.", "freq", "frequency") if name in table.columns), None
    )
    if frequency_column is None:
        raise ValueError(f"{path.name}: no frequency column; has {list(table.columns)}.")
    for column in ("flux", "err_flux"):
        if column not in table.columns:
            raise ValueError(f"{path.name} is missing the {column!r} column.")

    for column in (frequency_column, "flux", "err_flux"):
        table[column] = pd.to_numeric(table[column], errors="coerce")

    frequency = table[frequency_column].to_numpy(float)
    flux = table["flux"].to_numpy(float)
    error = table["err_flux"].to_numpy(float)

    usable = np.isfinite(frequency) & (frequency > 0.0) & np.isfinite(flux) & (flux > 0.0)

    flagged = np.zeros(len(table), dtype=bool)
    if "is_upper" in table.columns:
        flagged = (
            table["is_upper"].astype(str).str.strip().str.lower().isin({"true", "1", "yes"})
        ).to_numpy(bool)

    detected = usable & np.isfinite(error) & (error > 0.0) & ~flagged
    limits = usable & ~detected

    energy = _PLANCK_EV_S * frequency
    order = np.argsort(energy[detected])
    limit_order = np.argsort(energy[limits])

    if not np.any(detected):
        raise ValueError(
            f"{path.name}: no detections. A fitted point needs positive frequency, "
            "positive flux, a positive error, and no upper-limit flag."
        )

    quality = describe_sed_table(
        table,
        energy_ev=energy,
        detected=detected,
        limits=limits,
        usable=usable,
        flux=flux,
        error=error,
        flagged=flagged,
    )

    return SedData(
        source_name=source_name,
        redshift=float(redshift),
        energy_ev=energy[detected][order],
        flux=flux[detected][order],
        flux_error=error[detected][order],
        upper_limit_energy_ev=energy[limits][limit_order],
        upper_limit_flux=flux[limits][limit_order],
        source=str(path),
        quality=quality,
    )


# --------------------------------------------------------------------------
# where tau comes from
# --------------------------------------------------------------------------


@runtime_checkable
class OpacitySource(Protocol):
    """Supplies ``tau`` and its S21 uncertainty for one source and energy grid."""

    def __call__(
        self, cosmology: Cosmology, redshift: float, energy_tev: NDArray[np.float64]
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]: ...


class ExactOpacity:
    """Runs the full chain, memoised on the exact parameter values.

    The cache is exact-value: nothing is rounded and nothing is interpolated.
    It only stops a repeated identical request -- plotting, diagnostics, a
    sampler proposing the same point -- from recomputing.

    Inside an MCMC that samples the background, every proposal is a cache miss,
    which is the situation `EmulatedOpacity` exists for.
    """

    def __init__(
        self,
        *,
        accuracy: str = "standard",
        z_max: float | None = None,
        propagate_uncertainty: bool = True,
        cache_size: int = 32,
    ) -> None:
        if accuracy not in ACCURACY_PROFILES:
            raise ValueError(f"Unknown accuracy profile {accuracy!r}.")
        self._settings = ACCURACY_PROFILES[accuracy]
        self.accuracy = accuracy
        self._z_max = z_max
        self._propagate = bool(propagate_uncertainty)
        self._cache: OrderedDict[tuple, tuple[NDArray, NDArray]] = OrderedDict()
        self._cache_size = int(cache_size)
        self.n_evaluations = 0

    def __call__(
        self, cosmology: Cosmology, redshift: float, energy_tev: NDArray[np.float64]
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        energy_tev = np.asarray(energy_tev, dtype=float)
        key = (cosmology, float(redshift), energy_tev.tobytes(), self.accuracy)
        cached = self._cache.get(key)
        if cached is not None:
            self._cache.move_to_end(key)
            return cached

        tau = np.zeros_like(energy_tev)
        sigma = np.zeros_like(energy_tev)
        attenuated = energy_tev >= MINIMUM_ATTENUATED_ENERGY_TEV

        if np.any(attenuated):
            z_max = float(self._z_max if self._z_max is not None else redshift)
            result = optical_depth_with_uncertainty(
                rescale_to_cosmology(cosmology),
                energy_tev[attenuated],
                z_max=z_max,
                source_redshifts=[float(redshift)],
                redshift_step=float(self._settings["redshift_step"]),
                n_mu=int(self._settings["n_mu"]),
                n_integration=int(self._settings["n_integration"]),
            )
            source_tau, source_sigma = result.at_source_redshift(float(redshift))
            tau[attenuated] = source_tau[0]
            if self._propagate:
                sigma[attenuated] = source_sigma[0]
            self.n_evaluations += 1

        self._cache[key] = (tau, sigma)
        while len(self._cache) > self._cache_size:
            self._cache.popitem(last=False)
        return tau, sigma

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"ExactOpacity(accuracy={self.accuracy!r}, evaluations={self.n_evaluations})"


class EmulatedOpacity:
    """Reads tau out of a prebuilt interpolator over ``(t0, H0, q0)``.

    Only meaningful for a PAge background, since that is what the emulator is
    trained on; anything else raises rather than silently falling back.
    """

    def __init__(self, emulator: OpacityEmulator) -> None:
        self._emulator = emulator

    @property
    def emulator(self) -> OpacityEmulator:
        return self._emulator

    def __call__(
        self, cosmology: Cosmology, redshift: float, energy_tev: NDArray[np.float64]
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        if not isinstance(cosmology, PageCosmology):
            raise TypeError(
                f"This emulator was built over PAge parameters, so it cannot serve a "
                f"{type(cosmology).__name__}. Use ExactOpacity instead."
            )
        energy_tev = np.asarray(energy_tev, dtype=float)
        tau_grid, sigma_grid = self._emulator.at_source_redshift(
            cosmology.t0_gyr, cosmology.h0, cosmology.q0, float(redshift)
        )
        tau = np.interp(energy_tev, self._emulator.energy_tev, tau_grid[0])
        sigma = np.interp(energy_tev, self._emulator.energy_tev, sigma_grid[0])
        below = energy_tev < MINIMUM_ATTENUATED_ENERGY_TEV
        tau[below] = 0.0
        sigma[below] = 0.0
        return tau, sigma

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"EmulatedOpacity({self._emulator!r})"


# --------------------------------------------------------------------------
# the likelihood
# --------------------------------------------------------------------------


class SedLikelihood:
    """Gaussian in flux, with the S21 opacity uncertainty carried in the variance."""

    name = "sed"

    def __init__(
        self,
        data: SedData,
        opacity: OpacitySource,
        *,
        synchrotron_self_absorption: bool = True,
    ) -> None:
        from cosmoebl.sed import SSC_PARAMETER_NAMES

        self._data = data
        self._opacity = opacity
        self._ssa = bool(synchrotron_self_absorption)
        self.parameter_names: tuple[str, ...] = (*SSC_PARAMETER_NAMES, "delta_comp")

    @property
    def data(self) -> SedData:
        return self._data

    @property
    def opacity(self) -> OpacitySource:
        return self._opacity

    @property
    def n_points(self) -> int:
        return self._data.n_points

    def model_flux(
        self, cosmology: Cosmology, parameters: Mapping[str, float]
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
        """Return ``(F_model, tau_effective, sigma_tau_effective)``."""
        from cosmoebl.sed import SscParameters, apply_attenuation, intrinsic_sed

        ssc = SscParameters.from_vector(
            [float(parameters[name]) for name in self.parameter_names[:-1]]
        )
        delta_comp = float(parameters["delta_comp"])
        amplitude = 1.0 + delta_comp

        intrinsic = intrinsic_sed(
            ssc, cosmology, self._data.redshift, self._data.energy_ev, ssa=self._ssa
        )
        tau, sigma_tau = self._opacity(cosmology, self._data.redshift, self._data.energy_tev)
        model = apply_attenuation(intrinsic, tau, delta_comp=delta_comp)
        return model, amplitude * tau, abs(amplitude) * sigma_tau

    def __call__(self, cosmology: Cosmology, parameters: Mapping[str, float]) -> LogLikelihood:
        if float(parameters["delta_comp"]) <= -1.0:
            return LogLikelihood.rejected(
                self.name, "delta_comp <= -1 gives a negative optical-depth amplitude"
            )
        try:
            model, tau_effective, sigma_tau = self.model_flux(cosmology, parameters)
        except (ValueError, TypeError, FloatingPointError) as error:
            return LogLikelihood.rejected(self.name, str(error))

        if not np.all(np.isfinite(model)) or np.any(model <= 0.0):
            return LogLikelihood.rejected(self.name, "non-finite or non-positive model flux")
        if np.any(tau_effective < 0.0) or np.any(sigma_tau < 0.0):
            return LogLikelihood.rejected(self.name, "negative optical depth")

        data = self._data
        # First-order propagation through F = F_int exp(-tau): |dF/dtau| = F.
        # The two error sources have different origins and no published
        # cross-covariance, so they add in quadrature.
        variance = data.flux_error**2 + (model * sigma_tau) ** 2
        variance = np.maximum(variance, 1.0e-60)

        residual = data.flux - model
        chi_square = float(np.sum(residual**2 / variance))
        # Not constant: the variance depends on the model through sigma_tau.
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
                "tau_max": float(np.max(tau_effective)),
                "transmission_min": float(np.exp(-np.max(tau_effective))),
                "sigma_tau_max": float(np.max(sigma_tau)),
                "delta_comp": float(parameters["delta_comp"]),
            },
        )

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return (
            f"SedLikelihood({self._data.source_name!r}, {self.n_points} points, "
            f"opacity={self._opacity!r})"
        )
