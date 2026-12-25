"""Flat LCDM compatibility with the supplied S2-ΛCDM+SED+EBL script.

The background distance grid preserves that script's numerical convention.
The packaged opacity uses the existing cosmology-independent S21 engine.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.interpolate import interp1d

C_KMS = 299792.458
DL_ZMAX_CAP = 8.5


class FlatLCDM:
    """Sampled flat LCDM with H0 and Om0; no radiation.

    Both background parameters are sampled by the joint MCMC. The original distance
    grid and the Pantheon zHD/zHEL convention are retained.
    """

    def __init__(self, H0: float, Om0: float):
        self.H0, self.Om0 = float(H0), float(Om0)
        if not np.isfinite([self.H0, self.Om0]).all() or self.H0 <= 0.0 or not 0.0 < self.Om0 < 1.0:
            raise ValueError("Flat LCDM requires finite H0>0 and 0<Omega_m<1.")
        self.Ode0 = 1.0 - self.Om0
        self.zmax = float(DL_ZMAX_CAP) / 0.995
        self._build_interpolators()

    def Hz(self, z):
        z = np.clip(np.atleast_1d(z), 0.0, self.zmax)
        return self.H0 * np.sqrt(self.Om0 * (1.0 + z) ** 3 + self.Ode0)

    def _build_interpolators(self):
        z_dL_max = min(self.zmax * 0.995, DL_ZMAX_CAP)
        grid_parts = [np.linspace(0.0, min(0.1, z_dL_max), 1000)]
        if z_dL_max > 0.1:
            grid_parts.append(np.linspace(0.1, min(3.0, z_dL_max), 4000))
        if z_dL_max > 3.0:
            grid_parts.append(np.linspace(3.0, z_dL_max, 3000))
        self.z_grid = np.unique(np.concatenate(grid_parts))
        self.H_grid = self.Hz(self.z_grid)
        self.Hz_interp = interp1d(
            self.z_grid,
            self.H_grid,
            kind="linear",
            bounds_error=False,
            fill_value="extrapolate",
            assume_sorted=True,
        )
        integral = cumulative_trapezoid(C_KMS / self.H_grid, self.z_grid, initial=0.0)
        self.dL_interp = interp1d(
            self.z_grid,
            (1 + self.z_grid) * integral,
            kind="linear",
            bounds_error=False,
            fill_value="extrapolate",
            assume_sorted=True,
        )

    def dL(self, z):
        z = np.clip(np.atleast_1d(z), 0.0, self.zmax * 0.995)
        return self.dL_interp(z)

    def mu(self, z):
        dL = self.dL(z)
        # dL 单位是 Mpc。这里默认 z 同时用于积分和 (1+z) 前因子。
        return 5.0 * np.log10(np.maximum(dL, 1.0)) + 25.0

    def mu_pantheon(self, zHD, zHEL):
        """
        Pantheon+/SH0ES convention for the theoretical distance modulus.

        zHD  : Hubble-diagram / cosmological redshift used in the integral.
        zHEL : heliocentric redshift used in the luminosity-distance prefactor.

        The model is
            d_L = (1 + zHEL) * c * integral_0^zHD dz' / H(z')

        Since self.mu(zHD) uses
            d_L = (1 + zHD) * c * integral_0^zHD dz' / H(z'),
        we apply the correction
            5 log10[(1 + zHEL) / (1 + zHD)].
        """
        zHD = np.asarray(zHD, dtype=float)
        zHEL = np.asarray(zHEL, dtype=float)
        mu_hd = self.mu(zHD)
        correction = 5.0 * np.log10((1.0 + zHEL) / (1.0 + zHD))
        return mu_hd + correction

    def luminosity_distance(self, z):
        # agnpy's astropy adapter, matching the reference driver.
        import astropy.units as u

        return self.dL(z) * u.Mpc


class LcdmOpacity:
    """Per-run exact-value caches, including the fractional uncertainty reference."""

    def __init__(self, namespace):
        self.engine = namespace["EXACT_EBL_ENGINE"]
        self.settings = dict(namespace["EXACT_EBL_SETTINGS"])
        self.minimum = namespace["EXACT_EBL_MIN_ENERGY_TEV"]
        self.mode = namespace["S21_UNCERTAINTY_MODE"]
        self.floor = namespace["S21_UNCERTAINTY_TAU_FLOOR"]
        self.reference = {}
        self.request = lru_cache(maxsize=namespace["EXACT_EBL_CACHE_SIZE"])(self._request)

    def _request(self, h0, omega_m, redshift, energies, uncertainty):
        energy = np.asarray(energies, dtype=float)
        settings = self.settings
        common = dict(redshift_step=settings["redshift_step"], n_mu=settings["n_mu"])
        if self.engine == "legacy":
            from cosmoebl.legacy_compat.reference.s21_lcdm_tau_exact_core import (
                compute_central_tau_for_lcdm,
                compute_tau_with_s21_uncertainty_for_lcdm,
            )

            fn = (
                compute_tau_with_s21_uncertainty_for_lcdm
                if uncertainty
                else compute_central_tau_for_lcdm
            )
            answer = fn(
                h0, omega_m, redshift, energy, ebl_integration=settings["ebl_integration"], **common
            )
            tau = np.asarray(answer["tau"])
            sigma = np.asarray(answer["sigma_tau"]) if uncertainty else np.zeros_like(tau)
        else:
            from cosmoebl.cosmology import FlatLambdaCDM
            from cosmoebl.ebl import (
                optical_depth,
                optical_depth_with_uncertainty,
                rescale_to_cosmology,
            )

            density = rescale_to_cosmology(FlatLambdaCDM(h0, omega_m))
            fn = optical_depth_with_uncertainty if uncertainty else optical_depth
            answer = fn(
                density,
                energy,
                z_max=redshift,
                source_redshifts=[redshift],
                n_integration=settings["ebl_integration"],
                **common,
            )
            if uncertainty:
                tau, sigma = answer.at_source_redshift(redshift)
            else:
                tau = answer.at_source_redshift(redshift)
                sigma = np.zeros_like(tau)
            tau, sigma = np.asarray(tau).reshape(-1), np.asarray(sigma).reshape(-1)
        if (
            tau.shape != energy.shape
            or sigma.shape != energy.shape
            or not np.all(np.isfinite([tau, sigma]))
            or np.any(tau < 0)
            or np.any(sigma < 0)
        ):
            raise RuntimeError("Invalid LCDM S21 optical depth or uncertainty.")
        return tau, sigma

    def evaluate(self, cosmology, energy, redshift, *, uncertainty=False):
        energy = np.asarray(energy, dtype=float)
        if np.any(~np.isfinite(energy)) or np.any(energy <= 0):
            raise ValueError("energy_tev must contain finite positive values.")
        tau, sigma = np.zeros_like(energy), np.zeros_like(energy)
        mask = energy >= self.minimum
        if np.any(mask):
            energies = tuple(energy[mask])
            args = (cosmology.H0, cosmology.Om0, float(redshift), energies)
            if uncertainty and self.mode == "reference_fractional":
                key = (float(redshift), energies)
                if key not in self.reference:
                    self.reference[key] = self.request(*args, True)
                reference_tau, reference_sigma = self.reference[key]
                central, _ = self.request(*args, False)
                scale = np.ones_like(central)
                stable = reference_tau > self.floor
                scale[stable] = central[stable] / reference_tau[stable]
                error = reference_sigma * np.maximum(scale, 0.0)
            else:
                central, error = self.request(*args, uncertainty)
            tau[mask], sigma[mask] = central, error
        return (tau, sigma) if uncertainty else tau
