"""The calculation behind the online calculator (/demo/), in one place.

Two callers run this file unchanged:

* ``scripts/prebuild.py`` imports it at build time to produce the curve the
  page shows before the visitor has loaded anything (``public/lab/default.json``);
* ``public/opacity-worker.js`` fetches it as text and executes it inside
  Pyodide, so what runs in the browser is byte-for-byte what ran at build.

Nothing here re-implements physics: it calls the installed ``cosmoebl``.
"""

from __future__ import annotations

import json
import sys
import time

import numpy as np
import scipy

import cosmoebl
from cosmoebl.cosmology import PageCosmology, s21_fiducial
from cosmoebl.ebl import (
    ACCURACY_PROFILES,
    optical_depth,
    optical_depth_with_uncertainty,
    rescale_to_cosmology,
)

# Observed energies, 0.03-30 TeV: the window in which EBL absorption goes
# from negligible to total for the redshifts the instrument allows.
ENERGY = np.geomspace(0.03, 30.0, 40)
_reference_cache: dict[tuple[str, float], tuple[np.ndarray, float]] = {}


def _chain(luminosity_density, z: float, settings: dict, with_sigma: bool):
    if with_sigma:
        result = optical_depth_with_uncertainty(
            luminosity_density, ENERGY, z_max=z, source_redshifts=[z], **settings
        )
        tau, sigma = result.at_source_redshift(z)
        return tau[0], sigma[0]
    grid = optical_depth(luminosity_density, ENERGY, z_max=z, source_redshifts=[z], **settings)
    return grid.at_source_redshift(z)[0], None


def s21_reference(z: float, accuracy: str) -> tuple[np.ndarray, float]:
    """tau and its compute time under S21's own cosmology (flat LCDM, H0 = 70,
    Omega_m = 0.3), which the published S21 table assumed: the same chain,
    energies and grid rule as the visitor's curve, cached per redshift."""
    key = (accuracy, round(z, 4))
    if key not in _reference_cache:
        started = time.perf_counter()
        settings = dict(ACCURACY_PROFILES[accuracy])
        tau, _ = _chain(rescale_to_cosmology(s21_fiducial()), z, settings, False)
        _reference_cache[key] = (tau, time.perf_counter() - started)
    return _reference_cache[key]


def compute(payload: str) -> str:
    """JSON in (t0, h0, q0, z, accuracy, sigma), JSON out (curves and timings).

    ``"reference": false`` skips the S21 curve, for a caller that already has
    it (the page loads them precomputed for every slider position) and would
    otherwise wait for the same integral twice.
    """
    p = json.loads(payload)
    settings = dict(ACCURACY_PROFILES[p["accuracy"]])
    z = float(p["z"])

    started = time.perf_counter()
    cosmology = PageCosmology(float(p["t0"]), float(p["h0"]), float(p["q0"]))
    tau, sigma = _chain(rescale_to_cosmology(cosmology), z, settings, bool(p["sigma"]))
    seconds_user = time.perf_counter() - started

    reference, seconds_reference = (
        s21_reference(z, p["accuracy"]) if p.get("reference", True) else (None, 0.0)
    )

    return json.dumps(
        {
            "energy_tev": ENERGY.tolist(),
            "tau": tau.tolist(),
            "sigma": None if sigma is None else sigma.tolist(),
            "tau_reference": None if reference is None else reference.tolist(),
            "seconds_user": seconds_user,
            "seconds_reference": seconds_reference,
            "p_age": cosmology.p_age,
            "eta": cosmology.eta,
            "settings": settings,
        }
    )


def versions() -> str:
    return json.dumps(
        {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "cosmoebl": cosmoebl.__version__,
        }
    )
