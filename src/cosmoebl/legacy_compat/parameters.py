"""Legacy joint parameter geometry, repair rules and walker initialisation.

This module ports the *initialisation* logic from
``legacy/PAge_SED_EBL_visualization_on.py`` into the package proper.  It does
not contain any EBL or SED physics; those remain in :mod:`cosmoebl.ebl` and
:mod:`cosmoebl.sed`.

The compatibility parameter order is fixed because legacy CSV files, corner
plots and downstream scripts depend on it::

    t0, H0, q0, MB, delta, beta, gamma, alpha,
    log10_k, s, r, log10_gamma_0, log10_gamma_min,
    log10_gamma_max, delta_D, log10_B, log10_R, delta_comp

Flat LCDM replaces the first three PAge coordinates by H0 and Om0.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
from numpy.typing import ArrayLike, NDArray

from cosmoebl.inference.priors import PriorSet, load_priors

__all__ = [
    "LCDM_PARAMETER_NAMES",
    "LEGACY_BACKGROUND_NAMES",
    "LEGACY_PARAMETER_NAMES",
    "LEGACY_PRIOR_FILE",
    "LEGACY_SED_NAMES",
    "gamma_order_is_valid",
    "in_legacy_prior",
    "initialise_walkers_joint",
    "load_legacy_priors",
    "parameter_names",
    "repair_joint_theta",
]

LEGACY_BACKGROUND_NAMES: tuple[str, ...] = (
    "t0",
    "H0",
    "q0",
    "MB",
    "delta",
    "beta",
    "gamma",
    "alpha",
)
"""Names of the eight background parameters that open the legacy 18-vector, in order."""
LEGACY_SED_NAMES: tuple[str, ...] = (
    "log10_k",
    "s",
    "r",
    "log10_gamma_0",
    "log10_gamma_min",
    "log10_gamma_max",
    "delta_D",
    "log10_B",
    "log10_R",
)
"""Names of the nine SSC parameters in the legacy 18-vector, in order."""
LEGACY_PARAMETER_NAMES: tuple[str, ...] = (
    *LEGACY_BACKGROUND_NAMES,
    *LEGACY_SED_NAMES,
    "delta_comp",
)
"""Order of the full legacy 18-vector: background, SSC, then `delta_comp`."""

LCDM_PARAMETER_NAMES = ("H0", "Om0", *LEGACY_PARAMETER_NAMES[3:])


def parameter_names(model: str = "PAge") -> tuple[str, ...]:
    """Sample order for the selected expansion history."""
    if model == "PAge":
        return LEGACY_PARAMETER_NAMES
    if model == "LCDM":
        return LCDM_PARAMETER_NAMES
    raise ValueError("model must be PAge or LCDM (ΛCDM).")


LEGACY_PRIOR_FILE = Path(__file__).resolve().parents[1] / "data/defaults/priors_legacy.yaml"
"""Bundled default priors; the run YAML can override their values in `parameters`."""

# Exact manual SSC centre used by the reference script.  These values are also
# in priors_legacy.yaml; keeping the three gamma values here is necessary only
# for the legacy repair fallback.
_LEGACY_GAMMA_FALLBACK = {
    "log10_gamma_min": 1.631,
    "log10_gamma_0": 4.253,
    "log10_gamma_max": 7.295,
}


def load_legacy_priors(path: str | Path | None = None, *, model: str = "PAge") -> PriorSet:
    """Return the selected model priors in sampled-vector order (PAge by default)."""
    priors = load_priors(LEGACY_PRIOR_FILE if path is None else path)
    if model == "LCDM" and path is None:
        lcdm = load_priors(LEGACY_PRIOR_FILE.with_name("priors_lcdm.yaml"))
        priors = PriorSet(
            [lcdm[name] if name in lcdm.names else priors[name] for name in parameter_names(model)]
        )
    return priors.subset(parameter_names(model))


def gamma_order_is_valid(parameters: dict[str, float], *, gap: float = 0.0) -> bool:
    """Whether ``gamma_min < gamma_0 < gamma_max`` (optionally with a gap)."""
    return bool(
        parameters["log10_gamma_min"] + gap
        < parameters["log10_gamma_0"]
        < parameters["log10_gamma_max"] - gap
    )


def in_legacy_prior(theta: ArrayLike, priors: PriorSet | None = None) -> bool:
    """Mirror the reference script's box and relational prior checks.

    The old script used strict bounds for the eight cosmology/quasar values and
    inclusive bounds for SSC and ``delta_comp``.  That asymmetry is preserved
    here because this is a regression-compatibility helper, not the general
    prior implementation.
    """
    priors = load_legacy_priors() if priors is None else priors
    theta = np.asarray(theta, dtype=float)
    if theta.shape != (len(priors),) or not np.all(np.isfinite(theta)):
        return False

    values = priors.to_dict(theta)
    for name in parameter_names("LCDM")[:-10] if "Om0" in priors.names else LEGACY_BACKGROUND_NAMES:
        prior = priors[name]
        if not (prior.lower < values[name] < prior.upper):
            return False
    for name in (*LEGACY_SED_NAMES, "delta_comp"):
        prior = priors[name]
        if not (prior.lower <= values[name] <= prior.upper):
            return False

    if values["r"] <= 0.0 or values["delta_comp"] <= -1.0:
        return False
    return gamma_order_is_valid(values)


def repair_joint_theta(
    theta: ArrayLike,
    priors: PriorSet | None = None,
    *,
    eps_frac: float = 1.0e-6,
    gamma_gap: float = 0.15,
) -> NDArray[np.float64]:
    """Clip a legacy joint vector and apply its gamma-order repair verbatim."""
    priors = load_legacy_priors() if priors is None else priors
    if tuple(priors.names) not in (LEGACY_PARAMETER_NAMES, LCDM_PARAMETER_NAMES):
        model = "LCDM" if "Om0" in priors.names else "PAge"
        priors = priors.subset(parameter_names(model))

    repaired = np.array(theta, dtype=float, copy=True)
    if repaired.shape != (len(priors),):
        raise ValueError(f"Expected {len(priors)} legacy parameters, got {repaired.shape}.")

    lower = priors.lower
    upper = priors.upper
    widths = upper - lower
    eps = eps_frac * widths
    repaired = np.clip(repaired, lower + eps, upper - eps)

    i_min = priors.names.index("log10_gamma_min")
    i_b = priors.names.index("log10_gamma_0")
    i_max = priors.names.index("log10_gamma_max")

    gmin = float(repaired[i_min])
    gb = float(repaired[i_b])
    gmax = float(repaired[i_max])

    if not (gmin + gamma_gap < gb < gmax - gamma_gap):
        # The 3.5 cap is intentionally the value in the historical repair
        # function even though the exact legacy prior is [0, 4].
        gmin = float(
            np.clip(
                gmin,
                lower[i_min] + 0.05,
                min(upper[i_min] - 0.05, 3.5),
            )
        )
        gb_low = max(lower[i_b] + 0.05, gmin + gamma_gap)
        gb_high = min(upper[i_b] - 0.05, upper[i_max] - 2.0 * gamma_gap)
        gb = float(np.clip(gb, gb_low, gb_high))
        gmax_low = max(lower[i_max] + 0.05, gb + gamma_gap)
        gmax = float(np.clip(gmax, gmax_low, upper[i_max] - 0.05))

        if not (gmin + gamma_gap < gb < gmax - gamma_gap):
            gmin = _LEGACY_GAMMA_FALLBACK["log10_gamma_min"]
            gb = _LEGACY_GAMMA_FALLBACK["log10_gamma_0"]
            gmax = _LEGACY_GAMMA_FALLBACK["log10_gamma_max"]

        repaired[i_min], repaired[i_b], repaired[i_max] = gmin, gb, gmax

    return np.asarray(repaired, dtype=np.float64)


def initialise_walkers_joint(
    centre: ArrayLike,
    rng: np.random.Generator,
    *,
    n_walkers: int = 38,
    priors: PriorSet | None = None,
    log_probability: Callable[[NDArray[np.float64]], float] | None = None,
    max_trials_per_walker: int = 10_000,
) -> NDArray[np.float64]:
    """Initialise walkers with the exact legacy scatter and repair rules.

    If ``log_probability`` is supplied, every walker is required to have a
    finite full joint posterior, matching the reference routine.  Without it,
    the function still enforces all box and gamma-order constraints and is
    useful in tests or before a likelihood has been assembled.
    """
    priors = load_legacy_priors() if priors is None else priors
    if tuple(priors.names) not in (LEGACY_PARAMETER_NAMES, LCDM_PARAMETER_NAMES):
        model = "LCDM" if "Om0" in priors.names else "PAge"
        priors = priors.subset(parameter_names(model))

    ndim = len(priors)
    if n_walkers <= 2 * ndim:
        raise ValueError(f"n_walkers={n_walkers} must be > 2*ndim={2 * ndim}.")

    centre = repair_joint_theta(centre, priors)
    lower, upper = priors.lower, priors.upper
    widths = upper - lower

    # This equals the old code exactly: SSC widths are 1e-4 of their ranges,
    # the first eight use the explicit cosmology scatters, delta_comp uses 0.05.
    scales = np.maximum(1.0e-4 * widths, 1.0e-5)
    for index, name in enumerate(priors.names[:-10]):
        scales[index] = max(priors[name].walker_scatter, 1.0e-5)
    scales[priors.names.index("delta_comp")] = priors["delta_comp"].walker_scatter

    positions = np.empty((n_walkers, ndim), dtype=float)
    for i in range(n_walkers):
        for _ in range(max_trials_per_walker):
            trial = centre + rng.normal(0.0, scales, size=ndim)
            outside = (trial <= lower) | (trial >= upper)
            if np.any(outside):
                replacement = rng.uniform(
                    lower + 1.0e-6 * widths,
                    upper - 1.0e-6 * widths,
                    size=ndim,
                )
                trial = np.where(outside, replacement, trial)
            trial = repair_joint_theta(trial, priors)

            finite = in_legacy_prior(trial, priors)
            if finite and log_probability is not None:
                try:
                    finite = bool(np.isfinite(log_probability(trial)))
                except Exception:
                    finite = False
            if finite:
                positions[i] = trial
                break
        else:
            raise RuntimeError(
                "Failed to initialise a legacy walker inside the prior and finite likelihood."
            )
    return positions
