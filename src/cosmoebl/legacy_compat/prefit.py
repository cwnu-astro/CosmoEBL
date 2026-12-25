"""The three-pass legacy SED-only Nelder--Mead initialisation.

The routine is deliberately physics-agnostic.  It receives a callback that
returns the SED log posterior at a complete joint vector; therefore the same port
can be used by the native CosmoEBL likelihood stack and by regression tests.
Only the nine SSC coordinates and ``delta_comp`` are varied; the selected
cosmology/SN/quasar parameters are held fixed as in the reference script.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import minimize

from cosmoebl.inference.priors import PriorSet
from cosmoebl.legacy_compat.parameters import (
    LCDM_PARAMETER_NAMES,
    LEGACY_PARAMETER_NAMES,
    LEGACY_SED_NAMES,
    in_legacy_prior,
    load_legacy_priors,
    parameter_names,
    repair_joint_theta,
)

__all__ = [
    "DEFAULT_NELDER_MEAD",
    "LegacyPrefitResult",
    "NelderMeadSettings",
    "nelder_mead_prefit",
]


@dataclass(frozen=True)
class NelderMeadSettings:
    """Controls of the legacy Nelder--Mead prefit: pass count and per-pass scipy options."""

    n_runs: int = 3
    maxiter: int = 800
    maxfev: int = 2500
    adaptive: bool = True
    xatol: float = 1.0e-3
    fatol: float = 1.0e-2


DEFAULT_NELDER_MEAD = NelderMeadSettings()
"""`NelderMeadSettings` with the defaults the legacy prefit used."""


@dataclass(frozen=True)
class LegacyPrefitResult:
    """Outcome of `nelder_mead_prefit`: the optimised joint vector and how the objective moved."""

    theta: NDArray[np.float64]
    initial_objective: float
    final_objective: float
    passes_completed: int
    messages: tuple[str, ...]


def nelder_mead_prefit(
    initial_theta: ArrayLike,
    log_sed_posterior: Callable[[NDArray[np.float64]], float],
    *,
    priors: PriorSet | None = None,
    settings: NelderMeadSettings = DEFAULT_NELDER_MEAD,
) -> LegacyPrefitResult:
    """Port of ``automated_sed_neldermead_prefit`` without global state.

    ``log_sed_posterior`` must include the SED likelihood and the normalized
    uniform prior on ``delta_comp``.  Uniform SSC prior constants may be omitted
    because they do not move the optimizer.
    """
    priors = load_legacy_priors() if priors is None else priors
    if tuple(priors.names) not in (LEGACY_PARAMETER_NAMES, LCDM_PARAMETER_NAMES):
        model = "LCDM" if "Om0" in priors.names else "PAge"
        priors = priors.subset(parameter_names(model))

    theta_current = repair_joint_theta(initial_theta, priors)
    varied_names = (*LEGACY_SED_NAMES, "delta_comp")
    indices = np.array([priors.names.index(name) for name in varied_names], dtype=int)
    lower = priors.lower[indices]
    upper = priors.upper[indices]
    width = upper - lower
    fixed = theta_current.copy()

    def to_unit(theta: NDArray[np.float64]) -> NDArray[np.float64]:
        return (theta[indices] - lower) / width

    def from_unit(unit: NDArray[np.float64], base: NDArray[np.float64]) -> NDArray[np.float64]:
        candidate = base.copy()
        candidate[indices] = lower + np.asarray(unit, dtype=float) * width
        return repair_joint_theta(candidate, priors)

    def objective(unit: NDArray[np.float64], base: NDArray[np.float64]) -> float:
        unit = np.asarray(unit, dtype=float)
        if not np.all(np.isfinite(unit)):
            return 1.0e100
        if np.any(unit < 0.0) or np.any(unit > 1.0):
            penalty = np.sum(np.minimum(unit, 0.0) ** 2 + np.maximum(unit - 1.0, 0.0) ** 2)
            return float(1.0e80 * (1.0 + penalty))
        candidate = from_unit(unit, base)
        if not in_legacy_prior(candidate, priors):
            return 1.0e90
        try:
            logp = float(log_sed_posterior(candidate))
        except Exception:
            return 1.0e90
        if not np.isfinite(logp):
            return 1.0e90
        value = -2.0 * logp
        return float(value if np.isfinite(value) else 1.0e90)

    x0 = np.clip(to_unit(theta_current), 1.0e-6, 1.0 - 1.0e-6)
    initial_objective = objective(x0, fixed)
    final_objective = initial_objective
    messages: list[str] = []
    completed = 0

    for run_index in range(max(int(settings.n_runs), 0)):
        base = theta_current.copy()
        x0 = np.clip(to_unit(base), 1.0e-6, 1.0 - 1.0e-6)
        try:
            result = minimize(
                lambda unit, base=base: objective(unit, base),
                x0,
                method="Nelder-Mead",
                options={
                    "maxiter": int(settings.maxiter),
                    "maxfev": int(settings.maxfev),
                    "adaptive": bool(settings.adaptive),
                    "xatol": float(settings.xatol),
                    "fatol": float(settings.fatol),
                    "disp": False,
                },
            )
        except Exception as exc:
            messages.append(f"pass {run_index + 1}: exception: {exc}")
            break

        candidate_unit = np.clip(np.asarray(result.x, dtype=float), 0.0, 1.0)
        candidate = from_unit(candidate_unit, base)
        repaired_unit = np.clip(to_unit(candidate), 0.0, 1.0)
        candidate_objective = objective(repaired_unit, candidate)

        # The reference keeps the latest finite point even if scipy's formal
        # convergence flag is false because maxiter/maxfev was reached.
        if np.isfinite(candidate_objective) and candidate_objective < 1.0e89:
            theta_current = candidate
            final_objective = float(candidate_objective)
        else:
            final_objective = float(objective(x0, base))

        completed += 1
        messages.append(
            f"pass {run_index + 1}: success={bool(result.success)}; "
            f"objective={final_objective:.8g}; {result.message}"
        )

    # Ensure the background coordinates never moved during the SED-only prefit.
    theta_current[: (len(priors) - 10)] = fixed[: (len(priors) - 10)]
    theta_current = repair_joint_theta(theta_current, priors)
    return LegacyPrefitResult(
        theta=np.asarray(theta_current, dtype=np.float64),
        initial_objective=float(initial_objective),
        final_objective=float(final_objective),
        passes_completed=completed,
        messages=tuple(messages),
    )
