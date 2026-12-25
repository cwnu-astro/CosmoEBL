"""Convergence diagnostics, used as a gate rather than a report.

The joint sampling path in the legacy code printed an acceptance fraction and
nothing else; ``get_autocorr_time`` was called on an older, cosmology-only
branch.

That matters because of how the failure looks from outside. A chain whose
walkers never left their initialisation ball still produces percentiles, still
produces a corner plot, and still produces a parameter table -- one whose
quoted intervals are the width of the starting ball rather than of the
posterior. Nothing about the output says so.

What catches it, and what does not
----------------------------------
* **Integrated autocorrelation time.** A chain far shorter than ~50 tau cannot
  be interpreted, and when it is short enough the estimate itself is not
  trustworthy. This is the check that fires first.
* **Effective sample size.** Sub-hundred ESS on an 18-dimensional posterior
  means the quoted quantiles are noise.
* **Split R-hat.** The loudest of the three on this failure, and worth
  understanding why. Walkers scattered at initialisation sit at *different*
  points; a stuck ensemble therefore has between-chain variance of order the
  initialisation scatter and within-chain variance of order nothing, so R-hat
  comes out in the hundreds rather than near 1. Roughly, R-hat stays above the
  1.01 threshold until each walker's own spread exceeds about five times the
  spread between walkers -- which a chain that has not moved never manages.
  What R-hat cannot do is the converse: a value near 1 is consistent with
  every walker being trapped in the same mode of a multimodal posterior, so it
  is necessary and not sufficient.
* **Posterior width against initialisation scatter.** Reported as a warning
  rather than a hard failure, because a run legitimately restarted from a
  previous posterior would sit near 1 as well. But when it is near 1 *and* the
  hard checks are marginal, it names the reason: the sampler never moved.

Thresholds follow Vehtari et al. 2021 (R-hat < 1.01, ESS > 400) and the
emcee documentation (chain length > 50 tau). They are arguments, not
assumptions.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

__all__ = [
    "ConvergenceError",
    "ConvergenceReport",
    "ParameterDiagnostics",
    "diagnose",
    "integrated_autocorr_time",
    "split_rhat",
]

#: emcee's guidance: a chain shorter than this many autocorrelation times has
#: not been run long enough to interpret.
DEFAULT_MIN_STEPS_PER_AUTOCORR = 50.0
#: Vehtari et al. 2021: below this, quantile estimates are unreliable.
DEFAULT_MIN_ESS = 400.0
#: Vehtari et al. 2021 tighten the classic 1.1 to 1.01.
DEFAULT_MAX_RHAT = 1.01
#: Posterior half-width must exceed the initialisation scatter by this factor
#: before the width check stops warning.
DEFAULT_MIN_WIDTH_RATIO = 2.0


class ConvergenceError(RuntimeError):
    """Raised when a chain is not fit to produce a parameter table."""


# --------------------------------------------------------------------------
# estimators
# --------------------------------------------------------------------------


def _next_power_of_two(n: int) -> int:
    power = 1
    while power < n:
        power <<= 1
    return power


def _autocorrelation_1d(x: NDArray[np.float64]) -> NDArray[np.float64]:
    """Normalised autocorrelation function of one walker, via FFT."""
    n = _next_power_of_two(x.size)
    transform = np.fft.fft(x - x.mean(), n=2 * n)
    acf = np.fft.ifft(transform * np.conjugate(transform))[: x.size].real
    if acf[0] == 0.0:
        # A perfectly constant walker: no variance, so no correlation to
        # measure. Report full correlation, which the windowing below turns
        # into a large tau and the gate turns into a failure.
        return np.ones_like(acf)
    return acf / acf[0]


def _sokal_window(taus: NDArray[np.float64], c: float) -> int:
    """Automated windowing: smallest M with M >= c * tau(M)."""
    below = np.arange(taus.size) < c * taus
    if np.any(below):
        return int(np.argmin(below))
    return taus.size - 1


def integrated_autocorr_time(chain: ArrayLike, *, c: float = 5.0) -> float:
    """Integrated autocorrelation time of one parameter, in steps.

    ``chain`` is ``[step, walker]``. Follows the Goodman-Weare estimator with
    Sokal's automated windowing, as in emcee.

    The estimate is only trustworthy when the chain is many times longer than
    the value returned; `diagnose` enforces that rather than leaving it
    to the reader.
    """
    chain = np.asarray(chain, dtype=float)
    if chain.ndim != 2:
        raise ValueError(f"chain must be [step, walker], got shape {chain.shape}.")
    n_steps = chain.shape[0]
    if n_steps < 2:
        raise ValueError("At least two steps are needed to estimate an autocorrelation time.")

    averaged = np.zeros(n_steps, dtype=float)
    for walker in range(chain.shape[1]):
        averaged += _autocorrelation_1d(chain[:, walker])
    averaged /= chain.shape[1]

    taus = 2.0 * np.cumsum(averaged) - 1.0
    return float(taus[_sokal_window(taus, c)])


def split_rhat(chain: ArrayLike) -> float:
    """Split Gelman-Rubin statistic for one parameter.

    ``chain`` is ``[step, walker]``. Each walker is split in half so that a
    drifting chain shows up as disagreement between its own two halves.

    On a stuck ensemble this is large, not near 1: walkers scattered at
    initialisation sit at different points, so between-chain variance is of
    order the scatter while within-chain variance is of order nothing. The
    degenerate case it genuinely cannot judge is every segment being exactly
    constant, which returns infinity rather than a misleading 1.
    """
    chain = np.asarray(chain, dtype=float)
    if chain.ndim != 2:
        raise ValueError(f"chain must be [step, walker], got shape {chain.shape}.")
    n_steps = chain.shape[0]
    half = n_steps // 2
    if half < 2:
        raise ValueError("At least four steps are needed for a split R-hat.")

    segments = np.concatenate([chain[:half], chain[n_steps - half :]], axis=1)
    within = segments.var(axis=0, ddof=1)
    mean_within = within.mean()
    if mean_within <= 0.0:
        # Every segment is constant: either perfectly converged or completely
        # stuck. R-hat cannot tell those apart, so say so with infinity and let
        # the autocorrelation check decide.
        return float("inf")

    between = half * segments.mean(axis=0).var(ddof=1)
    estimated_variance = (half - 1) / half * mean_within + between / half
    return float(np.sqrt(estimated_variance / mean_within))


# --------------------------------------------------------------------------
# report
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class ParameterDiagnostics:
    """Everything measured about one sampled parameter."""

    name: str
    autocorr_time: float
    ess: float
    split_rhat: float
    posterior_half_width: float
    init_scatter: float | None
    steps_per_autocorr: float

    @property
    def width_ratio(self) -> float | None:
        """Posterior half-width over the width walkers started spread across.

        Near 1 means the reported interval is the starting ball.
        """
        if self.init_scatter is None or self.init_scatter <= 0.0:
            return None
        return self.posterior_half_width / self.init_scatter


@dataclass(frozen=True)
class ConvergenceReport:
    """Verdict on whether a chain is fit to produce a parameter table.

    Holds the per-parameter diagnostics and the chain's shape, plus the checks
    that failed (which block a table) and those that only warn.
    """

    parameters: tuple[ParameterDiagnostics, ...]
    n_steps: int
    n_walkers: int
    failures: tuple[str, ...]
    warnings: tuple[str, ...]

    @property
    def is_converged(self) -> bool:
        return not self.failures

    @property
    def publication_safe(self) -> bool:
        """Whether a parameter table may be written from this chain."""
        return self.is_converged

    def raise_if_not_converged(self) -> None:
        if self.failures:
            raise ConvergenceError(
                "This chain is not fit to produce a parameter table:\n  "
                + "\n  ".join(self.failures)
                + "\n\n"
                + self.summary()
            )

    def summary(self) -> str:
        header = (
            f"{'parameter':<18}{'tau':>10}{'steps/tau':>11}{'ESS':>11}"
            f"{'R-hat':>11}{'width':>12}{'init':>12}{'ratio':>9}"
        )
        rows = [header, "-" * len(header)]
        for parameter in self.parameters:
            ratio = parameter.width_ratio
            scatter = parameter.init_scatter
            # Every numeric column uses `g` and a spare character or two: a
            # stuck chain gives R-hat in the hundreds and tau can be infinite,
            # and a column that overflows runs into its neighbour and makes the
            # report unreadable exactly when it matters most.
            rows.append(
                f"{parameter.name:<18}"
                f"{format(parameter.autocorr_time, '.4g'):>10}"
                f"{format(parameter.steps_per_autocorr, '.4g'):>11}"
                f"{format(parameter.ess, '.4g'):>11}"
                f"{format(parameter.split_rhat, '.4g'):>11}"
                f"{format(parameter.posterior_half_width, '.4g'):>12}"
                f"{'-' if scatter is None else format(scatter, '.4g'):>12}"
                f"{'-' if ratio is None else format(ratio, '.2f'):>9}"
            )
        rows.append("")
        rows.append(f"{self.n_steps} steps x {self.n_walkers} walkers")
        if self.warnings:
            rows.append("warnings:")
            rows.extend(f"  {message}" for message in self.warnings)
        rows.append("converged: " + ("yes" if self.is_converged else "NO"))
        return "\n".join(rows)


def diagnose(
    chain: ArrayLike,
    names: Sequence[str],
    *,
    init_scatter: ArrayLike | None = None,
    min_steps_per_autocorr: float = DEFAULT_MIN_STEPS_PER_AUTOCORR,
    min_ess: float = DEFAULT_MIN_ESS,
    max_rhat: float = DEFAULT_MAX_RHAT,
    min_width_ratio: float = DEFAULT_MIN_WIDTH_RATIO,
) -> ConvergenceReport:
    """Measure a chain and decide whether it may be reported.

    Parameters
    ----------
    chain
        ``[step, walker, parameter]`` -- the shape ``emcee.EnsembleSampler.get_chain()``
        returns.
    names
        One per parameter, used in the report.
    init_scatter
        The per-parameter width walkers were initialised across, if known.
        Supplying it enables the check that caught the failure this module
        exists for.
    """
    chain = np.asarray(chain, dtype=float)
    if chain.ndim != 3:
        raise ValueError(f"chain must be [step, walker, parameter], got shape {chain.shape}.")
    n_steps, n_walkers, n_parameters = chain.shape
    if len(names) != n_parameters:
        raise ValueError(f"Got {len(names)} names for {n_parameters} parameters.")

    scatter = None
    if init_scatter is not None:
        scatter = np.asarray(init_scatter, dtype=float)
        if scatter.shape != (n_parameters,):
            raise ValueError(f"init_scatter has shape {scatter.shape}, expected {(n_parameters,)}.")

    diagnostics: list[ParameterDiagnostics] = []
    failures: list[str] = []
    warnings: list[str] = []

    if n_steps < 4:
        failures.append(f"the chain is {n_steps} steps long; convergence cannot be assessed at all")

    for index, name in enumerate(names):
        parameter_chain = chain[:, :, index]
        flat = parameter_chain.reshape(-1)
        low, high = np.percentile(flat, [16.0, 84.0])
        half_width = float(high - low) / 2.0

        try:
            tau = integrated_autocorr_time(parameter_chain)
            rhat = split_rhat(parameter_chain)
        except ValueError:
            tau = float("inf")
            rhat = float("inf")

        tau = max(tau, 1.0)  # a tau below one step is not meaningful
        steps_per_tau = n_steps / tau
        ess = n_steps * n_walkers / tau

        diagnostics.append(
            ParameterDiagnostics(
                name=name,
                autocorr_time=tau,
                ess=ess,
                split_rhat=rhat,
                posterior_half_width=half_width,
                init_scatter=None if scatter is None else float(scatter[index]),
                steps_per_autocorr=steps_per_tau,
            )
        )

        if not np.isfinite(tau) or steps_per_tau < min_steps_per_autocorr:
            failures.append(
                f"{name}: chain is {steps_per_tau:.1f} autocorrelation times long, "
                f"need {min_steps_per_autocorr:g}"
            )
        if ess < min_ess:
            failures.append(f"{name}: effective sample size {ess:.0f}, need {min_ess:g}")
        if not np.isfinite(rhat) or rhat > max_rhat:
            failures.append(f"{name}: split R-hat {rhat:.4f}, need <= {max_rhat:g}")

        ratio = diagnostics[-1].width_ratio
        if ratio is not None and ratio < min_width_ratio:
            warnings.append(
                f"{name}: reported half-width {half_width:.4g} is only {ratio:.2f}x the "
                f"initialisation scatter -- the walkers may never have left their "
                f"starting ball, in which case this interval describes the "
                f"initialisation, not the posterior"
            )

    return ConvergenceReport(
        parameters=tuple(diagnostics),
        n_steps=n_steps,
        n_walkers=n_walkers,
        failures=tuple(failures),
        warnings=tuple(warnings),
    )
