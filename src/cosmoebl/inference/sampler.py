"""Running the sampler, and refusing to report a chain that has not converged.

The gate is the point. In the original pipeline a chain of any length produced
percentiles, a corner plot and a parameter table, with nothing in the output
saying whether those intervals described the posterior or the ball the walkers
started in. Here `PosteriorSamples.parameter_table` raises unless the
diagnostics pass, and the profile used to generate it is recorded alongside.

Profiles have no default. The original defaulted to a smoke-test
configuration -- two burn-in and four production steps -- unless an
environment variable said otherwise, so an ordinary invocation silently
produced a chain far too short to interpret.
"""

from __future__ import annotations

import logging
import math
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import ArrayLike, NDArray

from cosmoebl.cosmology import Cosmology, PageCosmology
from cosmoebl.inference.convergence import ConvergenceReport, diagnose
from cosmoebl.inference.priors import PriorSet
from cosmoebl.likelihood.base import JointLikelihood

_log = logging.getLogger(__name__)

__all__ = [
    "SAMPLING_PROFILES",
    "CosmologyFactory",
    "PosteriorSampler",
    "PosteriorSamples",
    "SamplingProfile",
    "page_cosmology",
]

CosmologyFactory = Callable[[Mapping[str, float]], Cosmology]
"""Turns a parameter mapping into the background the likelihoods evaluate on."""


@dataclass(frozen=True)
class SamplingProfile:
    """How long to run, and whether the result may be reported."""

    name: str
    n_walkers: int
    n_burn: int
    n_steps: int
    publication_safe: bool
    description: str = ""
    thin: int = 1

    def __post_init__(self) -> None:
        if self.n_walkers < 4 or self.n_burn < 0 or self.n_steps < 1 or self.thin < 1:
            raise ValueError(f"{self.name}: implausible sampling profile.")


SAMPLING_PROFILES: dict[str, SamplingProfile] = {
    "smoke": SamplingProfile(
        "smoke", 38, 2, 4, False, "wiring check only -- refuses to emit parameter tables"
    ),
    "standard": SamplingProfile("standard", 64, 400, 1000, True, "exploratory runs"),
    "science": SamplingProfile("science", 64, 800, 2000, True, "full production run"),
    "legacy_quick": SamplingProfile(
        "legacy_quick",
        38,
        2,
        4,
        False,
        "reference QUICK_TEST profile; legacy output is diagnostic only",
        thin=2,
    ),
    "legacy_science": SamplingProfile(
        "legacy_science", 64, 800, 2000, True, "reference full MCMC profile", thin=5
    ),
}
"""Named `SamplingProfile` presets, keyed by name.

`smoke` and `legacy_quick` are not publication-safe: they only check the wiring.
"""


def page_cosmology(parameters: Mapping[str, float], **kwargs) -> PageCosmology:
    """Build a PAge background from ``t0``, ``H0`` and ``q0``."""
    return PageCosmology(parameters["t0"], parameters["H0"], parameters["q0"], **kwargs)


@dataclass(frozen=True)
class PosteriorSamples:
    """A finished chain, its diagnostics, and the gate on reporting it."""

    names: tuple[str, ...]
    chain: NDArray[np.float64]
    log_probability: NDArray[np.float64]
    convergence: ConvergenceReport
    profile: SamplingProfile
    acceptance_fraction: float
    elapsed_seconds: float

    @property
    def n_steps(self) -> int:
        return self.chain.shape[0]

    @property
    def n_walkers(self) -> int:
        return self.chain.shape[1]

    @property
    def flat_chain(self) -> NDArray[np.float64]:
        thinned = self.chain[:: self.profile.thin]
        return thinned.reshape(-1, thinned.shape[2])

    @property
    def flat_log_probability(self) -> NDArray[np.float64]:
        return self.log_probability[:: self.profile.thin].reshape(-1)

    @property
    def best_fit(self) -> dict[str, float]:
        """The highest-posterior sample drawn, which is not a continuous MAP."""
        best = int(np.argmax(self.flat_log_probability))
        return dict(zip(self.names, self.flat_chain[best], strict=True))

    @property
    def publication_safe(self) -> bool:
        return self.profile.publication_safe and self.convergence.is_converged

    def percentiles(self, probabilities: ArrayLike = (16.0, 50.0, 84.0)) -> dict[str, tuple]:
        values = np.percentile(self.flat_chain, np.asarray(probabilities), axis=0)
        return {
            name: tuple(float(value) for value in values[:, index])
            for index, name in enumerate(self.names)
        }

    def parameter_table(self) -> dict[str, dict[str, float]]:
        """Median and 16-84 interval per parameter -- if the chain earned it.

        Raises rather than returning numbers when the profile is not meant for
        publication or the diagnostics failed. That refusal is the whole
        reason this class exists.
        """
        if not self.profile.publication_safe:
            raise RuntimeError(
                f"The {self.profile.name!r} profile is a wiring check "
                f"({self.profile.n_burn} burn-in + {self.profile.n_steps} steps) and "
                "cannot produce a parameter table. Rerun with 'standard' or 'science'."
            )
        self.convergence.raise_if_not_converged()

        table: dict[str, dict[str, float]] = {}
        for name, (low, median, high) in self.percentiles().items():
            table[name] = {
                "median": median,
                "minus": median - low,
                "plus": high - median,
                "half_width": 0.5 * (high - low),
            }
        return table

    def save(self, path: Path | str) -> Path:
        """Write the chain and its diagnostics to a single ``.npz``."""
        import json

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            names=np.array(self.names),
            chain=self.chain,
            log_probability=self.log_probability,
            metadata=json.dumps(
                {
                    "profile": self.profile.name,
                    "n_walkers": self.n_walkers,
                    "n_steps": self.n_steps,
                    "thin": self.profile.thin,
                    "acceptance_fraction": self.acceptance_fraction,
                    "elapsed_seconds": self.elapsed_seconds,
                    "converged": self.convergence.is_converged,
                    "publication_safe": self.publication_safe,
                    "failures": list(self.convergence.failures),
                    "warnings": list(self.convergence.warnings),
                }
            ),
        )
        return path

    def report(self) -> str:
        lines = [
            f"profile          {self.profile.name}",
            f"chain            {self.n_steps} steps x {self.n_walkers} walkers",
            f"thin             {self.profile.thin}",
            f"acceptance       {self.acceptance_fraction:.3f}",
            f"elapsed          {self.elapsed_seconds:.1f} s",
            f"publication safe {'yes' if self.publication_safe else 'NO'}",
            "",
            self.convergence.summary(),
        ]
        return "\n".join(lines)

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return (
            f"PosteriorSamples({self.n_steps}x{self.n_walkers}, "
            f"profile={self.profile.name}, safe={self.publication_safe})"
        )


class PosteriorSampler:
    """Ties a joint likelihood, a prior set and a background together."""

    def __init__(
        self,
        likelihood: JointLikelihood,
        priors: PriorSet,
        cosmology_factory: CosmologyFactory = page_cosmology,
    ) -> None:
        needed = set(likelihood.parameter_names)
        available = set(priors.names)
        missing = sorted(needed - available)
        if missing:
            raise ValueError(f"The likelihood needs parameters the priors do not define: {missing}")
        self._likelihood = likelihood
        self._priors = priors
        self._cosmology_factory = cosmology_factory

    @property
    def priors(self) -> PriorSet:
        return self._priors

    @property
    def likelihood(self) -> JointLikelihood:
        return self._likelihood

    def log_probability(self, theta: ArrayLike) -> float:
        """Log-posterior at one point, ``-inf`` outside the prior."""
        log_prior = self._priors.log_prior(theta)
        if not math.isfinite(log_prior):
            return -math.inf

        parameters = self._priors.to_dict(theta)
        try:
            cosmology = self._cosmology_factory(parameters)
        except (ValueError, KeyError):
            # Parameter combinations that are not an expansion history at all.
            return -math.inf

        total, _ = self._likelihood.evaluate(cosmology, parameters)
        if not math.isfinite(total):
            return -math.inf
        return log_prior + total

    def run(
        self,
        profile: SamplingProfile | str,
        *,
        seed: int = 0,
        centre: ArrayLike | None = None,
        initial_positions: ArrayLike | None = None,
        progress: bool = False,
        pool=None,
    ) -> PosteriorSamples:
        """Burn in, sample, then diagnose. No default profile, by design."""
        import emcee

        if isinstance(profile, str):
            if profile not in SAMPLING_PROFILES:
                raise ValueError(f"Unknown profile {profile!r}; have {sorted(SAMPLING_PROFILES)}.")
            profile = SAMPLING_PROFILES[profile]

        rng = np.random.default_rng(seed)
        if initial_positions is None:
            positions = self._priors.initial_positions(profile.n_walkers, rng, centre=centre)
        else:
            if centre is not None:
                raise ValueError("Pass either centre or initial_positions, not both.")
            positions = np.asarray(initial_positions, dtype=float)
            expected = (profile.n_walkers, len(self._priors))
            if positions.shape != expected:
                raise ValueError(
                    f"initial_positions has shape {positions.shape}, expected {expected}."
                )

        starting = np.array([self.log_probability(row) for row in positions])
        if not np.any(np.isfinite(starting)):
            raise RuntimeError(
                "Every initial walker has zero posterior probability. The starting "
                "point or the priors are wrong; a sampler cannot recover from this."
            )

        sampler = emcee.EnsembleSampler(
            profile.n_walkers, len(self._priors), self.log_probability, pool=pool
        )
        started = time.perf_counter()
        state = positions
        if profile.n_burn > 0:
            state = self._advance(sampler, state, profile.n_burn, "burn-in", progress)
            sampler.reset()
        self._advance(sampler, state, profile.n_steps, "sampling", progress)
        elapsed = time.perf_counter() - started

        chain = sampler.get_chain()
        report = diagnose(chain, self._priors.names, init_scatter=self._priors.walker_scatter)
        return PosteriorSamples(
            names=self._priors.names,
            chain=chain,
            log_probability=sampler.get_log_prob(),
            convergence=report,
            profile=profile,
            acceptance_fraction=float(np.mean(sampler.acceptance_fraction)),
            elapsed_seconds=elapsed,
        )

    @staticmethod
    def _advance(sampler, state, n_steps: int, label: str, progress: bool):
        report_every = max(1, n_steps // 10)
        started = time.perf_counter()
        for step, current in enumerate(
            sampler.sample(state, iterations=n_steps, progress=False), start=1
        ):
            state = current
            if progress and (step % report_every == 0 or step == n_steps):
                elapsed = time.perf_counter() - started
                remaining = elapsed / step * (n_steps - step)
                _log.info(
                    "%s %d/%d (%.0f%%, %.0fs left)",
                    label,
                    step,
                    n_steps,
                    100.0 * step / n_steps,
                    remaining,
                )
        return state

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"PosteriorSampler({len(self._priors)} parameters, {self._likelihood!r})"
