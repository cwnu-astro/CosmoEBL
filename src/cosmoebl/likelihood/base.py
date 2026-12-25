"""Composable likelihoods over a shared background cosmology.

Each dataset owns its own loading, covariance handling and chi-square, and
declares which nuisance parameters it needs beyond the cosmology.
`JointLikelihood` adds them up.

That composability is the point. In the original code the four datasets were
welded into one function reading four module-level globals, so "drop the
quasars", "use LCDM instead of PAge" or "swap the EBL model" all meant editing
the likelihood. Here they are arguments:

    JointLikelihood([hubble, supernovae])              # cosmology only
    JointLikelihood([hubble, supernovae, quasars, sed])

Every component returns a `LogLikelihood` carrying its chi-square and
point count alongside the log-probability, because a joint fit that goes wrong
usually goes wrong in one term, and a single summed number cannot say which.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

from cosmoebl.cosmology import Cosmology

__all__ = ["JointLikelihood", "Likelihood", "LogLikelihood"]


@dataclass(frozen=True)
class LogLikelihood:
    """One dataset's contribution, with enough context to diagnose it."""

    name: str
    value: float
    chi_square: float
    n_points: int
    diagnostics: Mapping[str, float] = field(default_factory=dict)

    @classmethod
    def rejected(cls, name: str, reason: str) -> LogLikelihood:
        """A parameter point this dataset cannot be evaluated at.

        Carries the reason: a sampler that stalls is usually being rejected for
        one specific cause, and ``-inf`` alone never says which.
        """
        return cls(
            name=name,
            value=-math.inf,
            chi_square=math.inf,
            n_points=0,
            diagnostics={"rejected": 1.0, "reason": reason},  # type: ignore[dict-item]
        )

    @property
    def is_valid(self) -> bool:
        return math.isfinite(self.value)

    @property
    def reduced_chi_square(self) -> float:
        return self.chi_square / self.n_points if self.n_points > 0 else math.nan

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        if not self.is_valid:
            return f"LogLikelihood({self.name}: rejected, {self.diagnostics.get('reason', '')})"
        return (
            f"LogLikelihood({self.name}: lnL={self.value:.4f}, "
            f"chi2={self.chi_square:.2f}, N={self.n_points})"
        )


@runtime_checkable
class Likelihood(Protocol):
    """What every dataset term looks like from the outside."""

    @property
    def name(self) -> str:
        """Short identifier, used as the key in a joint result."""
        ...

    @property
    def parameter_names(self) -> tuple[str, ...]:
        """Nuisance parameters this term needs, beyond the cosmology."""
        ...

    @property
    def n_points(self) -> int:
        """Observations entering the chi-square."""
        ...

    def __call__(self, cosmology: Cosmology, parameters: Mapping[str, float]) -> LogLikelihood: ...


class JointLikelihood:
    """The sum of several dataset terms over one cosmology."""

    def __init__(self, components: Sequence[Likelihood]) -> None:
        if not components:
            raise ValueError("A joint likelihood needs at least one component.")
        names = [component.name for component in components]
        if len(set(names)) != len(names):
            raise ValueError(f"Component names must be unique, got {names}.")
        self._components = tuple(components)

    @property
    def components(self) -> tuple[Likelihood, ...]:
        return self._components

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(component.name for component in self._components)

    @property
    def parameter_names(self) -> tuple[str, ...]:
        """Union of what the components need, in first-seen order."""
        seen: dict[str, None] = {}
        for component in self._components:
            for name in component.parameter_names:
                seen.setdefault(name, None)
        return tuple(seen)

    @property
    def n_points(self) -> int:
        return sum(component.n_points for component in self._components)

    def evaluate(
        self, cosmology: Cosmology, parameters: Mapping[str, float]
    ) -> tuple[float, dict[str, LogLikelihood]]:
        """Return the total log-likelihood and every term that made it up.

        Evaluation stops at the first rejection: the terms are summed, so once
        one is ``-inf`` the total is settled, and the remaining ones can be
        expensive.
        """
        missing = [name for name in self.parameter_names if name not in parameters]
        if missing:
            raise KeyError(f"Missing parameters for the joint likelihood: {missing}")

        total = 0.0
        results: dict[str, LogLikelihood] = {}
        for component in self._components:
            result = component(cosmology, parameters)
            results[component.name] = result
            if not result.is_valid:
                return -math.inf, results
            total += result.value
        return total, results

    def __call__(self, cosmology: Cosmology, parameters: Mapping[str, float]) -> float:
        return self.evaluate(cosmology, parameters)[0]

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return (
            f"JointLikelihood({' + '.join(self.names)}, "
            f"{self.n_points} points, parameters={self.parameter_names})"
        )
