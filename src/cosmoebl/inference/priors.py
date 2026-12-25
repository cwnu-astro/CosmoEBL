"""Prior ranges, read from configuration rather than written in code.

A prior table typed by hand drifts away from the ranges the code samples, and
nothing detects it while the two live in different files with no relationship
between them. Here the YAML is the source and the table is generated from it,
so the two cannot drift.

`PriorSet.to_markdown` produces the table. Regenerate it rather than
editing it by hand.

On walker scatter
-----------------
Each prior also carries the width walkers are initialised across. That is
*not* a prior width and must never be reported as a posterior: a chain that
never left its starting ball reports half-widths equal to these scatters.
`cosmoebl.inference.convergence.diagnose` takes these values so it can say so.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import ArrayLike, NDArray

__all__ = ["DEFAULT_PRIOR_FILE", "Prior", "PriorSet", "load_priors"]

DEFAULT_PRIOR_FILE = Path(__file__).resolve().parents[3] / "configs" / "priors.yaml"
"""Shipped with the repository; `configs/priors.yaml` relative to the root."""

#: When a prior does not state a walker scatter, use this fraction of its
#: width -- the rule the original code applied to the SSC block.
_DEFAULT_SCATTER_FRACTION = 1.0e-4


def _canonical_parameter_name(name: str) -> str:
    """Read historical parameter names while emitting the paper's notation."""
    return {"p1": "s", "log10_gamma_b": "log10_gamma_0"}.get(name, name)


def _canonical_parameter_mapping(parameters: Mapping) -> dict:
    result = {}
    for name, value in parameters.items():
        canonical = _canonical_parameter_name(name)
        if canonical in result:
            if canonical == "s":
                raise ValueError("Both p1 and s specify the electron index; use s only.")
            raise ValueError(f"Multiple names specify {canonical}; use {canonical} only.")
        result[canonical] = value
    return result


@dataclass(frozen=True)
class Prior:
    """A uniform prior on one parameter, plus how to start walkers in it."""

    name: str
    lower: float
    upper: float
    initial: float
    walker_scatter: float
    section: str = ""
    label: str = ""
    unit: str = ""

    def __post_init__(self) -> None:
        if not math.isfinite(self.lower) or not math.isfinite(self.upper):
            raise ValueError(f"{self.name}: prior bounds must be finite.")
        if self.lower >= self.upper:
            raise ValueError(f"{self.name}: lower bound {self.lower} is not below {self.upper}.")
        if not self.lower <= self.initial <= self.upper:
            raise ValueError(
                f"{self.name}: initial value {self.initial} is outside "
                f"[{self.lower}, {self.upper}]."
            )
        if self.walker_scatter <= 0.0:
            raise ValueError(f"{self.name}: walker scatter must be positive.")

    @property
    def width(self) -> float:
        return self.upper - self.lower

    def contains(self, value: float) -> bool:
        return self.lower <= value <= self.upper

    @property
    def log_density(self) -> float:
        """``-ln(width)``, so the prior is normalised.

        The constant does not move the posterior shape or the maximum, but it
        keeps a reported log-evidence or log-posterior meaningful.
        """
        return -math.log(self.width)


class PriorSet:
    """An ordered collection of priors, and the vector operations on it."""

    def __init__(self, priors: Sequence[Prior]) -> None:
        if not priors:
            raise ValueError("A prior set needs at least one parameter.")
        names = [prior.name for prior in priors]
        if len(set(names)) != len(names):
            duplicates = sorted({name for name in names if names.count(name) > 1})
            raise ValueError(f"Duplicate parameter names in the prior set: {duplicates}")
        self._priors = tuple(priors)
        self._index = {prior.name: position for position, prior in enumerate(self._priors)}

    def __len__(self) -> int:
        return len(self._priors)

    def __iter__(self):
        return iter(self._priors)

    def __getitem__(self, name: str) -> Prior:
        return self._priors[self._index[_canonical_parameter_name(name)]]

    def __contains__(self, name: object) -> bool:
        return name in self._index

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(prior.name for prior in self._priors)

    @property
    def lower(self) -> NDArray[np.float64]:
        return np.array([prior.lower for prior in self._priors], dtype=float)

    @property
    def upper(self) -> NDArray[np.float64]:
        return np.array([prior.upper for prior in self._priors], dtype=float)

    @property
    def initial(self) -> NDArray[np.float64]:
        return np.array([prior.initial for prior in self._priors], dtype=float)

    @property
    def walker_scatter(self) -> NDArray[np.float64]:
        """Initialisation widths. Not prior widths, and not posterior widths."""
        return np.array([prior.walker_scatter for prior in self._priors], dtype=float)

    def subset(self, names: Iterable[str]) -> PriorSet:
        """The priors for a named subset, in the order given."""
        return PriorSet([self[name] for name in names])

    def to_dict(self, theta: ArrayLike) -> dict[str, float]:
        theta = np.asarray(theta, dtype=float)
        if theta.shape != (len(self),):
            raise ValueError(f"Expected {len(self)} parameters, got shape {theta.shape}.")
        return dict(zip(self.names, (float(value) for value in theta), strict=True))

    def to_vector(self, parameters: Mapping[str, float]) -> NDArray[np.float64]:
        parameters = _canonical_parameter_mapping(parameters)
        missing = [name for name in self.names if name not in parameters]
        if missing:
            raise KeyError(f"Missing parameters: {missing}")
        return np.array([float(parameters[name]) for name in self.names], dtype=float)

    def contains(self, theta: ArrayLike) -> bool:
        theta = np.asarray(theta, dtype=float)
        return bool(np.all(theta >= self.lower) and np.all(theta <= self.upper))

    def log_prior(self, theta: ArrayLike) -> float:
        """Normalised uniform log-prior, or ``-inf`` outside the box."""
        theta = np.asarray(theta, dtype=float)
        if theta.shape != (len(self),):
            raise ValueError(f"Expected {len(self)} parameters, got shape {theta.shape}.")
        if not np.all(np.isfinite(theta)) or not self.contains(theta):
            return -math.inf
        return float(sum(prior.log_density for prior in self._priors))

    def initial_positions(
        self,
        n_walkers: int,
        rng: np.random.Generator,
        *,
        centre: ArrayLike | None = None,
    ) -> NDArray[np.float64]:
        """A Gaussian ball of walkers, clipped inside the prior.

        Anything that lands outside is redrawn uniformly across the whole
        prior for that parameter rather than pinned to the boundary, since a
        wall of walkers sitting exactly on a bound is its own pathology.
        """
        if n_walkers <= 2 * len(self):
            raise ValueError(
                f"{n_walkers} walkers is too few for {len(self)} parameters; "
                f"an ensemble sampler needs more than {2 * len(self)}."
            )
        centre = self.initial if centre is None else np.asarray(centre, dtype=float)
        if centre.shape != (len(self),):
            raise ValueError(f"centre has shape {centre.shape}, expected {(len(self),)}.")

        positions = centre[None, :] + rng.normal(
            0.0, self.walker_scatter, size=(n_walkers, len(self))
        )
        outside = (positions < self.lower[None, :]) | (positions > self.upper[None, :])
        if np.any(outside):
            replacement = rng.uniform(
                self.lower[None, :], self.upper[None, :], size=positions.shape
            )
            positions = np.where(outside, replacement, positions)
        return positions

    def to_markdown(self) -> str:
        """The prior table, generated rather than maintained by hand."""
        header = "| Parameter | Meaning | Initial | Prior | Walker scatter |"
        rows = [header, "|---|---|---|---|---|"]
        for prior in self._priors:
            meaning = prior.label or ""
            if prior.unit:
                meaning = f"{meaning} ({prior.unit})" if meaning else prior.unit
            rows.append(
                f"| `{prior.name}` | {meaning} | {prior.initial:g} | "
                f"[{prior.lower:g}, {prior.upper:g}] | {prior.walker_scatter:g} |"
            )
        return "\n".join(rows)

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"PriorSet({len(self)} parameters: {', '.join(self.names)})"


def load_priors(
    path: str | Path | None = None, *, sections: Sequence[str] | None = None
) -> PriorSet:
    """Read ``configs/priors.yaml``.

    ``sections`` selects and orders the blocks; the default takes every block
    in file order, which for the shipped file is cosmology, nuisance, SSC,
    then the EBL completeness parameter.
    """
    import yaml

    path = Path(DEFAULT_PRIOR_FILE if path is None else path)
    if not path.exists():
        raise FileNotFoundError(f"Prior configuration not found: {path}")

    document = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(document, dict):
        raise ValueError(f"{path.name}: expected a mapping of sections at the top level.")

    chosen = list(document) if sections is None else list(sections)
    unknown = [section for section in chosen if section not in document]
    if unknown:
        raise ValueError(f"{path.name} has no sections {unknown}; has {list(document)}.")

    priors: list[Prior] = []
    for section in chosen:
        block = document[section]
        if not isinstance(block, dict):
            raise ValueError(f"{path.name}: section {section!r} is not a mapping.")
        block = _canonical_parameter_mapping(block)
        for name, entry in block.items():
            if "prior" not in entry or "init" not in entry:
                raise ValueError(f"{path.name}: {name} needs both 'prior' and 'init'.")
            lower, upper = (float(value) for value in entry["prior"])
            scatter = entry.get("walker_scatter")
            priors.append(
                Prior(
                    name=str(name),
                    lower=lower,
                    upper=upper,
                    initial=float(entry["init"]),
                    walker_scatter=(
                        float(scatter)
                        if scatter is not None
                        else max(_DEFAULT_SCATTER_FRACTION * (upper - lower), 1.0e-5)
                    ),
                    section=section,
                    label=str(entry.get("label", "")),
                    unit=str(entry.get("unit", "")),
                )
            )
    return PriorSet(priors)
