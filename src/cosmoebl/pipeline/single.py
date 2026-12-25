"""Fitting one source end to end: configuration, likelihoods, opacity, sampler, outputs.

Assembles the pieces the other layers provide -- priors, the four dataset
terms, an opacity source, a sampler -- from a configuration file, runs the
chain, and writes the result.

What gets written depends on whether the chain earned it. A refused chain
still produces its samples and its diagnostics, because those are what a
reader needs in order to see *why* it was refused; what it does not produce is
a parameter table. That asymmetry is the whole design: the original pipeline
wrote the table unconditionally and said nothing.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from cosmoebl.inference import (
    SAMPLING_PROFILES,
    PosteriorSampler,
    PosteriorSamples,
    SamplingProfile,
    load_priors,
    page_cosmology,
)
from cosmoebl.io.provenance import write_provenance
from cosmoebl.likelihood import JointLikelihood

__all__ = ["FitConfiguration", "FitResult", "fit_source", "load_configuration"]

#: Parameters a fit samples when the background is held fixed.
_SOURCE_ONLY = (
    "log10_k",
    "s",
    "r",
    "log10_gamma_0",
    "log10_gamma_min",
    "log10_gamma_max",
    "delta_D",
    "log10_B",
    "log10_R",
    "delta_comp",
)
#: The cosmology and its nuisance parameters, added when the background is free.
_BACKGROUND = ("t0", "H0", "q0", "MB", "delta", "beta", "gamma", "alpha")


@dataclass(frozen=True)
class FitConfiguration:
    """What a scheme file says, once read."""

    name: str
    description: str
    sample_cosmology: bool
    likelihoods: tuple[str, ...]
    fixed_cosmology: dict[str, float] = field(default_factory=dict)
    opacity_backend: str = "exact"
    accuracy: str = "standard"
    synchrotron_self_absorption: bool = True
    priors_path: Path | None = None
    legacy_compatibility: bool = False
    legacy_settings: dict[str, Any] = field(default_factory=dict)
    source: str = ""

    @property
    def sampled_parameters(self) -> tuple[str, ...]:
        if not self.sample_cosmology:
            return _SOURCE_ONLY
        return (*_BACKGROUND, *_SOURCE_ONLY)

    def __post_init__(self) -> None:
        if self.opacity_backend not in {"exact", "emulated"}:
            raise ValueError(f"Unknown opacity backend {self.opacity_backend!r}.")
        unknown = set(self.likelihoods) - {"hz", "sn", "qso", "sed"}
        if unknown:
            raise ValueError(f"Unknown likelihood terms {sorted(unknown)}.")
        if not self.sample_cosmology:
            missing = {"t0", "H0", "q0"} - set(self.fixed_cosmology)
            if missing:
                raise ValueError(
                    f"{self.name}: the background is fixed but {sorted(missing)} were not given."
                )
            # Holding the cosmology fixed while fitting datasets that only
            # constrain it is a configuration with nothing to sample.
            if not set(self.likelihoods) - {"hz", "sn", "qso"}:
                raise ValueError(
                    f"{self.name}: with the background fixed, {sorted(self.likelihoods)} "
                    "constrain nothing that is being sampled."
                )


def load_configuration(path: str | Path) -> FitConfiguration:
    """Read a scheme file such as ``configs/scheme_a.yaml``."""
    import yaml

    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Configuration not found: {path}")
    document = yaml.safe_load(path.read_text(encoding="utf-8"))

    cosmology = document.get("cosmology", {})
    ebl = document.get("ebl", {})
    sed = document.get("sed", {})
    priors = document.get("priors")
    legacy = document.get("legacy_compatibility", {}) or {}

    return FitConfiguration(
        name=str(document.get("name", path.stem)),
        description=str(document.get("description", "")),
        sample_cosmology=bool(cosmology.get("sampled", False)),
        likelihoods=tuple(document.get("likelihoods", ("sed",))),
        fixed_cosmology={
            key: float(value) for key, value in (cosmology.get("fixed") or {}).items()
        },
        opacity_backend=str(ebl.get("opacity_backend", "exact")),
        accuracy=str(ebl.get("accuracy", "standard")),
        synchrotron_self_absorption=bool(sed.get("synchrotron_self_absorption", True)),
        priors_path=(path.parent / priors) if priors else None,
        legacy_compatibility=bool(legacy.get("enabled", False)),
        legacy_settings=dict(legacy),
        source=str(path),
    )


@dataclass(frozen=True)
class FitResult:
    """Where a finished fit put its outputs, and whether it earned a table."""

    source_name: str
    directory: Path
    samples: PosteriorSamples
    chain_path: Path
    provenance_path: Path
    table_path: Path | None
    refusal: str | None

    @property
    def publication_safe(self) -> bool:
        return self.table_path is not None

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        verdict = "table written" if self.publication_safe else "table refused"
        return f"FitResult({self.source_name!r}, {verdict}, {self.directory})"


def fit_source(
    configuration: FitConfiguration,
    *,
    source_name: str,
    redshift: float,
    sed_path: str | Path,
    profile: SamplingProfile | str,
    output_directory: str | Path,
    seed: int = 0,
    emulator_path: str | Path | None = None,
    progress: bool = False,
    search_from: Path | None = None,
) -> FitResult:
    """Run one source through the configured scheme and write the outputs."""
    from cosmoebl.likelihood import (
        HubbleLikelihood,
        QuasarLikelihood,
        SedLikelihood,
        SupernovaLikelihood,
        load_hubble_data,
        load_quasar_data,
        load_sed,
        load_supernova_data,
    )

    if isinstance(profile, str):
        profile = SAMPLING_PROFILES[profile]

    components: list[Any] = []
    if "hz" in configuration.likelihoods:
        components.append(HubbleLikelihood(load_hubble_data(search_from=search_from)))
    if "sn" in configuration.likelihoods:
        components.append(SupernovaLikelihood(load_supernova_data(search_from=search_from)))
    if "qso" in configuration.likelihoods:
        components.append(QuasarLikelihood(load_quasar_data(search_from=search_from)))
    sed_data = None
    sed_component = None
    if "sed" in configuration.likelihoods:
        opacity = _build_opacity(configuration, emulator_path)
        sed_data = load_sed(sed_path, source_name=source_name, redshift=redshift)
        sed_component = SedLikelihood(
            sed_data,
            opacity,
            synchrotron_self_absorption=configuration.synchrotron_self_absorption,
        )
        components.append(sed_component)
    if not components:
        raise ValueError(f"{configuration.name}: no likelihood terms selected.")

    priors = load_priors(configuration.priors_path).subset(configuration.sampled_parameters)
    fixed = dict(configuration.fixed_cosmology)

    def cosmology_factory(parameters):
        merged = {**fixed, **parameters}
        return page_cosmology(merged)

    sampler = PosteriorSampler(
        JointLikelihood(components), priors, cosmology_factory=cosmology_factory
    )

    # The compatibility scheme ports the reference script's two-stage start:
    # a three-pass SED-only Nelder--Mead fit with the eight background/nuisance
    # coordinates fixed, followed by finite-posterior walker initialisation.
    # This path is intentionally opt-in so the modern schemes retain their
    # simpler, convergence-first initialisation policy.
    initial_positions = None
    if configuration.legacy_compatibility:
        import math

        import numpy as np

        from cosmoebl.legacy_compat import (
            LEGACY_PARAMETER_NAMES,
            NelderMeadSettings,
            initialise_walkers_joint,
            nelder_mead_prefit,
            repair_joint_theta,
        )

        if tuple(priors.names) != LEGACY_PARAMETER_NAMES:
            raise ValueError(
                f"{configuration.name}: legacy compatibility requires the exact "
                f"18-parameter order {LEGACY_PARAMETER_NAMES}, got {priors.names}."
            )
        if sed_component is None:
            raise ValueError(f"{configuration.name}: legacy compatibility requires a SED term.")

        centre = repair_joint_theta(priors.initial, priors)
        legacy = configuration.legacy_settings
        if bool(legacy.get("automated_nelder_mead_prefit", True)):

            def log_sed_posterior(theta):
                parameters = priors.to_dict(theta)
                try:
                    cosmo = cosmology_factory(parameters)
                except (ValueError, KeyError):
                    return -math.inf
                result = sed_component(cosmo, parameters)
                if not result.is_valid:
                    return -math.inf
                # The historical prefit included only the delta_comp uniform
                # prior. It is constant inside the allowed interval but kept
                # here so the objective is mathematically identical.
                return float(result.value + priors["delta_comp"].log_density)

            settings = NelderMeadSettings(
                n_runs=int(legacy.get("nelder_mead_runs", 3)),
                maxiter=int(legacy.get("nelder_mead_maxiter", 800)),
                maxfev=int(legacy.get("nelder_mead_maxfev", 2500)),
                adaptive=bool(legacy.get("nelder_mead_adaptive", True)),
            )
            prefit = nelder_mead_prefit(centre, log_sed_posterior, priors=priors, settings=settings)
            centre = prefit.theta

        rng = np.random.default_rng(seed)
        initial_positions = initialise_walkers_joint(
            centre,
            rng,
            n_walkers=profile.n_walkers,
            priors=priors,
            log_probability=sampler.log_probability,
        )

    samples = sampler.run(
        profile,
        seed=seed,
        initial_positions=initial_positions,
        progress=progress,
    )

    directory = Path(output_directory)
    directory.mkdir(parents=True, exist_ok=True)
    safe_name = source_name.replace("/", "_").replace(" ", "_")

    chain_path = samples.save(directory / f"{safe_name}_chain.npz")
    (directory / f"{safe_name}_convergence.txt").write_text(
        samples.report() + "\n", encoding="utf-8", newline="\n"
    )

    table_path: Path | None = None
    refusal: str | None = None
    try:
        table = samples.parameter_table()
    except Exception as error:  # the gate, deliberately broad
        refusal = str(error)
    else:
        table_path = directory / f"{safe_name}_parameters.json"
        table_path.write_text(json.dumps(table, indent=2) + "\n", encoding="utf-8", newline="\n")

    provenance_path = write_provenance(
        directory / f"{safe_name}_provenance.json",
        command="fit",
        configuration=configuration.name,
        configuration_source=configuration.source,
        source_name=source_name,
        redshift=redshift,
        sed_path=str(sed_path),
        sed_data_quality=(
            None if sed_data is None or sed_data.quality is None else sed_data.quality.to_dict()
        ),
        likelihoods=list(configuration.likelihoods),
        sampled_parameters=list(priors.names),
        fixed_cosmology=fixed or None,
        legacy_compatibility=configuration.legacy_compatibility,
        legacy_settings=configuration.legacy_settings or None,
        opacity_backend=configuration.opacity_backend,
        accuracy=configuration.accuracy,
        profile=profile.name,
        seed=seed,
        acceptance_fraction=samples.acceptance_fraction,
        elapsed_seconds=samples.elapsed_seconds,
        converged=samples.convergence.is_converged,
        publication_safe=samples.publication_safe,
        convergence_failures=list(samples.convergence.failures),
        convergence_warnings=list(samples.convergence.warnings),
        parameter_table_written=table_path is not None,
        refusal=refusal,
    )

    return FitResult(
        source_name=source_name,
        directory=directory,
        samples=samples,
        chain_path=chain_path,
        provenance_path=provenance_path,
        table_path=table_path,
        refusal=refusal,
    )


def _build_opacity(configuration: FitConfiguration, emulator_path):
    from cosmoebl.ebl import OpacityEmulator
    from cosmoebl.likelihood import EmulatedOpacity, ExactOpacity

    if configuration.opacity_backend == "emulated":
        if emulator_path is None:
            raise ValueError(
                f"{configuration.name} asks for the emulated opacity backend but no "
                "emulator was given. Build one with `cosmoebl emulator`."
            )
        return EmulatedOpacity(OpacityEmulator.load(emulator_path))

    if configuration.sample_cosmology:
        # Every proposal carries a different background, so the exact chain
        # runs from scratch each time -- seconds per likelihood call against
        # the microseconds a sampler needs.
        import warnings

        warnings.warn(
            f"{configuration.name} samples the background with the exact opacity "
            "chain, so every proposal recomputes it. Build an emulator and set "
            "opacity_backend: emulated unless this is a deliberately short run.",
            RuntimeWarning,
            stacklevel=3,
        )
    return ExactOpacity(accuracy=configuration.accuracy)
