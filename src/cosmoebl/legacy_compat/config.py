"""Everything a ``legacy-fit`` run can be told, in one file.

The reference driver keeps its settings as module-level constants: the 18
priors, the Nelder--Mead passes, the emcee shape, the exact-EBL integration
grid. Some of them already read an environment variable; most did not, so
changing a prior meant editing a 7,000-line script.

This module makes the whole set addressable from one YAML file. Reading it
produces a :class:`LegacyFitConfig`, and that object knows how to hand the
driver its settings two ways:

* :meth:`LegacyFitConfig.environment` for the constants the driver already
  reads from the environment, so those keep working exactly as before, and
* :meth:`LegacyFitConfig.overrides` for everything else, written to a JSON
  file that the driver applies at two points in its configuration block.

Without ``--config`` no override file is written or passed, so a plain
``cosmoebl legacy-fit`` runs the constants written in the driver. They are
the original script's, except for the upper prior bounds of ``s``,
``delta_D`` and ``log10_R``.

Defaults come from two places that already exist, never from a second copy of
the numbers: the 18 priors from the packaged ``priors_legacy.yaml``, and the
sampling shape from the ``quick`` / ``science`` profile.
``tests/test_legacy_config.py`` asserts both against the driver's own source,
so a value edited in one place and not the other fails the suite.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from pathlib import Path, PureWindowsPath
from typing import Any

from cosmoebl.inference.priors import (
    Prior,
    PriorSet,
    _canonical_parameter_mapping,
    _canonical_parameter_name,
)
from cosmoebl.legacy_compat.parameters import (
    LEGACY_PARAMETER_NAMES,
    load_legacy_priors,
    parameter_names,
)

__all__ = [
    "ACCURACY_PRESETS",
    "PROFILE_PRESETS",
    "LegacyFitConfig",
    "load_legacy_fit_config",
]

PROFILE_PRESETS: dict[str, dict[str, int]] = {
    "quick": {
        "walkers": 38,
        "burn_in": 2,
        "steps": 4,
        "thin": 2,
        "band_samples": 50,
        "energy_points_plot": 300,
        "energy_points_peak": 800,
        "walker_trials": 50,
    },
    "science": {
        "walkers": 64,
        "burn_in": 800,
        "steps": 2000,
        "thin": 5,
        "band_samples": 250,
        "energy_points_plot": 800,
        "energy_points_peak": 1500,
        "walker_trials": 200,
    },
}
"""Sampling shape per run profile, matching the reference driver's `if QUICK_TEST:` block.

`quick` exists to prove the pipeline runs; its four production steps carry no
statistical meaning.
"""

ACCURACY_PRESETS: dict[str, dict[str, float]] = {
    "quick": {"redshift_step": 0.08, "integration_points": 140, "mu_points": 12},
    "standard": {"redshift_step": 0.04, "integration_points": 300, "mu_points": 16},
    "science": {"redshift_step": 0.02, "integration_points": 600, "mu_points": 24},
}
"""Integration grid for the exact S21 chain, from the driver's `EXACT_EBL_PROFILES`.

These are integration settings, not interpolation grids: every one of them
changes the answer, not just the runtime.
"""

#: The five catalogues the joint likelihood reads, and the driver's
#: environment variable for each.
DATA_FILE_VARIABLES: dict[str, str] = {
    "hz": "HZ_EXCEL_FILE",
    "systematics": "SYSTEMATICS_FILE",
    "sn": "SN_FILE",
    "sn_covariance": "SN_COV_FILE",
    "quasar": "QUASAR_FILE",
}

DEFAULT_DATA_FILES: dict[str, str] = {
    "hz": "Hz_data_32points.xlsx",
    "systematics": "data_MM20.dat",
    "sn": "Pantheon+SH0ES.dat",
    "sn_covariance": "Pantheon+SH0ES_STAT+SYS.cov",
    "quasar": "quasar_lusso2020_real.csv",
}

UNCERTAINTY_MODES = ("exact_linear_response", "reference_fractional")

#: Which code evaluates the exact S21 chain. Both integrate the same
#: equations on the same grid and agree to 8e-9 relative; "packaged" runs
#: the central field and the 15 S21 error responses through it together
#: rather than one at a time, which is 50 s -> 1.0 s per call on the quick
#: grid. "legacy" is the original per-response loop, kept so the two can be
#: compared at any time.
OPACITY_ENGINES = ("packaged", "legacy")

# Selecting a cosmology/QSO coordinate enables the full joint GUI likelihood.
# Keep the default SED-only selection for configurations that omit this list.
VISUALIZATION_PARAMETER_NAMES = LEGACY_PARAMETER_NAMES

_SECTIONS = (
    "model",
    "cosmology",
    "profile",
    "background",
    "source",
    "data",
    "sampler",
    "prefit",
    "visualization",
    "opacity",
    "sed",
    "parameters",
    "output",
)


@dataclass(frozen=True)
class LegacyFitConfig:
    """One resolved run: every constant the driver will use.

    Build it with :func:`load_legacy_fit_config` rather than by hand, so the
    profile defaults and the shipped priors are applied first.
    """

    # --- what is being fitted ------------------------------------------
    profile: str = "quick"
    model: str = "PAge"
    source_name: str = "FL16Y J0159.5+1046"
    redshift: float = 1.6772
    source_class: str = "BL Lac"
    sed_path: Path | None = None

    # --- where the catalogues are --------------------------------------
    data_root: Path | None = None
    data_files: dict[str, str] | None = None

    # --- emcee ----------------------------------------------------------
    walkers: int = 38
    burn_in: int = 2
    steps: int = 4
    thin: int = 2
    seed: int = 42
    processes: int = 1

    # --- Nelder--Mead prefit and walker initialisation ------------------
    prefit_enabled: bool = True
    prefit_runs: int = 3
    prefit_maxiter: int = 800
    prefit_maxfev: int = 2500
    prefit_adaptive: bool = True
    prefit_xatol: float = 1.0e-3
    prefit_fatol: float = 1.0e-2
    walker_trials: int = 50

    # --- interactive SED initialisation ---------------------------------
    visualization_enabled: bool = False
    visualization_parameters: tuple[str, ...] = LEGACY_PARAMETER_NAMES[8:]
    visualization_save_file: str = "visual_initial_parameters.yaml"

    # --- gamma-gamma opacity --------------------------------------------
    accuracy: str = "quick"
    engine: str = "packaged"
    redshift_step: float = 0.08
    integration_points: int = 140
    mu_points: int = 12
    min_energy_tev: float = 1.0e-3
    tau_scale: float = 1.0
    attenuation: bool = True
    cache_size: int = 16
    propagate_uncertainty: bool = True
    uncertainty_mode: str = "exact_linear_response"
    uncertainty_tau_floor: float = 1.0e-10

    # --- SED model -------------------------------------------------------
    synchrotron_self_absorption: bool = True

    # --- the 18 fitted parameters ---------------------------------------
    priors: PriorSet | None = None

    # --- what to write ---------------------------------------------------
    output_directory: Path = Path("legacy_fit_output")
    corner_plot: bool = True
    sed_plot: bool = True
    supplementary_files: bool = True
    posterior_band: bool = False
    band_samples: int = 50
    energy_points_plot: int = 300
    energy_points_peak: int = 800
    derived_chunk_size: int = 256

    #: True when the run was configured from a YAML file. A run without one
    #: passes no override document, so the driver keeps its own constants.
    from_file: bool = False
    #: Fields the file stated outright. A later ``--profile`` leaves these
    #: alone, so pinning walkers and then asking for the science profile gives
    #: the science burn-in with the walkers that were asked for.
    pinned: frozenset[str] = frozenset()
    background: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.background, bool):
            raise ValueError("background must be a boolean.")
        if self.background:
            object.__setattr__(self, "visualization_enabled", False)
        if self.profile not in PROFILE_PRESETS:
            raise ValueError(
                f"profile must be one of {sorted(PROFILE_PRESETS)}, got {self.profile!r}."
            )
        if self.accuracy not in ACCURACY_PRESETS:
            raise ValueError(
                f"opacity.accuracy must be one of {sorted(ACCURACY_PRESETS)}, "
                f"got {self.accuracy!r}."
            )
        if self.engine not in OPACITY_ENGINES:
            raise ValueError(
                f"opacity.engine must be one of {list(OPACITY_ENGINES)}, got {self.engine!r}."
            )
        if self.uncertainty_mode not in UNCERTAINTY_MODES:
            raise ValueError(
                f"opacity.uncertainty.mode must be one of {list(UNCERTAINTY_MODES)}, "
                f"got {self.uncertainty_mode!r}."
            )
        ndim = len(parameter_names(self.model))
        if self.walkers <= 2 * ndim:
            raise ValueError(
                f"sampler.walkers must exceed 2*ndim={2 * ndim} for emcee's stretch move, "
                f"got {self.walkers}."
            )
        for field_name in ("burn_in", "prefit_runs"):
            if getattr(self, field_name) < 0:
                raise ValueError(f"{field_name} must be non-negative.")
        for field_name in (
            "steps",
            "thin",
            "processes",
            "walker_trials",
            "prefit_maxiter",
            "prefit_maxfev",
            "cache_size",
            "band_samples",
            "energy_points_plot",
            "energy_points_peak",
            "derived_chunk_size",
        ):
            if getattr(self, field_name) < 1:
                raise ValueError(f"{field_name} must be at least 1.")
        if self.redshift <= 0.0:
            raise ValueError(f"source.redshift must be positive, got {self.redshift}.")
        if self.priors is not None and tuple(self.priors.names) != parameter_names(self.model):
            raise ValueError(
                "parameters must stay in the legacy order "
                f"{parameter_names(self.model)}, got {tuple(self.priors.names)}."
            )
        if self.model == "LCDM":
            priors = self.resolved_priors
            if priors["H0"].lower <= 0 or not (0 <= priors["Om0"].lower < priors["Om0"].upper <= 1):
                raise ValueError("LCDM requires H0 > 0 and an Om0 prior within [0, 1].")
        _validate_visualization_parameters(
            self.visualization_parameters,
            "visualization.parameters",
            allowed=parameter_names(self.model),
        )
        save_path = Path(self.visualization_save_file)
        if (
            not self.visualization_save_file.strip()
            or save_path.is_absolute()
            or ".." in save_path.parts
        ):
            raise ValueError(
                "visualization.save_file must name a file inside the output directory."
            )

    @property
    def resolved_priors(self) -> PriorSet:
        """Active model priors, falling back to the bundled YAML defaults."""
        return load_legacy_priors(model=self.model) if self.priors is None else self.priors

    @property
    def resolved_data_files(self) -> dict[str, str]:
        return dict(DEFAULT_DATA_FILES if self.data_files is None else self.data_files)

    def environment(self) -> dict[str, str]:
        """The driver constants that already read an environment variable."""
        flag = {True: "1", False: "0"}
        variables = {
            "COSMOEBL_MODEL": self.model,
            "QUICK_TEST": flag[self.profile == "quick"],
            "EXACT_EBL_PROFILE": self.accuracy,
            "EXACT_EBL_ENGINE": self.engine,
            "S21_UNCERTAINTY_MODE": self.uncertainty_mode,
            "USE_SYNCHROTRON_SELF_ABSORPTION": flag[self.synchrotron_self_absorption],
            "SSC_SOURCE_CLASS": self.source_class,
            "RANDOM_SEED_JOINT": str(self.seed),
            "JOINT_NPROCESSES": str(self.processes),
            "JOINT_N_WALKERS": str(self.walkers),
            "JOINT_N_BURN": str(self.burn_in),
            "JOINT_N_STEPS": str(self.steps),
            "JOINT_THIN": str(self.thin),
            "JOINT_N_BAND_SAMPLES": str(self.band_samples),
            "JOINT_N_E_PLOT": str(self.energy_points_plot),
            "JOINT_N_E_PEAK": str(self.energy_points_peak),
            "DERIVED_POSTERIOR_CHUNK_SIZE": str(self.derived_chunk_size),
            "RUN_AUTOMATED_NELDERMEAD_PREFIT": flag[self.prefit_enabled and self.prefit_runs > 0],
            "AUTO_NM_N_RUNS": str(self.prefit_runs if self.prefit_enabled else 0),
            "GUI_NM_MAXITER": str(self.prefit_maxiter),
            "GUI_NM_MAXFEV": str(self.prefit_maxfev),
            "GUI_NM_ADAPTIVE": flag[self.prefit_adaptive],
            "MAKE_CORNER_PLOT": flag[self.corner_plot],
            "MAKE_SED_PLOT": flag[self.sed_plot],
            "WRITE_SUPPLEMENTARY_FILES": flag[self.supplementary_files],
            "MAKE_POSTERIOR_BAND": flag[self.posterior_band],
            "SHOW_INTERACTIVE_PREFIT_GUI": flag[self.visualization_enabled],
            "GUI_PARAMETER_NAMES": json.dumps(list(self.visualization_parameters)),
            "SHOW_INITIAL_PREVIEW": "0",
        }
        if self.data_root is not None:
            variables["JOINT_DATA_ROOT"] = str(self.data_root)
            for key, name in self.resolved_data_files.items():
                candidate = Path(name)
                path = candidate if candidate.is_absolute() else self.data_root / candidate
                variables[DATA_FILE_VARIABLES[key]] = str(path)
        return variables

    def overrides(self) -> dict[str, Any]:
        """The constants with no environment variable, for the JSON document.

        Keys are the driver's own constant names, so a reader can grep for any
        of them in ``reference/PAge_SED_EBL_visualization_on.py``.
        """
        priors = self.resolved_priors
        background = parameter_names(self.model)[:-10]
        sed_names = LEGACY_PARAMETER_NAMES[8:17]
        return {
            "background": {
                "COSMO_QSO_INIT": {name: priors[name].initial for name in background},
                "COSMO_QSO_PRIOR_RANGES": {
                    name: [priors[name].lower, priors[name].upper] for name in background
                },
                "COSMO_QSO_SCATTER": {name: priors[name].walker_scatter for name in background},
            },
            "model": {
                "SOURCE_NAME": self.source_name,
                "REDSHIFT": self.redshift,
                "SED_INIT": [priors[name].initial for name in sed_names],
                "SED_PRIOR_RANGES": {
                    name: [priors[name].lower, priors[name].upper] for name in sed_names
                },
                "SED_SCATTER": [priors[name].walker_scatter for name in sed_names],
                "COMPLETENESS_DELTA_INIT": priors["delta_comp"].initial,
                "COMPLETENESS_DELTA_BOUNDS": [
                    priors["delta_comp"].lower,
                    priors["delta_comp"].upper,
                ],
                "COMPLETENESS_DELTA_SCATTER": priors["delta_comp"].walker_scatter,
                "EXACT_EBL_SETTINGS": {
                    "redshift_step": self.redshift_step,
                    "ebl_integration": int(self.integration_points),
                    "n_mu": int(self.mu_points),
                },
                "EXACT_EBL_MIN_ENERGY_TEV": self.min_energy_tev,
                "EXACT_EBL_CACHE_SIZE": int(self.cache_size),
                "EBL_TAU_SCALE": self.tau_scale,
                "USE_EBL_ATTENUATION": bool(self.attenuation),
                "PROPAGATE_S21_PHYSICAL_UNCERTAINTY": bool(self.propagate_uncertainty),
                "S21_UNCERTAINTY_TAU_FLOOR": self.uncertainty_tau_floor,
                "MAX_INITIAL_RANDOM_TRIALS": int(self.walker_trials),
                # These three go through the override document rather than the
                # environment because the driver's `else:` branch -- the one
                # QUICK_TEST=0 takes -- reassigns MAKE_CORNER_PLOT and
                # MAKE_POSTERIOR_BAND after reading them, so on the science
                # profile the environment variables have no effect at all. The
                # override is applied after that branch.
                "MAKE_CORNER_PLOT": bool(self.corner_plot),
                "MAKE_SED_PLOT": bool(self.sed_plot),
                "MAKE_POSTERIOR_BAND": bool(self.posterior_band),
                "GUI_NM_XATOL": self.prefit_xatol,
                "GUI_NM_FATOL": self.prefit_fatol,
            },
        }

    def write_overrides(self, path: str | Path) -> Path:
        path = Path(path)
        path.write_text(json.dumps(self.overrides(), indent=2, sort_keys=True), encoding="utf-8")
        return path

    def with_command_line(
        self,
        *,
        sed: str | Path | None = None,
        profile: str | None = None,
        nm_runs: int | None = None,
        seed: int | None = None,
        processes: int | None = None,
        visualize: bool | None = None,
        output_directory: str | Path | None = None,
    ) -> LegacyFitConfig:
        """Apply the flags the user typed, which outrank the file.

        Changing the profile re-applies that profile's sampling shape, but only
        to fields the YAML did not set -- so ``--profile science`` on a file
        that pins ``walkers: 40`` runs 40 walkers, not 64.
        """
        changes: dict[str, Any] = {}
        if profile is not None and profile != self.profile:
            preset = PROFILE_PRESETS[profile]
            explicit = self.pinned
            changes["profile"] = profile
            for key, value in preset.items():
                if key not in explicit:
                    changes[key] = value
            if "accuracy" not in explicit:
                changes["accuracy"] = profile
                changes.update(_accuracy_fields(profile, explicit))
        if sed is not None:
            changes["sed_path"] = _sed_input_path(sed)
        if output_directory is not None:
            changes["output_directory"] = Path(output_directory).expanduser()
        if nm_runs is not None:
            changes["prefit_runs"] = int(nm_runs)
            changes["prefit_enabled"] = nm_runs > 0
        if seed is not None:
            changes["seed"] = int(seed)
        if processes is not None:
            changes["processes"] = max(1, int(processes))
        if visualize is not None:
            changes["visualization_enabled"] = bool(visualize)
        return replace(self, **changes) if changes else self

    def to_yaml(self) -> str:
        """The full configuration as an annotated YAML document.

        This is what ``--print-config`` prints: every setting with its resolved
        value, whether or not the input file mentioned it, so the output can be
        saved and edited as a starting point.
        """
        priors = self.resolved_priors
        defaults = load_legacy_priors(model=self.model)
        files = self.resolved_data_files
        sed = (
            "null  # the packaged example"
            if self.sed_path is None
            else _yaml_string(_sed_input_path(self.sed_path))
        )
        root = (
            "null  # the catalogues bundled with the package"
            if self.data_root is None
            else _yaml_string(self.data_root)
        )
        lines = [
            "# A cosmoebl legacy-fit run, in full. Every key may be deleted;",
            "# a key that is absent keeps the value shown here.",
            "#   cosmoebl legacy-fit --config this-file.yaml",
            "",
            "# Which run this is: quick proves the pipeline works end to end,",
            "# science is the real one. It sets the sampler shape and the",
            "# integration grid below, and names the output files.",
            f"model: {self.model}  # PAge: t0, H0, q0; LCDM: H0, Om0",
            f"profile: {self.profile}",
            f"background: {str(self.background).lower()}"
            "  # detach and disable the interactive window",
            "",
            "# Source identity; its observations are configured under data.sed.",
            "source:",
            f"  name: {_yaml_string(self.source_name)}",
            f"  redshift: {_yaml_number(self.redshift)}",
            f"  class: {_yaml_string(self.source_class)}  # agnpy blob label; not fitted",
            "",
            "# Input catalogues and SED. Relative paths are resolved against root.",
            "# With root: null, use bundled catalogues; data.sed is relative to the"
            " working directory.",
            "data:",
            f"  root: {root}",
            f"  sed: {sed}",
        ]
        lines += [f"  {key}: {_yaml_string(files[key])}" for key in DEFAULT_DATA_FILES]
        lines += [
            "",
            "# emcee. quick exists to prove the pipeline runs end to end; its",
            "# four production steps have no statistical meaning.",
            "sampler:",
            f"  walkers: {self.walkers}  # must exceed {2 * len(priors)}",
            f"  burn_in: {self.burn_in}",
            f"  steps: {self.steps}",
            f"  thin: {self.thin}",
            f"  seed: {self.seed}",
            f"  processes: {self.processes}  # shared by walker initialisation and MCMC",
            "",
            "# Initialisation: a SED-only Nelder-Mead fit of the nine SSC",
            "# parameters and delta_comp, then walkers initialized around it.",
            "prefit:",
            f"  enabled: {str(self.prefit_enabled).lower()}",
            f"  runs: {self.prefit_runs}  # passes; 0 skips the prefit entirely",
            f"  maxiter: {self.prefit_maxiter}",
            f"  maxfev: {self.prefit_maxfev}",
            f"  adaptive: {str(self.prefit_adaptive).lower()}",
            f"  xatol: {_yaml_number(self.prefit_xatol)}",
            f"  fatol: {_yaml_number(self.prefit_fatol)}",
            f"  walker_trials: {self.walker_trials}  # random draws for a finite start",
            "",
            "# Optional interactive adjustment of the MCMC initial centre.",
            "# `--visualize` turns it on for one run without editing anything.",
            "# It needs a display, and the run waits for the window.",
            "# parameters controls both sliders and the GUI Nelder-Mead fit.",
            "# Selecting cosmology/QSO parameters enables the full joint likelihood.",
            "# Hidden parameters retain their YAML initial values. Saved YAML is written",
            "# inside this run's output directory and can be reused with --config.",
            "visualization:",
            f"  enabled: {str(self.visualization_enabled).lower()}",
            "  parameters:",
            *[f"    - {name}" for name in self.visualization_parameters],
            f"  save_file: {_yaml_string(self.visualization_save_file)}",
            "",
            "# The gamma-gamma opacity. accuracy names an integration grid;",
            "# the three keys under it are that grid, and setting any of them",
            "# overrides the named preset. They change the answer, not just",
            "# the runtime.",
            "opacity:",
            f"  accuracy: {self.accuracy}  # quick | standard | science",
            f"  engine: {self.engine}  # packaged | legacy; same numbers to 8e-9, 27-50x apart",
            f"  redshift_step: {_yaml_number(self.redshift_step)}",
            f"  integration_points: {self.integration_points}",
            f"  mu_points: {self.mu_points}",
            f"  min_energy_tev: {_yaml_number(self.min_energy_tev)}"
            "  # below this, tau is exactly 0",
            f"  tau_scale: {_yaml_number(self.tau_scale)}",
            f"  attenuation: {str(self.attenuation).lower()}",
            f"  cache_size: {self.cache_size}",
            "  uncertainty:",
            f"    propagate: {str(self.propagate_uncertainty).lower()}",
            f"    mode: {self.uncertainty_mode}",
            f"    tau_floor: {_yaml_number(self.uncertainty_tau_floor)}",
            "",
            "sed:",
            f"  synchrotron_self_absorption: {str(self.synchrotron_self_absorption).lower()}",
            "",
            f"# The {len(priors)} fitted parameters, in the order the chain and the corner",
            "# plot use. prior is the uniform interval. Starting-point spreads",
            "# are supplied by the program unless explicitly overridden.",
            "parameters:",
        ]
        width = max(len(name) for name in LEGACY_PARAMETER_NAMES) + 1
        for name in priors.names:
            prior = priors[name]
            comment = f"  # {prior.label}" if prior.label else ""
            entry = (
                f"{{init: {_yaml_number(prior.initial)}, "
                f"prior: [{_yaml_number(prior.lower)}, {_yaml_number(prior.upper)}]"
            )
            # Omit values recovered by the loader: width-derived SSC spreads
            # and built-in spreads for the other parameters. Preserve custom
            # values so saving and reloading cannot change initialization.
            automatic = _scatter_follows_width(name, prior) or (
                name not in LEGACY_PARAMETER_NAMES[8:17]
                and prior.walker_scatter == defaults[name].walker_scatter
            )
            if not automatic:
                entry += f", scatter: {_yaml_number(prior.walker_scatter)}"
            lines.append(f"  {name + ':':<{width}} {entry}}}{comment}")
        lines += [
            "",
            "output:",
            "  # Relative to the working directory; --out overrides this for one run.",
            f"  directory: {_yaml_string(self.output_directory)}",
            f"  corner_plot: {str(self.corner_plot).lower()}",
            f"  sed_plot: {str(self.sed_plot).lower()}",
            f"  supplementary_files: {str(self.supplementary_files).lower()}",
            f"  posterior_band: {str(self.posterior_band).lower()}",
            f"  band_samples: {self.band_samples}",
            f"  energy_points_plot: {self.energy_points_plot}",
            f"  energy_points_peak: {self.energy_points_peak}",
            f"  derived_chunk_size: {self.derived_chunk_size}",
            "",
        ]
        return "\n".join(lines)


def _accuracy_fields(accuracy: str, explicit: frozenset[str]) -> dict[str, Any]:
    return {key: value for key, value in ACCURACY_PRESETS[accuracy].items() if key not in explicit}


def _require_mapping(value: Any, where: str) -> dict[str, Any]:
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ValueError(f"{where} must be a mapping, got {type(value).__name__}.")
    return value


# YAML types a bare `false` as a boolean and a quoted `"false"` as a string,
# and every non-empty string is true. Rather than reading a quoted one as
# enabled -- silently the opposite of what it says -- these refuse anything
# that is not already the right type. Same for a walker count written 64.7,
# which int() would truncate without a word.


def _as_bool(value: Any, where: str) -> bool:
    if isinstance(value, bool):
        return value
    raise ValueError(
        f"{where}: expected true or false, got {value!r}. "
        'A quoted "false" is a string, and every non-empty string is true.'
    )


def _as_int(value: Any, where: str) -> int:
    # Text is allowed here but not for booleans: "64" can only mean 64, while
    # "false" would silently mean the opposite of what it says.
    if isinstance(value, str):
        try:
            return int(value.strip())
        except ValueError:
            raise ValueError(f"{where}: expected a whole number, got {value!r}.") from None
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{where}: expected a whole number, got {value!r}.")
    return value


def _as_float(value: Any, where: str) -> float:
    # YAML 1.1 reads 1e-10 as text -- its floats need a decimal point in the
    # mantissa and a sign on the exponent -- and writing an exponent that way
    # is the natural thing to do, so parse it rather than refuse it.
    if isinstance(value, str):
        try:
            return float(value.strip())
        except ValueError:
            raise ValueError(f"{where}: expected a number, got {value!r}.") from None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{where}: expected a number, got {value!r}.")
    return float(value)


def _yaml_string(value: object) -> str:
    """Quote a string so YAML reads it back unchanged, backslashes included.

    Single-quoted YAML scalars have no escape sequences; only ``'`` doubles.
    Double quotes do, and a Windows path is mostly backslashes, so
    ``sed: "examples\\FL16Y_J0159\\..."`` is not a path but a scanner error
    ("unknown escape character 'F'"). That made every --print-config on
    Windows unreadable by --config, and with it the legacy_fit_config.yaml
    the interactive window's Save button starts from.
    """
    return "'" + str(value).replace("'", "''") + "'"


def _yaml_number(value: float) -> str:
    """Format a float so YAML 1.1 reads it back as a number.

    ``1e-10`` is text to PyYAML; ``1.0e-10`` is a float. Anything this module
    writes has to survive being read again, which is what --print-config
    promises.
    """
    text = repr(float(value))
    if "e" in text:
        mantissa, _, exponent = text.partition("e")
        if "." not in mantissa:
            mantissa += ".0"
        if not exponent.startswith(("+", "-")):
            exponent = "+" + exponent
        return f"{mantissa}e{exponent}"
    return text


def _as_str(value: Any, where: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{where}: expected text, got {value!r}.")
    return value


def _as_name_list(value: Any, where: str) -> tuple[str, ...]:
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise ValueError(f"{where}: expected a YAML list of parameter names.")
    return tuple(_canonical_parameter_name(name) for name in value)


def _validate_visualization_parameters(
    names: tuple[str, ...], where: str, *, allowed=VISUALIZATION_PARAMETER_NAMES
) -> None:
    if not names:
        raise ValueError(f"{where} must contain at least one parameter.")
    duplicates = sorted({name for name in names if names.count(name) > 1})
    if duplicates:
        raise ValueError(f"{where} contains duplicate parameter(s) {duplicates}.")
    unknown = [name for name in names if name not in allowed]
    if unknown:
        raise ValueError(
            f"{where} contains unsupported parameter(s) {unknown}; allowed values are "
            f"{list(allowed)}."
        )


def _reject_unknown(block: dict[str, Any], allowed: tuple[str, ...], where: str) -> None:
    unknown = [key for key in block if key not in allowed]
    if unknown:
        raise ValueError(
            f"{where}: unknown key(s) {unknown}. Allowed here: {list(allowed)}. "
            "A misspelled key would otherwise be silently ignored."
        )


def _derived_scatter(lower: float, upper: float) -> float:
    """The reference rule for an SSC walker scatter: 1e-4 of the prior width."""
    return max(1.0e-4 * (upper - lower), 1.0e-5)


def _scatter_follows_width(name: str, prior: Prior) -> bool:
    """Whether this scatter is still just its prior width, not a chosen value."""
    return name in LEGACY_PARAMETER_NAMES[8:17] and prior.walker_scatter == _derived_scatter(
        prior.lower, prior.upper
    )


def _override_priors(block: dict[str, Any], base: PriorSet) -> PriorSet:
    """Apply the ``parameters:`` block on top of the shipped priors.

    Every field is optional: a parameter may set only ``prior``, only ``init``,
    or only ``scatter``, and unmentioned parameters keep their shipped values.
    """
    _reject_unknown(
        block,
        tuple(base.names),
        "parameters",
    )
    updated: list[Prior] = []
    for name in base.names:
        prior = base[name]
        entry = block.get(name)
        if entry is None:
            updated.append(prior)
            continue
        entry = _require_mapping(entry, f"parameters.{name}")
        _reject_unknown(entry, ("init", "prior", "scatter", "label", "unit"), f"parameters.{name}")
        lower, upper = prior.lower, prior.upper
        if "prior" in entry:
            bounds = entry["prior"]
            if not isinstance(bounds, (list, tuple)) or len(bounds) != 2:
                raise ValueError(f"parameters.{name}.prior must be [lower, upper].")
            lower, upper = (float(value) for value in bounds)
        initial = float(entry.get("init", prior.initial))
        if not lower <= initial <= upper:
            raise ValueError(
                f"parameters.{name}: init {initial:g} is outside its prior [{lower:g}, {upper:g}]."
            )
        # An unstated scatter follows the prior width, as the reference script
        # does for the SSC block -- otherwise widening a prior would silently
        # keep walkers packed into the old ball.
        scatter = entry.get("scatter")
        if scatter is None and "prior" in entry and name in LEGACY_PARAMETER_NAMES[8:17]:
            scatter = _derived_scatter(lower, upper)
        updated.append(
            Prior(
                name=name,
                lower=lower,
                upper=upper,
                initial=initial,
                walker_scatter=float(prior.walker_scatter if scatter is None else scatter),
                section=prior.section,
                label=str(entry.get("label", prior.label)),
                unit=str(entry.get("unit", prior.unit)),
            )
        )
    return PriorSet(updated)


def _profile_defaults(profile: str) -> dict[str, Any]:
    """The sampling shape and integration grid a profile stands for."""
    if profile not in PROFILE_PRESETS:
        raise ValueError(f"profile must be one of {sorted(PROFILE_PRESETS)}, got {profile!r}.")
    accuracy = profile if profile in ACCURACY_PRESETS else "quick"
    return {
        "profile": profile,
        "accuracy": accuracy,
        **PROFILE_PRESETS[profile],
        **ACCURACY_PRESETS[accuracy],
    }


def _sed_input_path(value: str | Path, root: Path | None = None) -> Path:
    """Resolve relative SED inputs once, retaining portable Windows path strings."""
    candidate = Path(value).expanduser()
    if candidate.is_absolute() or PureWindowsPath(str(candidate)).is_absolute():
        return candidate
    return ((root or Path.cwd()) / candidate).resolve()


def load_legacy_fit_config(
    path: str | Path | None = None, *, profile: str = "quick"
) -> LegacyFitConfig:
    """Read a legacy-fit YAML file, or return the profile's defaults.

    ``path=None`` gives exactly what the driver would do on its own: the
    profile presets and the shipped priors, with ``from_file`` False so no
    override document is written.
    """
    if path is None:
        return LegacyFitConfig(**_profile_defaults(profile))

    import yaml

    path = Path(path).expanduser()
    if not path.exists():
        raise FileNotFoundError(f"legacy-fit configuration not found: {path}")
    document = yaml.safe_load(path.read_text(encoding="utf-8"))
    if document is None:
        document = {}
    if not isinstance(document, dict):
        raise ValueError(f"{path.name}: expected a mapping of sections at the top level.")
    _reject_unknown(document, _SECTIONS, path.name)

    # The file's own profile selects the presets, so a configuration written by
    # --print-config reads back as the run it described. Without this, saving a
    # science configuration and running it again produced science sampling
    # under a quick label: QUICK_TEST=1 and output files named _quick_.
    if "profile" in document:
        profile = _as_str(document["profile"], "profile")
        if profile not in PROFILE_PRESETS:
            raise ValueError(f"profile must be one of {sorted(PROFILE_PRESETS)}, got {profile!r}.")
    defaults = _profile_defaults(profile)

    source = _require_mapping(document.get("source"), "source")
    _reject_unknown(source, ("name", "redshift", "class", "sed"), "source")
    data = _require_mapping(document.get("data"), "data")
    _reject_unknown(data, ("root", "sed", *DEFAULT_DATA_FILES), "data")
    if "sed" in data and "sed" in source:
        raise ValueError("Set SED observations in data.sed only; remove the old source.sed key.")
    sampler = _require_mapping(document.get("sampler"), "sampler")
    _reject_unknown(
        sampler, ("walkers", "burn_in", "steps", "thin", "seed", "processes"), "sampler"
    )
    prefit = _require_mapping(document.get("prefit"), "prefit")
    _reject_unknown(
        prefit,
        ("enabled", "runs", "maxiter", "maxfev", "adaptive", "xatol", "fatol", "walker_trials"),
        "prefit",
    )
    visualization = _require_mapping(document.get("visualization"), "visualization")
    # Older YAML may contain a second list; it no longer controls the fit.
    # New and saved configurations emit only visualization.parameters.
    _reject_unknown(
        visualization,
        ("enabled", "parameters", "nelder_mead_parameters", "save_file"),
        "visualization",
    )
    opacity = _require_mapping(document.get("opacity"), "opacity")
    _reject_unknown(
        opacity,
        (
            "accuracy",
            "engine",
            "redshift_step",
            "integration_points",
            "mu_points",
            "min_energy_tev",
            "tau_scale",
            "attenuation",
            "cache_size",
            "uncertainty",
        ),
        "opacity",
    )
    uncertainty = _require_mapping(opacity.get("uncertainty"), "opacity.uncertainty")
    _reject_unknown(uncertainty, ("propagate", "mode", "tau_floor"), "opacity.uncertainty")
    sed = _require_mapping(document.get("sed"), "sed")
    _reject_unknown(sed, ("synchrotron_self_absorption",), "sed")
    output = _require_mapping(document.get("output"), "output")
    _reject_unknown(
        output,
        (
            "directory",
            "corner_plot",
            "sed_plot",
            "supplementary_files",
            "posterior_band",
            "band_samples",
            "energy_points_plot",
            "energy_points_peak",
            "derived_chunk_size",
        ),
        "output",
    )

    # An accuracy named without its grid takes that preset's grid; a grid key
    # stated alongside it wins, which is how a run gets a custom integration.
    if "accuracy" in opacity:
        named = str(opacity["accuracy"])
        if named not in ACCURACY_PRESETS:
            raise ValueError(
                f"opacity.accuracy must be one of {sorted(ACCURACY_PRESETS)}, got {named!r}."
            )
        defaults["accuracy"] = named
        defaults.update(ACCURACY_PRESETS[named])

    values: dict[str, Any] = dict(defaults)
    requested_model = _as_str(document.get("model", "PAge"), "model")
    model = {"page": "PAge", "lcdm": "LCDM", "λcdm": "LCDM"}.get(requested_model.lower())
    if model is None:
        raise ValueError("model must be PAge or LCDM (ΛCDM).")
    values["model"] = model
    values["background"] = _as_bool(document.get("background", False), "background")
    root = data.get("root")
    data_root = Path(_as_str(root, "data.root")).expanduser() if root is not None else None
    sed_value = data.get("sed") if "sed" in data else source.get("sed")
    sed_key = "data.sed" if "sed" in data else "source.sed"
    values.update(
        {
            "source_name": _as_str(source.get("name", "FL16Y J0159.5+1046"), "source.name"),
            "redshift": _as_float(source.get("redshift", 1.6772), "source.redshift"),
            "source_class": _as_str(source.get("class", "BL Lac"), "source.class"),
            "sed_path": (
                _sed_input_path(_as_str(sed_value, sed_key), data_root if "sed" in data else None)
                if sed_value is not None
                else None
            ),
            "data_root": data_root,
            "output_directory": Path(
                _as_str(output.get("directory", "legacy_fit_output"), "output.directory")
            ).expanduser(),
            "data_files": {
                key: _as_str(data.get(key, default), f"data.{key}")
                for key, default in DEFAULT_DATA_FILES.items()
            },
            "from_file": True,
        }
    )
    _assign(
        values,
        sampler,
        {
            "walkers": ("walkers", _as_int),
            "burn_in": ("burn_in", _as_int),
            "steps": ("steps", _as_int),
            "thin": ("thin", _as_int),
            "seed": ("seed", _as_int),
            "processes": ("processes", _as_int),
        },
        "sampler",
    )
    _assign(
        values,
        prefit,
        {
            "enabled": ("prefit_enabled", _as_bool),
            "runs": ("prefit_runs", _as_int),
            "maxiter": ("prefit_maxiter", _as_int),
            "maxfev": ("prefit_maxfev", _as_int),
            "adaptive": ("prefit_adaptive", _as_bool),
            "xatol": ("prefit_xatol", _as_float),
            "fatol": ("prefit_fatol", _as_float),
            "walker_trials": ("walker_trials", _as_int),
        },
        "prefit",
    )
    _assign(
        values,
        visualization,
        {
            "enabled": ("visualization_enabled", _as_bool),
            "parameters": ("visualization_parameters", _as_name_list),
            "save_file": ("visualization_save_file", _as_str),
        },
        "visualization",
    )
    _assign(
        values,
        opacity,
        {
            "engine": ("engine", _as_str),
            "redshift_step": ("redshift_step", _as_float),
            "integration_points": ("integration_points", _as_int),
            "mu_points": ("mu_points", _as_int),
            "min_energy_tev": ("min_energy_tev", _as_float),
            "tau_scale": ("tau_scale", _as_float),
            "attenuation": ("attenuation", _as_bool),
            "cache_size": ("cache_size", _as_int),
        },
        "opacity",
    )
    _assign(
        values,
        uncertainty,
        {
            "propagate": ("propagate_uncertainty", _as_bool),
            "mode": ("uncertainty_mode", _as_str),
            "tau_floor": ("uncertainty_tau_floor", _as_float),
        },
        "opacity.uncertainty",
    )
    _assign(
        values,
        sed,
        {
            "synchrotron_self_absorption": ("synchrotron_self_absorption", _as_bool),
        },
        "sed",
    )
    _assign(
        values,
        output,
        {
            "corner_plot": ("corner_plot", _as_bool),
            "sed_plot": ("sed_plot", _as_bool),
            "supplementary_files": ("supplementary_files", _as_bool),
            "posterior_band": ("posterior_band", _as_bool),
            "band_samples": ("band_samples", _as_int),
            "energy_points_plot": ("energy_points_plot", _as_int),
            "energy_points_peak": ("energy_points_peak", _as_int),
            "derived_chunk_size": ("derived_chunk_size", _as_int),
        },
        "output",
    )

    parameters = _canonical_parameter_mapping(
        _require_mapping(document.get("parameters"), "parameters")
    )
    # Optional model-specific blocks let a full template switch with one key.
    # The resolved YAML still writes only the active coordinates in parameters.
    cosmology = _require_mapping(document.get("cosmology"), "cosmology")
    _reject_unknown(cosmology, ("PAge", "LCDM"), "cosmology")
    selected = {}
    for choice, block in cosmology.items():
        block = _require_mapping(block, f"cosmology.{choice}")
        names = ("t0", "H0", "q0") if choice == "PAge" else ("H0", "Om0")
        _reject_unknown(block, names, f"cosmology.{choice}")
        # Validate inactive blocks too: a typo must never become a silent no-op.
        _override_priors(block, load_legacy_priors(model=choice))
        if choice == model:
            selected = block
    duplicates = set(selected) & set(parameters)
    if duplicates:
        raise ValueError(f"Cosmology parameters specified twice: {sorted(duplicates)}.")
    parameters = {**selected, **parameters}
    if parameters:
        values["priors"] = _override_priors(parameters, load_legacy_priors(model=model))
    if "visualization_parameters" in values:
        cosmology_names = ("t0", "H0", "q0") if model == "PAge" else ("H0", "Om0")
        values["visualization_parameters"] = tuple(
            coordinate
            for name in values["visualization_parameters"]
            for coordinate in (cosmology_names if name == "cosmology" else (name,))
        )

    # Remember which fields the file pinned, so a later --profile does not
    # quietly replace them with that profile's preset.
    values["pinned"] = frozenset(
        target
        for block, names in (
            (sampler, {"walkers", "burn_in", "steps", "thin"}),
            (output, {"band_samples", "energy_points_plot", "energy_points_peak"}),
            (prefit, {"walker_trials"}),
            (opacity, {"accuracy", "redshift_step", "integration_points", "mu_points"}),
        )
        for target in names
        if target in block
    )
    return LegacyFitConfig(**values)


def _assign(
    values: dict[str, Any], block: dict[str, Any], mapping: dict[str, tuple[str, Any]], where: str
) -> None:
    for key, (target, caster) in mapping.items():
        if key in block:
            values[target] = caster(block[key], f"{where}.{key}")
