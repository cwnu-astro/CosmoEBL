"""Compatibility layer for the frozen 18-parameter FL16Y reference analysis."""

from cosmoebl.legacy_compat.config import (
    ACCURACY_PRESETS,
    PROFILE_PRESETS,
    LegacyFitConfig,
    load_legacy_fit_config,
)
from cosmoebl.legacy_compat.parameters import (
    LEGACY_BACKGROUND_NAMES,
    LEGACY_PARAMETER_NAMES,
    LEGACY_PRIOR_FILE,
    LEGACY_SED_NAMES,
    gamma_order_is_valid,
    in_legacy_prior,
    initialise_walkers_joint,
    load_legacy_priors,
    repair_joint_theta,
)
from cosmoebl.legacy_compat.prefit import (
    LegacyPrefitResult,
    NelderMeadSettings,
    nelder_mead_prefit,
)
from cosmoebl.legacy_compat.runner import (
    FL16Y_REDSHIFT,
    FL16Y_SOURCE,
    LegacyFitArtifacts,
    legacy_output_manifest,
    run_fl16y_legacy_fit,
)
from cosmoebl.legacy_compat.visualization import save_visual_initial_parameters

__all__ = [
    "ACCURACY_PRESETS",
    "FL16Y_REDSHIFT",
    "FL16Y_SOURCE",
    "LEGACY_BACKGROUND_NAMES",
    "LEGACY_PARAMETER_NAMES",
    "LEGACY_PRIOR_FILE",
    "LEGACY_SED_NAMES",
    "PROFILE_PRESETS",
    "LegacyFitArtifacts",
    "LegacyFitConfig",
    "LegacyPrefitResult",
    "NelderMeadSettings",
    "gamma_order_is_valid",
    "in_legacy_prior",
    "initialise_walkers_joint",
    "legacy_output_manifest",
    "load_legacy_fit_config",
    "load_legacy_priors",
    "nelder_mead_prefit",
    "repair_joint_theta",
    "run_fl16y_legacy_fit",
    "save_visual_initial_parameters",
]
