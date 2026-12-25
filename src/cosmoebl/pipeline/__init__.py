"""Run orchestration: one source end to end, a whole catalogue, and the command line."""

from cosmoebl.pipeline.batch import (
    BatchEntry,
    BatchOutcome,
    BatchSummary,
    fit_catalogue,
    load_catalogue,
)
from cosmoebl.pipeline.sed_prepare import SedPreparationResult, prepare_sed
from cosmoebl.pipeline.single import (
    FitConfiguration,
    FitResult,
    fit_source,
    load_configuration,
)

__all__ = [
    "BatchEntry",
    "BatchOutcome",
    "BatchSummary",
    "FitConfiguration",
    "FitResult",
    "SedPreparationResult",
    "fit_catalogue",
    "fit_source",
    "load_catalogue",
    "load_configuration",
    "prepare_sed",
]
