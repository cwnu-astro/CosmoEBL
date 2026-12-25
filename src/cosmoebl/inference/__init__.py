"""Priors, prefit, emcee sampling and the convergence gate (the ``fit`` extra).

The only subpackage that imports ``emcee``. Install with the ``fit`` extra --
though `cosmoebl.inference.convergence` deliberately does not, so a chain
can be checked without one.
"""

from cosmoebl.inference.convergence import (
    ConvergenceError,
    ConvergenceReport,
    ParameterDiagnostics,
    diagnose,
    integrated_autocorr_time,
    split_rhat,
)
from cosmoebl.inference.priors import Prior, PriorSet, load_priors
from cosmoebl.inference.sampler import (
    SAMPLING_PROFILES,
    PosteriorSampler,
    PosteriorSamples,
    SamplingProfile,
    page_cosmology,
)

__all__ = [
    "SAMPLING_PROFILES",
    "ConvergenceError",
    "ConvergenceReport",
    "ParameterDiagnostics",
    "PosteriorSampler",
    "PosteriorSamples",
    "Prior",
    "PriorSet",
    "SamplingProfile",
    "diagnose",
    "integrated_autocorr_time",
    "load_priors",
    "page_cosmology",
    "split_rhat",
]
