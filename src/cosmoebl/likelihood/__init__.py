"""Composable per-dataset likelihoods (SED, H(z), supernovae, quasars) joined by `JointLikelihood`.

One class per dataset, combined by `JointLikelihood`. Keeping them
separate is what makes ablations ("drop the quasars", "swap the EBL model",
"use LCDM instead of PAge") a matter of configuration rather than editing.

The SED term additionally needs an opacity source -- either the exact chain or
the emulator -- so that "how much does the emulator cost us?" is a measurement
rather than an argument.
"""

from cosmoebl.likelihood.base import JointLikelihood, Likelihood, LogLikelihood
from cosmoebl.likelihood.hz import HubbleData, HubbleLikelihood, load_hubble_data
from cosmoebl.likelihood.qso import QuasarData, QuasarLikelihood, load_quasar_data
from cosmoebl.likelihood.sed import (
    EmulatedOpacity,
    ExactOpacity,
    OpacitySource,
    SedData,
    SedLikelihood,
    load_sed,
)
from cosmoebl.likelihood.sed_quality import SedQuality
from cosmoebl.likelihood.sn import (
    SupernovaData,
    SupernovaLikelihood,
    load_supernova_data,
)

__all__ = [
    "EmulatedOpacity",
    "ExactOpacity",
    "HubbleData",
    "HubbleLikelihood",
    "JointLikelihood",
    "Likelihood",
    "LogLikelihood",
    "OpacitySource",
    "QuasarData",
    "QuasarLikelihood",
    "SedData",
    "SedLikelihood",
    "SedQuality",
    "SupernovaData",
    "SupernovaLikelihood",
    "load_hubble_data",
    "load_quasar_data",
    "load_sed",
    "load_supernova_data",
]
