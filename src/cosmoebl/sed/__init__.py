"""One-zone synchrotron + SSC forward modelling of blazar SEDs with agnpy (the ``sed`` extra).

The only subpackage that imports ``agnpy`` and ``astropy``. Install with the
``sed`` extra.
"""

from cosmoebl.sed.derived import JetEnergetics, jet_energetics
from cosmoebl.sed.electron import LogParabolicPowerLaw
from cosmoebl.sed.model import (
    SSC_PARAMETER_NAMES,
    AstropyCosmologyAdapter,
    SscParameters,
    apply_attenuation,
    build_blob,
    intrinsic_sed,
)

__all__ = [
    "SSC_PARAMETER_NAMES",
    "AstropyCosmologyAdapter",
    "JetEnergetics",
    "LogParabolicPowerLaw",
    "SscParameters",
    "apply_attenuation",
    "build_blob",
    "intrinsic_sed",
    "jet_energetics",
]
