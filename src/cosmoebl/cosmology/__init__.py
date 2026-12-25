"""PAge expansion history and the common cosmology interface.

`PageCosmology` provides the expansion rate, cosmological distances, comoving
volumes and cosmic time factors used by the PAge + SED + EBL analysis.
Downstream modules access these quantities through the `Cosmology` protocol.
"""

from cosmoebl.cosmology.base import Cosmology, FlatCosmology
from cosmoebl.cosmology.lcdm import FlatLambdaCDM, s21_fiducial
from cosmoebl.cosmology.page import PageCosmology

__all__ = [
    "Cosmology",
    "FlatCosmology",
    "FlatLambdaCDM",
    "PageCosmology",
    "s21_fiducial",
]
