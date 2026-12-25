"""Physical constants and unit conversions, defined once.

The legacy scripts carried two independent sets of these -- one per file --
which is how the two PAge implementations ended up with slightly different
values for the same conversion (see `cosmoebl.cosmology.page`). Everything
in the package takes them from here.

Values are CODATA 2018 / SI-exact where such a definition exists, and the IAU
2015 definition for the parsec.
"""

from __future__ import annotations

import math

__all__ = [
    "C_CM_S",
    "C_KM_S",
    "C_M_S",
    "ELECTRON_MASS_KG",
    "ELECTRON_REST_ENERGY_ERG",
    "ELECTRON_REST_ENERGY_J",
    "ERG_CM2_S_TO_NW_M2",
    "GYR_PER_INVERSE_H0",
    "JOULE_TO_ERG",
    "MPC_CM",
    "MPC_KM",
    "MPC_M",
    "PLANCK_J_S",
    "PROTON_MASS_KG",
    "PROTON_REST_ENERGY_ERG",
    "PROTON_REST_ENERGY_J",
    "S21_FIDUCIAL_H0",
    "S21_FIDUCIAL_OMEGA_M",
    "SECONDS_PER_GYR",
    "TEV_TO_J",
    "THOMSON_CROSS_SECTION_M2",
]

# --- exact by definition -----------------------------------------------------
C_M_S: float = 2.99792458e8
"""Speed of light in vacuum, m/s (exact by definition)."""
C_KM_S: float = C_M_S / 1.0e3
"""Speed of light in vacuum, km/s."""
C_CM_S: float = C_M_S * 1.0e2
"""Speed of light in vacuum, cm/s."""

MPC_M: float = 3.0856775814913673e22
"""Megaparsec in metres, from the IAU 2015 definition of the astronomical unit."""
MPC_CM: float = MPC_M * 1.0e2
"""Megaparsec in centimetres."""
MPC_KM: float = MPC_M / 1.0e3
"""Megaparsec in kilometres."""

SECONDS_PER_GYR: float = 1.0e9 * 365.25 * 24.0 * 3600.0
"""Seconds in a Gyr of Julian years, which is what "cosmic age in Gyr" means throughout."""

# The legacy visualisation script hard-coded 977.792 for this. The exact
# value is 977.7922216807891, a 0.23 ppm difference that propagates to
# 3.3e-7 in D_L -- harmless in itself, but it meant the SED branch and the
# EBL branch were running marginally different cosmologies. Deriving it
# removes the possibility.
GYR_PER_INVERSE_H0: float = MPC_KM / SECONDS_PER_GYR
"""Divide H0 in km/s/Mpc by this to get Gyr^-1; derived from the exact constants above."""

# --- CODATA 2018 -------------------------------------------------------------
PLANCK_J_S: float = 6.62607015e-34
"""Planck constant, J s."""
ELECTRON_MASS_KG: float = 9.1093837015e-31
"""Electron mass, kg."""
PROTON_MASS_KG: float = 1.67262192369e-27
"""Proton mass, kg."""
ELECTRON_REST_ENERGY_J: float = ELECTRON_MASS_KG * C_M_S**2
"""Electron rest energy, J (`ELECTRON_MASS_KG` times c squared)."""
PROTON_REST_ENERGY_J: float = PROTON_MASS_KG * C_M_S**2
"""Proton rest energy, J (`PROTON_MASS_KG` times c squared)."""
THOMSON_CROSS_SECTION_M2: float = 6.6524587321e-29
"""Thomson scattering cross section, m^2."""

JOULE_TO_ERG: float = 1.0e7
"""Erg per joule.

Jet energetics are conventionally quoted in cgs, so the rest energies are
needed in erg as well.
"""
ELECTRON_REST_ENERGY_ERG: float = ELECTRON_REST_ENERGY_J * JOULE_TO_ERG
"""Electron rest energy, erg."""
PROTON_REST_ENERGY_ERG: float = PROTON_REST_ENERGY_J * JOULE_TO_ERG
"""Proton rest energy, erg."""

TEV_TO_J: float = 1.0e12 * 1.602176634e-19
"""Joules per TeV."""

ERG_CM2_S_TO_NW_M2: float = 1.0e6
"""Multiply erg cm^-2 s^-1 sr^-1 by this to get nW m^-2 sr^-1.

nW m^-2 sr^-1 is the unit S21 publishes EBL intensity in.
"""

# --- the cosmology S21 assumed ----------------------------------------------
S21_FIDUCIAL_H0: float = 70.0
"""Hubble constant, km/s/Mpc, of the cosmology S21 assumed.

Needed to undo their geometry before imposing another one; not a default for
anything else.
"""
S21_FIDUCIAL_OMEGA_M: float = 0.3
"""Matter density parameter of the cosmology S21 assumed.

Needed to undo their geometry before imposing another one; not a default for
anything else.
"""

assert math.isclose(GYR_PER_INVERSE_H0, 977.7922216807891, rel_tol=1e-15)
