"""The luminosity density -> EBL -> photon field -> opacity chain.

Depends on `cosmoebl.cosmology` and nothing heavier than numpy/scipy, so
the engine stays installable and citable on its own.

"""

from cosmoebl.ebl.emulator import OpacityEmulator, PageBounds
from cosmoebl.ebl.luminosity_density import (
    S21_BIN_CENTERS,
    S21_BIN_EDGES,
    RescaledLuminosityDensity,
    redshift_hat_basis,
    rescale_to_cosmology,
    rescaling_factors,
)
from cosmoebl.ebl.opacity import (
    ACCURACY_PROFILES,
    OpacityGrid,
    build_redshift_grid,
    optical_depth,
    optical_depth_from_ebl,
    pair_production_cross_section,
)
from cosmoebl.ebl.photon_field import proper_spectral_photon_density
from cosmoebl.ebl.spectrum import (
    ebl_intensity,
    ebl_intensity_fields,
    wavelength_support_limits,
)
from cosmoebl.ebl.uncertainty import (
    OpacityWithUncertainty,
    optical_depth_with_uncertainty,
    repair_sigma_table,
    uncertainty_response_fields,
)

__all__ = [
    "ACCURACY_PROFILES",
    "S21_BIN_CENTERS",
    "S21_BIN_EDGES",
    "OpacityEmulator",
    "OpacityGrid",
    "OpacityWithUncertainty",
    "PageBounds",
    "RescaledLuminosityDensity",
    "build_redshift_grid",
    "ebl_intensity",
    "ebl_intensity_fields",
    "optical_depth",
    "optical_depth_from_ebl",
    "optical_depth_with_uncertainty",
    "pair_production_cross_section",
    "proper_spectral_photon_density",
    "redshift_hat_basis",
    "repair_sigma_table",
    "rescale_to_cosmology",
    "rescaling_factors",
    "uncertainty_response_fields",
    "wavelength_support_limits",
]
