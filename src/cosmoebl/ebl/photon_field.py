"""Turning an EBL intensity into the target photon field for pair production.

The EBL is measured as a specific intensity; a reaction rate needs a number
density. Changing the integration variable from photon energy to wavelength,

    n(epsilon) d epsilon = [4 pi / (h c^2)] [lambda I_lambda] d lambda

so ``dn/dlambda`` is just a constant times ``lambda I_lambda``.

The one step that is easy to drop is the ``(1 + z)^3``. The EBL produced by
`cosmoebl.ebl.spectrum` follows the comoving normalisation of the
published S21 grid, but ``gamma gamma -> e+ e-`` happens against the *proper*
density at the redshift where the interaction occurs. Without that factor the
opacity comes out low by up to two orders of magnitude at the redshifts this
package cares about.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

from cosmoebl.constants import C_M_S, PLANCK_J_S

__all__ = ["PHOTON_DENSITY_CONVERSION", "proper_spectral_photon_density"]

PHOTON_DENSITY_CONVERSION: float = 4.0 * np.pi / (PLANCK_J_S * C_M_S**2)
"""4 pi / (h c^2), in m^-4 per (W m^-2 sr^-1).

Multiplying an intensity in W m^-2 sr^-1 by this gives dn/dlambda in m^-3 per m.
"""

#: nW -> W.
_NANO = 1.0e-9


def proper_spectral_photon_density(
    lambda_i_lambda_nw: ArrayLike, redshift: ArrayLike
) -> NDArray[np.float64]:
    """Return ``dn/dlambda`` in m^-3 m^-1 at the given redshift.

    Parameters
    ----------
    lambda_i_lambda_nw
        Comoving-normalised ``lambda I_lambda`` in nW m^-2 sr^-1, as produced
        by `cosmoebl.ebl.spectrum.ebl_intensity`. Wavelengths the
        published table cannot constrain arrive as NaN; they are treated as
        zero, which contributes nothing to the integral, rather than being
        extrapolated.
    redshift
        Where the interaction happens. Broadcasts against the intensity.
    """
    intensity = np.asarray(lambda_i_lambda_nw, dtype=float)
    redshift = np.asarray(redshift, dtype=float)

    intensity = np.maximum(np.nan_to_num(intensity, nan=0.0, posinf=0.0, neginf=0.0), 0.0)
    return PHOTON_DENSITY_CONVERSION * intensity * _NANO * (1.0 + redshift) ** 3
