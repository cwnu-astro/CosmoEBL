"""Accumulating the luminosity density into an evolving EBL.

An observer at ``z_obs`` sees, at wavelength ``lambda``, everything radiated at
``lambda (1 + z_obs) / (1 + z)`` by galaxies at every higher redshift:

    lambda I_lambda(lambda, z_obs)
        = c^2 / (4 pi lambda)
          integral_{z_obs}^{z_max} j_nu(lambda (1+z_obs)/(1+z), z) |dt/dz| dz

The cosmology enters twice: once through ``j_nu``, which was already rescaled
(`cosmoebl.ebl.luminosity_density`), and once here through ``|dt/dz|``,
which sets how much time each redshift interval contributes.

Where the table runs out
------------------------
Blueshifting the emitted wavelength walks off the short-wavelength end of the
published table. Integrating past that point across a ``fill_value=0``
boundary manufactures a triangular contribution out of nothing, so each
wavelength is integrated only as far as its own support reaches, with that
exact endpoint included as an integration node. Wavelengths with no
finite-width supported interval return NaN rather than a number that looks
usable.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.integrate import trapezoid
from scipy.interpolate import RegularGridInterpolator

from cosmoebl.constants import C_CM_S, ERG_CM2_S_TO_NW_M2, MPC_CM
from cosmoebl.cosmology import Cosmology
from cosmoebl.ebl.luminosity_density import RescaledLuminosityDensity

__all__ = [
    "DEFAULT_N_INTEGRATION",
    "ebl_intensity",
    "ebl_intensity_fields",
    "wavelength_support_limits",
]

DEFAULT_N_INTEGRATION = 1600
"""Nodes spanning the full z_obs..z_max interval.

Shorter intervals get proportionally fewer, so node density is uniform rather
than the count.
"""

# Relative slack when deciding whether a wavelength has complete coverage.
_COVERAGE_RTOL = 1.0e-12


def wavelength_support_limits(
    wavelength_um: ArrayLike, z_observer: float, z_max: float
) -> tuple[NDArray[np.float64], NDArray[np.bool_], float]:
    """How far up in redshift each observed wavelength is supported.

    Returns the per-wavelength maximum source redshift, a mask marking
    wavelengths covered over the whole ``z_observer..z_max`` interval, and the
    wavelength above which that full coverage begins.
    """
    wavelength_um = np.asarray(wavelength_um, dtype=float)
    if np.any(~np.isfinite(wavelength_um)) or np.any(wavelength_um <= 0.0):
        raise ValueError("wavelength_um must contain finite positive values.")

    lambda_min = float(np.min(wavelength_um))
    supported = np.minimum(
        wavelength_um * (1.0 + z_observer) / lambda_min - 1.0,
        z_max,
    )
    threshold = lambda_min * (1.0 + z_max) / (1.0 + z_observer)
    return supported, wavelength_um >= threshold * (1.0 - _COVERAGE_RTOL), threshold


def ebl_intensity(
    luminosity_density: RescaledLuminosityDensity,
    output_redshifts: ArrayLike,
    *,
    cosmology: Cosmology | None = None,
    n_integration: int = DEFAULT_N_INTEGRATION,
    z_max: float | None = None,
) -> NDArray[np.float64]:
    """Return ``lambda I_lambda`` in nW m^-2 sr^-1, shaped ``(n_output, n_lambda)``.

    ``cosmology`` defaults to the one the luminosity density was rescaled to,
    which is the only self-consistent choice; it is overridable only so the
    two halves can be varied independently in tests.

    NaN marks a wavelength the published table cannot constrain at that
    observer redshift.
    """
    cosmology = luminosity_density.cosmology if cosmology is None else cosmology
    stacked = ebl_intensity_fields(
        luminosity_density.wavelength_um,
        luminosity_density.redshift,
        luminosity_density.central[None, :, :],
        output_redshifts,
        cosmology,
        n_integration=n_integration,
        z_max=z_max,
    )
    return stacked[0]


def ebl_intensity_fields(
    wavelength_um: ArrayLike,
    redshift: ArrayLike,
    j_fields: ArrayLike,
    output_redshifts: ArrayLike,
    cosmology: Cosmology,
    *,
    n_integration: int = DEFAULT_N_INTEGRATION,
    z_max: float | None = None,
) -> NDArray[np.float64]:
    """Integrate several luminosity-density fields at once.

    ``j_fields`` is shaped ``[field, wavelength, redshift]``; the result is
    ``[field, output redshift, wavelength]``.

    The fields share the integration paths and differ only in the values being
    interpolated, so ``RegularGridInterpolator`` carries them all through one
    pass as vector-valued data. That is what makes propagating the 15 S21
    uncertainty responses cost about as much as the central curve alone,
    rather than sixteen times as much.
    """
    wavelength_um = np.asarray(wavelength_um, dtype=float)
    redshift_grid = np.asarray(redshift, dtype=float)
    j_values = np.asarray(j_fields, dtype=float)
    output_redshifts = np.atleast_1d(np.asarray(output_redshifts, dtype=float))

    if j_values.ndim != 3:
        raise ValueError(f"j_fields must be 3-dimensional, got shape {j_values.shape}.")
    n_fields = j_values.shape[0]
    if j_values.shape[1:] != (wavelength_um.size, redshift_grid.size):
        raise ValueError(
            f"j_fields has shape {j_values.shape}, expected "
            f"{(n_fields, wavelength_um.size, redshift_grid.size)}."
        )
    if n_integration < 2:
        raise ValueError("n_integration must be at least 2.")
    if np.any(np.diff(wavelength_um) <= 0.0):
        raise ValueError("wavelength_um must be strictly increasing.")
    if np.any(np.diff(redshift_grid) <= 0.0):
        raise ValueError("redshift must be strictly increasing.")

    table_z_max = float(redshift_grid[-1]) if z_max is None else float(z_max)
    if table_z_max > redshift_grid[-1]:
        raise ValueError(
            f"z_max={table_z_max:g} exceeds the table's own limit of {redshift_grid[-1]:g}."
        )
    if np.any(output_redshifts < redshift_grid[0]) or np.any(output_redshifts > table_z_max):
        raise ValueError(
            "An output redshift lies outside the table's range, "
            f"[{redshift_grid[0]:g}, {table_z_max:g}]: the request spans "
            f"{output_redshifts.min():g} to {output_redshifts.max():g}."
        )

    # Interpolate in log wavelength: the table is log-spaced and j_nu spans
    # orders of magnitude across it. Values carry a trailing field axis, so one
    # call evaluates every field at every path point.
    interpolator = RegularGridInterpolator(
        (redshift_grid, np.log(wavelength_um)),
        np.transpose(j_values, (2, 1, 0)),
        method="linear",
        bounds_error=True,
    )

    # c^2 / (4 pi lambda), with j_nu converted from per Mpc^3 to per cm^3 and
    # the result from erg cm^-2 s^-1 sr^-1 to nW m^-2 sr^-1.
    lambda_cm = wavelength_um * 1.0e-4
    prefactor = C_CM_S**2 / (4.0 * np.pi * lambda_cm) / MPC_CM**3 * ERG_CM2_S_TO_NW_M2

    lambda_min, lambda_max = float(wavelength_um[0]), float(wavelength_um[-1])
    result = np.full((n_fields, output_redshifts.size, wavelength_um.size), np.nan, dtype=float)

    for i_out, z_observer in enumerate(output_redshifts):
        z_observer = float(z_observer)
        if z_observer >= table_z_max:
            # Nothing has had time to accumulate; this is why the published
            # curve is exactly zero in its top redshift columns.
            result[:, i_out, :] = 0.0
            continue

        supported, _, _ = wavelength_support_limits(wavelength_um, z_observer, table_z_max)
        full_interval = table_z_max - z_observer

        for i_lambda, lambda_obs in enumerate(wavelength_um):
            z_upper = float(supported[i_lambda])
            # At lambda_obs = lambda_min only the single point z = z_obs is
            # supported, and a point has no integration measure.
            if z_upper <= z_observer + 1.0e-14:
                continue

            n_local = max(2, int(np.ceil(n_integration * (z_upper - z_observer) / full_interval)))
            z_path = np.unique(
                np.concatenate(
                    [
                        np.linspace(z_observer, z_upper, n_local),
                        redshift_grid[(redshift_grid >= z_observer) & (redshift_grid <= z_upper)],
                        np.array([z_observer, z_upper], dtype=float),
                    ]
                )
            )

            emitted = np.clip(
                lambda_obs * (1.0 + z_observer) / (1.0 + z_path), lambda_min, lambda_max
            )
            # (n_path, n_fields)
            j_path = interpolator(np.column_stack([z_path, np.log(emitted)]))
            integrand = j_path * cosmology.abs_dt_dz(z_path)[:, None]
            result[:, i_out, i_lambda] = prefactor[i_lambda] * trapezoid(
                integrand, x=z_path, axis=0
            )

    return result
