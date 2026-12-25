"""Energy densities and jet powers implied by a fitted emission region.

These are what an SED fit is usually for. The spectral parameters themselves
are hard to compare between sources; the energetics are not.

    U_B = B^2 / (8 pi)
    U_e = m_e c^2 integral gamma n_e(gamma) dgamma
    n_e = integral n_e(gamma) dgamma
    U_p = m_p c^2 n_e * (protons per electron)
    P_i = pi R_b^2 Gamma^2 beta c U_i

with ``Gamma = delta_D`` and ``R_b`` taken straight from the fitted parameter,
matching `cosmoebl.sed.model.build_blob`.

Two things are worth saying out loud rather than leaving in the algebra.

The proton term is an assumption, not a measurement. A leptonic SED constrains
electrons; the protons are invisible to it. One cold proton per radiating
electron is the usual convention and is what ``protons_per_electron`` defaults
to, but it frequently dominates ``P_jet``, so a jet power quoted from a
leptonic fit is a statement about that assumption as much as about the source.
It is a named argument here so that it can be varied rather than buried.

The electron density comes from the distribution object itself. The original
code carried a second, independent implementation of the same log-parabolic
form for this calculation, which is exactly the kind of duplicate that drifts
without anything failing.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.integrate import trapezoid

from cosmoebl.constants import (
    C_CM_S,
    ELECTRON_REST_ENERGY_ERG,
    PROTON_REST_ENERGY_ERG,
)
from cosmoebl.sed.electron import LogParabolicPowerLaw
from cosmoebl.sed.model import SscParameters

__all__ = ["DEFAULT_N_INTEGRATION", "JetEnergetics", "jet_energetics"]

DEFAULT_N_INTEGRATION = 1500
"""Logarithmic nodes across the electron Lorentz-factor range.

Trapezoid on a log grid converges as 1/n^2. Against a 2e6-node reference at
the SSC initial values in `configs/priors.yaml`:

    n =    400   U_e 3.6e-04   n_e 8.1e-04   P_jet 7.8e-04
    n =   1500   U_e 2.5e-05   n_e 5.7e-05   P_jet 5.5e-05
    n =  20000   U_e 1.4e-07   n_e 3.2e-07   P_jet 3.1e-07

1500 is the value the research code used; at 6e-5 it is orders of magnitude
below the parameter uncertainties these numbers carry, so it is kept.
"""


@dataclass(frozen=True)
class JetEnergetics:
    """Energy densities in erg cm^-3 and one-sided jet powers in erg s^-1."""

    magnetic_energy_density: float
    electron_energy_density: float
    proton_energy_density: float
    electron_number_density: float
    equipartition_ratio: float
    magnetic_power: float
    electron_power: float
    proton_power: float
    total_power: float

    #: Column names the original pipeline wrote, kept so downstream tables and
    #: any existing plotting scripts line up without a translation layer.
    LEGACY_KEYS = (
        ("U_B", "magnetic_energy_density"),
        ("U_e", "electron_energy_density"),
        ("U_e_over_U_B", "equipartition_ratio"),
        ("n_e_total", "electron_number_density"),
        ("U_p", "proton_energy_density"),
        ("P_B", "magnetic_power"),
        ("P_e", "electron_power"),
        ("P_p", "proton_power"),
        ("P_jet", "total_power"),
    )

    def as_dict(self) -> dict[str, float]:
        return asdict(self)

    def as_legacy_dict(self) -> dict[str, float]:
        """The same numbers under the original pipeline's column names."""
        values = self.as_dict()
        return {legacy: values[field] for legacy, field in self.LEGACY_KEYS}

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return (
            f"JetEnergetics(U_e/U_B={self.equipartition_ratio:.3g}, "
            f"P_jet={self.total_power:.4g} erg/s)"
        )


def _integrate_over_lorentz_factor(
    values: NDArray[np.float64], gamma: NDArray[np.float64]
) -> float:
    if values.shape != gamma.shape or not np.all(np.isfinite(values)):
        raise ValueError("Non-finite or mis-shaped electron-density integrand.")
    return float(trapezoid(values, gamma))


def jet_energetics(
    parameters: SscParameters,
    *,
    protons_per_electron: float = 1.0,
    n_integration: int = DEFAULT_N_INTEGRATION,
) -> JetEnergetics:
    """Derive the energetics of one fitted emission region.

    Raises
    ------
    ValueError
        If ``delta_D <= 1``, where the bulk speed is not relativistic and
        ``beta = sqrt(1 - 1/Gamma^2)`` has no meaning as a jet velocity.
    """
    parameters.validate()
    if protons_per_electron < 0.0:
        raise ValueError("protons_per_electron cannot be negative.")

    gamma_min = 10.0**parameters.log10_gamma_min
    gamma_max = 10.0**parameters.log10_gamma_max
    if n_integration < 2:
        raise ValueError("n_integration must be at least 2.")

    distribution = LogParabolicPowerLaw.from_curvature(
        k=10.0**parameters.log10_k,
        s=parameters.s,
        r=parameters.r,
        gamma_0=10.0**parameters.log10_gamma_0,
        gamma_min=gamma_min,
        gamma_max=gamma_max,
    )
    gamma = np.logspace(np.log10(gamma_min), np.log10(gamma_max), int(n_integration))
    density = np.asarray(distribution(gamma), dtype=float)

    number_density = _integrate_over_lorentz_factor(density, gamma)
    electron_energy = ELECTRON_REST_ENERGY_ERG * _integrate_over_lorentz_factor(
        gamma * density, gamma
    )
    proton_energy = PROTON_REST_ENERGY_ERG * number_density * float(protons_per_electron)

    magnetic_field = 10.0**parameters.log10_B
    magnetic_energy = magnetic_field**2 / (8.0 * np.pi)

    lorentz_factor = float(parameters.delta_D)
    if lorentz_factor <= 1.0:
        raise ValueError(
            f"Gamma = delta_D = {lorentz_factor:g} must exceed 1 for a jet power; "
            "below that beta = sqrt(1 - 1/Gamma^2) is not a jet velocity."
        )
    speed = np.sqrt(1.0 - 1.0 / lorentz_factor**2)
    radius = 10.0**parameters.log10_R
    prefactor = np.pi * radius**2 * lorentz_factor**2 * speed * C_CM_S

    energetics = JetEnergetics(
        magnetic_energy_density=magnetic_energy,
        electron_energy_density=electron_energy,
        proton_energy_density=proton_energy,
        electron_number_density=number_density,
        equipartition_ratio=(
            electron_energy / magnetic_energy if magnetic_energy > 0.0 else np.inf
        ),
        magnetic_power=prefactor * magnetic_energy,
        electron_power=prefactor * electron_energy,
        proton_power=prefactor * proton_energy,
        total_power=prefactor * (magnetic_energy + electron_energy + proton_energy),
    )
    if not np.all(np.isfinite(list(energetics.as_dict().values()))):
        raise ValueError(f"Non-finite derived quantities: {energetics.as_dict()}")
    return energetics
