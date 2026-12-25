"""The one-zone synchrotron + SSC forward model: one region, one electron population, the whole SED.

A single spherical region of radius ``R_b``, moving with Doppler factor
``delta_D``, holding a magnetic field ``B`` and the electron distribution of
`cosmoebl.sed.electron`. The electrons radiate synchrotron photons, and
inverse-Compton scatter those same photons up to gamma-ray energies. One
electron population and one region account for the whole double-humped
spectral energy distribution.

Where the cosmology enters
--------------------------
Only through the luminosity distance: ``F = L / (4 pi D_L^2)``. That single
number is what couples the background expansion history to every inferred jet
parameter, and it is why the distance has to be an argument rather than a
default.

agnpy asks astropy for that distance, and astropy wants a cosmology object.
Rather than attaching a method to `PageCosmology` --
which the original script did, and which would drag astropy into a layer that
is meant to need only numpy and scipy -- the adapter here wraps any
`Cosmology` in the shape astropy expects.
"""

from __future__ import annotations

from dataclasses import astuple, dataclass

import astropy.units as u
import numpy as np
from agnpy.compton import SynchrotronSelfCompton
from agnpy.emission_regions import Blob
from agnpy.synchrotron import Synchrotron
from numpy.typing import ArrayLike, NDArray

from cosmoebl.cosmology import Cosmology
from cosmoebl.sed.electron import LogParabolicPowerLaw

__all__ = [
    "SSC_PARAMETER_NAMES",
    "AstropyCosmologyAdapter",
    "SscParameters",
    "apply_attenuation",
    "build_blob",
    "intrinsic_sed",
]

SSC_PARAMETER_NAMES: tuple[str, ...] = (
    "log10_k",
    "s",
    "r",
    "log10_gamma_0",
    "log10_gamma_min",
    "log10_gamma_max",
    "delta_D",
    "log10_B",
    "log10_R",
)
"""The nine sampled emission-region parameters, in the order the legacy vector used.

Everything downstream reads this rather than repeating the list.
"""


@dataclass(frozen=True)
class SscParameters:
    """One point in the nine-dimensional emission-region parameter space.

    Log-sampled quantities keep their ``log10_`` names so a reader can never
    mistake which space a number lives in; ``k`` is in cm^-3, ``B`` in gauss
    and ``R`` in cm once exponentiated.
    """

    log10_k: float
    s: float
    r: float
    log10_gamma_0: float
    log10_gamma_min: float
    log10_gamma_max: float
    delta_D: float
    log10_B: float
    log10_R: float

    @classmethod
    def from_vector(cls, theta: ArrayLike) -> SscParameters:
        theta = np.asarray(theta, dtype=float)
        if theta.shape != (len(SSC_PARAMETER_NAMES),):
            raise ValueError(
                f"Expected {len(SSC_PARAMETER_NAMES)} parameters "
                f"{SSC_PARAMETER_NAMES}, got shape {theta.shape}."
            )
        return cls(*(float(value) for value in theta))

    def as_vector(self) -> NDArray[np.float64]:
        return np.array(astuple(self), dtype=float)

    def as_dict(self) -> dict[str, float]:
        return dict(zip(SSC_PARAMETER_NAMES, self.as_vector(), strict=True))

    def validate(self) -> None:
        """Reject combinations that are not a distribution at all."""
        if not np.all(np.isfinite(self.as_vector())):
            raise ValueError("SSC parameters must be finite.")
        if self.delta_D <= 0.0:
            raise ValueError("delta_D must be positive.")
        if not (self.log10_gamma_min < self.log10_gamma_0 < self.log10_gamma_max):
            raise ValueError("gamma_min must be below gamma_0, which must be below gamma_max.")


class AstropyCosmologyAdapter:
    """Presents a `Cosmology` the way astropy wants.

    ``astropy.coordinates.Distance(z=..., cosmology=...)`` needs an object with
    ``luminosity_distance`` returning a Quantity. This supplies exactly that
    and nothing else, so the cosmology layer stays free of astropy.
    """

    __slots__ = ("_cosmology",)

    def __init__(self, cosmology: Cosmology) -> None:
        self._cosmology = cosmology

    @property
    def cosmology(self) -> Cosmology:
        return self._cosmology

    def luminosity_distance(self, z: ArrayLike) -> u.Quantity:
        return np.asarray(self._cosmology.luminosity_distance(z), dtype=float) * u.Mpc

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"AstropyCosmologyAdapter({self._cosmology!r})"


def build_blob(
    parameters: SscParameters, cosmology: Cosmology, redshift: float, **blob_kwargs
) -> Blob:
    """Assemble the agnpy emission region.

    ``Gamma`` is set equal to ``delta_D``, following the original analysis:
    the bulk Lorentz factor is not separately constrained by a single-epoch
    SED, and tying them removes a degenerate direction rather than adding
    information. ``R_b`` is sampled independently -- no variability-time or
    causality relation is imposed on it.
    """
    parameters.validate()
    return Blob(
        R_b=(10.0**parameters.log10_R) * u.cm,
        z=float(redshift),
        delta_D=parameters.delta_D,
        Gamma=parameters.delta_D,
        B=(10.0**parameters.log10_B) * u.G,
        n_e=LogParabolicPowerLaw.from_curvature(
            k=(10.0**parameters.log10_k) * u.Unit("cm-3"),
            s=parameters.s,
            r=parameters.r,
            gamma_0=10.0**parameters.log10_gamma_0,
            gamma_min=10.0**parameters.log10_gamma_min,
            gamma_max=10.0**parameters.log10_gamma_max,
        ),
        cosmology=AstropyCosmologyAdapter(cosmology),
        **blob_kwargs,
    )


def intrinsic_sed(
    parameters: SscParameters,
    cosmology: Cosmology,
    redshift: float,
    energy_ev: ArrayLike,
    *,
    ssa: bool = True,
    return_components: bool = False,
) -> NDArray[np.float64] | tuple[NDArray[np.float64], ...]:
    """``nu F_nu`` in erg cm^-2 s^-1 before any extragalactic absorption.

    ``ssa`` controls synchrotron self-absorption, which is a *source-internal*
    radiative-transfer effect and belongs here; gamma-gamma absorption on the
    EBL happens in transit and is applied afterwards by
    `apply_attenuation`.

    Turning ``ssa`` off is a diagnostic, not a modelling choice -- it produces
    the optically thin spectrum the region would emit if it were transparent
    at low frequency.
    """
    blob = build_blob(parameters, cosmology, redshift)
    frequency = (np.asarray(energy_ev, dtype=float) * u.eV).to(u.Hz, equivalencies=u.spectral())

    unit = u.erg / (u.cm**2 * u.s)
    # agnpy's synchrotron kernel divides by quantities that are legitimately
    # zero or overflow at the edges of the electron grid (synchrotron.py:67-68)
    # and masks the result itself, but numpy reports each one -- measured at
    # about five RuntimeWarnings per call, 320 in a short benchmark. Silence
    # them here, the only place agnpy is invoked. Anything non-finite that
    # survives is caught by the likelihood, which rejects the point.
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        synchrotron = Synchrotron(blob, ssa=ssa).sed_flux(frequency).to_value(unit)
        compton = SynchrotronSelfCompton(blob, ssa=ssa).sed_flux(frequency).to_value(unit)

    total = np.asarray(synchrotron + compton, dtype=float)
    if return_components:
        return total, np.asarray(synchrotron, dtype=float), np.asarray(compton, dtype=float)
    return total


def apply_attenuation(
    intrinsic: ArrayLike, tau: ArrayLike, *, delta_comp: float = 0.0
) -> NDArray[np.float64]:
    """Attenuate an intrinsic spectrum by ``exp(-(1 + delta_comp) tau)``.

    ``delta_comp`` is the free amplitude on the S21 optical depth: zero takes
    the published prediction as it stands, negative means the data prefer less
    absorption than it predicts.

    The lever this parameter has is enormous where tau is large. At z ~ 1.68
    the ported chain gives tau(1 TeV) ~ 20, so delta_comp = -0.767 raises the
    predicted flux there by a factor of ~7e5. Any inference on it needs to be
    read with that in mind.
    """
    intrinsic = np.asarray(intrinsic, dtype=float)
    tau = np.asarray(tau, dtype=float)
    if intrinsic.shape != tau.shape:
        raise ValueError(f"intrinsic has shape {intrinsic.shape} but tau has {tau.shape}.")
    amplitude = 1.0 + float(delta_comp)
    if amplitude < 0.0:
        raise ValueError(
            f"delta_comp = {delta_comp:g} gives a negative optical-depth amplitude; "
            "the prior must keep it above -1."
        )
    return intrinsic * np.exp(-amplitude * tau)
