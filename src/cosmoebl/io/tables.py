"""Loading the packaged S21 reference tables, with a SHA-256 check on every load.

The tables were lifted out of the legacy source by ``tools/extract_s21_tables.py``
and verified bit-identical to the original parser. Every array carries a
SHA-256 recorded at extraction time, and `load_luminosity_density` checks
it on load: a table that has been edited, truncated or rebuilt by a different
numpy will fail loudly rather than shift a result by a few percent.

Loaded tables are cached and handed out read-only. The legacy loaders returned
a fresh copy on every call, which is both slower and no safer -- a caller that
genuinely needs to modify values should say so with an explicit ``.copy()``.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from functools import cache
from importlib.resources import as_file, files
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

__all__ = [
    "S21Table",
    "TableChecksumError",
    "load_luminosity_density",
    "load_official_ebl",
]

_DATA_PACKAGE = "cosmoebl.data.s21"


class TableChecksumError(RuntimeError):
    """A packaged table does not match the checksum recorded at extraction."""


@dataclass(frozen=True)
class S21Table:
    """One S21 table: a shared grid plus central values and their 1-sigma errors.

    ``central`` and ``sigma`` are indexed ``[wavelength, redshift]`` and share
    ``wavelength_um`` and ``redshift``, both strictly increasing. All four
    arrays are read-only.
    """

    wavelength_um: NDArray[np.float64]
    redshift: NDArray[np.float64]
    central: NDArray[np.float64]
    sigma: NDArray[np.float64]
    unit: str
    description: str
    citation: str

    @property
    def shape(self) -> tuple[int, int]:
        return (self.wavelength_um.size, self.redshift.size)

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        n_lambda, n_z = self.shape
        return (
            f"S21Table({n_lambda} wavelengths x {n_z} redshifts, "
            f"lambda={self.wavelength_um[0]:.3g}-{self.wavelength_um[-1]:.3g} um, "
            f"z={self.redshift[0]:g}-{self.redshift[-1]:g}, unit={self.unit!r})"
        )

    def n_invalid_sigma(self) -> int:
        """Count non-finite or negative entries in ``sigma``.

        The published uncertainty table contains interpolation artefacts. They
        are left in place here so the packaged data stays a faithful copy of
        the source; repairing them is a modelling decision and belongs to
        `cosmoebl.ebl.uncertainty`.
        """
        return int(np.count_nonzero(~np.isfinite(self.sigma) | (self.sigma < 0.0)))


def _digest(array: NDArray[np.float64]) -> str:
    return hashlib.sha256(np.ascontiguousarray(array, dtype=np.float64).tobytes()).hexdigest()


def _freeze(array: NDArray[np.float64]) -> NDArray[np.float64]:
    array.setflags(write=False)
    return array


def _load(stem: str, *, verify: bool) -> S21Table:
    resource = files(_DATA_PACKAGE).joinpath(f"{stem}.npz")
    with as_file(resource) as path:
        table = _load_from_path(Path(path), stem=stem, verify=verify)
    return table


def _load_from_path(path: Path, *, stem: str, verify: bool) -> S21Table:
    with np.load(path, allow_pickle=False) as payload:
        meta = json.loads(str(payload["meta"]))
        arrays = {
            key: np.asarray(payload[key], dtype=np.float64)
            for key in ("wavelength_um", "redshift", "central", "sigma")
        }

    if verify:
        expected = {
            "wavelength_um": meta["wavelength_um_sha256"],
            "redshift": meta["redshift_sha256"],
            "central": meta["arrays"]["central"]["sha256"],
            "sigma": meta["arrays"]["sigma"]["sha256"],
        }
        mismatched = [key for key, digest in expected.items() if _digest(arrays[key]) != digest]
        if mismatched:
            raise TableChecksumError(
                f"{path.name}: {', '.join(mismatched)} do not match the checksums "
                f"recorded at extraction. Regenerate with "
                f"tools/extract_s21_tables.py rather than editing the file."
            )

    central_meta = meta["arrays"]["central"]
    unit = central_meta["unit"]
    if meta["arrays"]["sigma"]["unit"] != unit:
        raise ValueError(f"{stem}: central and sigma are stored in different units")

    return S21Table(
        wavelength_um=_freeze(arrays["wavelength_um"]),
        redshift=_freeze(arrays["redshift"]),
        central=_freeze(arrays["central"]),
        sigma=_freeze(arrays["sigma"]),
        unit=unit,
        description=central_meta["description"],
        citation=meta["citation"],
    )


@cache
def load_luminosity_density(*, verify: bool = True) -> S21Table:
    """Comoving luminosity density j_nu(lambda, z) in erg s^-1 Mpc^-3 Hz^-1.

    The engine's physical input: the table that gets rescaled to a new
    cosmology and integrated into an evolving EBL.
    """
    return _load("s21_luminosity_density", verify=verify)


@cache
def load_official_ebl(*, verify: bool = True) -> S21Table:
    """S21's own published EBL intensity lambda*I_lambda in nW m^-2 sr^-1.

    **Validation only.** This is the answer the engine is supposed to
    reproduce when run under the S21 fiducial cosmology, so it must never be
    used as an input to a calculation whose result is then compared against it.
    """
    return _load("s21_official_ebl", verify=verify)
