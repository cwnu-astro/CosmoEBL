"""The packaged tables must stay exactly what the legacy parser produced.

Everything downstream -- the rescaling, the EBL integral, the opacity -- is
calibrated against numbers that came out of these tables, so a silent change
here would move every result without failing anything else.
"""

from __future__ import annotations

import json
from pathlib import Path

import extract_s21_tables as extractor
import numpy as np
import pytest

from cosmoebl.io import tables
from cosmoebl.io.tables import (
    TableChecksumError,
    load_luminosity_density,
    load_official_ebl,
)

LOADERS = {
    "luminosity_density": load_luminosity_density,
    "official_ebl": load_official_ebl,
}


@pytest.fixture(params=sorted(LOADERS), ids=sorted(LOADERS))
def table(request):
    return LOADERS[request.param]()


def test_grids_are_strictly_increasing(table):
    assert np.all(np.diff(table.wavelength_um) > 0.0)
    assert np.all(np.diff(table.redshift) > 0.0)


def test_central_and_sigma_share_the_grid(table):
    expected = (table.wavelength_um.size, table.redshift.size)
    assert table.central.shape == expected
    assert table.sigma.shape == expected


def test_redshift_grid_is_the_published_one(table):
    """S21 publishes 37 columns from z=0 to z=6."""
    assert table.redshift.size == 37
    assert table.redshift[0] == 0.0
    assert table.redshift[-1] == 6.0


def test_central_values_are_finite_and_non_negative(table):
    assert np.all(np.isfinite(table.central))
    assert np.all(table.central >= 0.0)


def test_luminosity_density_is_strictly_positive():
    """j_nu never reaches zero, which is what makes log interpolation safe.

    The rescaling and the EBL integral both work in log space; a single zero
    would turn into -inf rather than an error.
    """
    central = load_luminosity_density().central
    assert np.count_nonzero(central == 0.0) == 0
    assert central.min() > 0.0


def test_official_ebl_zeros_sit_only_at_the_top_of_the_redshift_range():
    """The published EBL curve is exactly zero for z >= 5.8.

    That is physical, not a defect: an observer at z ~ 6 sees almost no
    accumulated starlight. It is asserted because the engine has to reproduce
    this table, and a comparison that quietly divides by it would blow up here.
    """
    table = load_official_ebl()
    zero_redshifts = table.redshift[np.unique(np.nonzero(table.central == 0.0)[1])]
    assert zero_redshifts.min() >= 5.8
    assert np.count_nonzero(table.central == 0.0) == 252


def test_arrays_are_read_only(table):
    """A shared cached table must not be mutable through one caller."""
    for array in (table.wavelength_um, table.redshift, table.central, table.sigma):
        assert not array.flags.writeable
        with pytest.raises(ValueError):
            array[0] = 1.0


def test_loads_are_cached():
    assert load_luminosity_density() is load_luminosity_density()


def test_units_are_the_published_ones():
    assert load_luminosity_density().unit == "erg s^-1 Mpc^-3 Hz^-1"
    assert load_official_ebl().unit == "nW m^-2 sr^-1"


def test_sigma_artefacts_are_preserved_not_repaired():
    """The published uncertainty table has three bad entries.

    They are deliberately left in place: the packaged data is a faithful copy,
    and repairing them is a modelling choice owned by ebl.uncertainty.
    """
    assert load_luminosity_density().n_invalid_sigma() == 3
    assert load_official_ebl().n_invalid_sigma() == 0


def test_checksum_mismatch_is_detected(tmp_path: Path):
    source = Path(str(tables.files(tables._DATA_PACKAGE).joinpath("s21_luminosity_density.npz")))
    with np.load(source, allow_pickle=False) as payload:
        arrays = {key: np.array(payload[key]) for key in payload.files if key != "meta"}
        meta = str(payload["meta"])

    arrays["central"][0, 0] *= 1.000001  # one part in a million
    tampered = tmp_path / "tampered.npz"
    np.savez_compressed(tampered, meta=meta, **arrays)

    with pytest.raises(TableChecksumError, match="central"):
        tables._load_from_path(tampered, stem="tampered", verify=True)

    # ...and the same file loads fine when verification is turned off, which
    # is what makes the check meaningful rather than incidental.
    assert tables._load_from_path(tampered, stem="tampered", verify=False) is not None


@pytest.mark.regression
def test_matches_the_legacy_parser():
    """Re-parse the original embedded literals and demand bit equality.

    Not ``allclose``: the text carries six significant digits, float64 parsing
    is exact, and the round trip through .npz preserves every bit. Anything
    less than equality means something actually changed.
    """
    source = extractor.LEGACY_SOURCE.read_text(encoding="utf-8")
    for stem, spec in extractor.TABLES.items():
        loaded = LOADERS[stem.removeprefix("s21_")]()
        for role, entry in spec.items():
            text = extractor.extract_literal(source, entry["constant"])
            wavelength, redshift, values = extractor.parse_table(text, entry["constant"])
            np.testing.assert_array_equal(loaded.wavelength_um, wavelength)
            np.testing.assert_array_equal(loaded.redshift, redshift)
            np.testing.assert_array_equal(getattr(loaded, role), values)


@pytest.mark.regression
def test_manifest_matches_the_packaged_tables():
    manifest_path = Path(str(tables.files(tables._DATA_PACKAGE).joinpath("manifest.json")))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for stem, meta in manifest["tables"].items():
        loaded = LOADERS[stem.removeprefix("s21_")]()
        assert extractor.array_digest(loaded.wavelength_um) == meta["wavelength_um_sha256"]
        assert extractor.array_digest(loaded.redshift) == meta["redshift_sha256"]
        for role in ("central", "sigma"):
            assert extractor.array_digest(getattr(loaded, role)) == meta["arrays"][role]["sha256"]
