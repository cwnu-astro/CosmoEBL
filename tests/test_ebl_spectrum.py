"""The rescaling and the line-of-sight integral, checked against S21 itself.

The load-bearing test here is :func:`test_reproduces_the_published_ebl_curve`.
Run under the cosmology S21 assumed, the rescaling is the identity, so
recomputing their EBL from their luminosity density has to give back their
published curve. Everything upstream -- the packaged tables, the cosmology, the
time integral, the unit conversions -- is validated by that one comparison.
"""

from __future__ import annotations

import numpy as np
import pytest

from cosmoebl.cosmology import PageCosmology, s21_fiducial
from cosmoebl.ebl import (
    S21_BIN_CENTERS,
    S21_BIN_EDGES,
    ebl_intensity,
    redshift_hat_basis,
    rescale_to_cosmology,
    rescaling_factors,
    wavelength_support_limits,
)
from cosmoebl.io import load_official_ebl

T0, H0, Q0 = 13.72, 69.1, -0.471


@pytest.fixture(scope="module")
def fiducial_density():
    return rescale_to_cosmology(s21_fiducial())


@pytest.fixture(scope="module")
def official():
    return load_official_ebl()


# --------------------------------------------------------------------------
# the rescaling
# --------------------------------------------------------------------------


def test_bins_are_the_published_ones():
    assert S21_BIN_EDGES.size == 16
    assert S21_BIN_CENTERS.size == 15
    assert S21_BIN_EDGES[0] == 0.0
    assert S21_BIN_EDGES[-1] == 6.0


def test_hat_basis_is_a_partition_of_unity():
    z = np.linspace(0.0, 6.0, 500)
    basis = redshift_hat_basis(z, S21_BIN_CENTERS)
    np.testing.assert_allclose(basis.sum(axis=1), 1.0, rtol=1e-14)
    assert np.all(basis >= 0.0)


def test_hat_basis_is_the_identity_at_the_centres():
    basis = redshift_hat_basis(S21_BIN_CENTERS, S21_BIN_CENTERS)
    np.testing.assert_allclose(basis, np.eye(S21_BIN_CENTERS.size), atol=1e-14)


def test_hat_basis_holds_flat_outside_the_bins():
    """Beyond the outermost centre there is no measurement to extrapolate from."""
    basis = redshift_hat_basis(np.array([0.0, 100.0]), S21_BIN_CENTERS)
    assert basis[0, 0] == 1.0
    assert basis[1, -1] == 1.0


def test_rescaling_is_the_identity_for_the_fiducial_cosmology():
    """S_b must be exactly one when nothing changes -- the premise of the
    validation test below."""
    np.testing.assert_allclose(rescaling_factors(s21_fiducial()), 1.0, rtol=1e-12)


def test_rescaling_moves_by_a_physically_sensible_amount():
    factors = rescaling_factors(PageCosmology(T0, H0, Q0))
    assert factors.shape == (15,)
    assert np.all(factors > 0.0)
    # PAge at the Wang et al. reference point is close to the S21 fiducial, so
    # the geometry correction stays within a few per cent.
    assert np.abs(factors - 1.0).max() < 0.15


def test_central_and_sigma_take_the_same_factor():
    """The rescaling is a change of geometry on fixed fluxes, not a new
    measurement, so the quoted errors move with the values."""
    page = PageCosmology(T0, H0, Q0)
    rescaled = rescale_to_cosmology(page)
    from cosmoebl.io import load_luminosity_density

    original = load_luminosity_density()
    positive = original.sigma > 0.0
    np.testing.assert_allclose(
        rescaled.central[positive] / original.central[positive],
        rescaled.sigma[positive] / original.sigma[positive],
        rtol=1e-12,
    )


def test_rescaling_preserves_the_grid(fiducial_density):
    from cosmoebl.io import load_luminosity_density

    original = load_luminosity_density()
    np.testing.assert_array_equal(fiducial_density.wavelength_um, original.wavelength_um)
    np.testing.assert_array_equal(fiducial_density.redshift, original.redshift)


# --------------------------------------------------------------------------
# the line-of-sight integral
# --------------------------------------------------------------------------


@pytest.mark.regression
def test_reproduces_the_published_ebl_curve(fiducial_density, official):
    """Recompute S21's EBL from S21's luminosity density and compare.

    Only redshifts that are actually columns of the published table are used.
    Comparing at, say, z = 2.5 silently picks the nearest column (2.4) and
    manufactures a 15% discrepancy that is entirely an artefact of the
    comparison.

    The reconstruction sits 1-4% below the published curve, growing with
    observer redshift and levelling off near -3.7%. That is the expected size
    of the integration truncation at the table's own z = 6 limit plus
    log-linear interpolation of a curved j_nu, and it is asserted here so any
    future change to the chain has to explain itself.
    """
    on_grid = np.array([0.0, 0.5, 1.0, 1.4, 2.0, 2.4, 3.0, 4.0, 5.0])
    assert all(np.any(np.isclose(official.redshift, z)) for z in on_grid)

    computed = ebl_intensity(fiducial_density, on_grid)

    for i, z in enumerate(on_grid):
        column = int(np.argmin(np.abs(official.redshift - z)))
        reference = official.central[:, column]
        usable = np.isfinite(computed[i]) & (reference > 0.0) & (computed[i] > 0.0)
        assert usable.sum() > 200, f"z={z}: too few comparable wavelengths"

        relative = computed[i][usable] / reference[usable] - 1.0
        assert -0.05 < np.median(relative) < 0.0, f"z={z}: median {np.median(relative):.1%}"
        assert np.abs(np.percentile(relative, [16, 84])).max() < 0.06, f"z={z}"


def test_intensity_falls_with_observer_redshift(fiducial_density):
    """Less cosmic time has passed, so less starlight has accumulated."""
    z = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0])
    computed = ebl_intensity(fiducial_density, z)
    mid = np.searchsorted(fiducial_density.wavelength_um, 1.0)
    profile = computed[:, mid]
    assert np.all(np.diff(profile) < 0.0)


def test_intensity_vanishes_at_the_top_of_the_table(fiducial_density):
    """Nothing has had time to accumulate, which is why the published columns
    at z >= 5.8 are exactly zero."""
    computed = ebl_intensity(fiducial_density, np.array([6.0]))
    assert np.all(computed == 0.0)


def test_unsupported_wavelengths_are_nan_not_zero(fiducial_density):
    """Blueshifting walks off the short-wavelength end of the table.

    Integrating across that boundary against a fill value of zero invents a
    contribution, so those wavelengths must come back NaN -- a number there
    would look usable.
    """
    computed = ebl_intensity(fiducial_density, np.array([0.0]))
    shortest = fiducial_density.wavelength_um[0]
    assert not np.isfinite(computed[0, 0]), f"lambda={shortest} should be unsupported"
    assert np.isfinite(computed[0, -1])


def test_support_limits_are_consistent_with_the_redshift_relation():
    wavelength = np.array([0.1, 0.2, 1.0, 10.0])
    supported, full, threshold = wavelength_support_limits(wavelength, 0.0, 6.0)
    # lambda_em = lambda_obs (1+z_obs)/(1+z) reaches lambda_min exactly at
    # 1 + z = lambda_obs / lambda_min.
    np.testing.assert_allclose(supported[:2], [0.0, 1.0], atol=1e-12)
    assert supported[-1] == 6.0
    assert threshold == pytest.approx(0.1 * 7.0)
    assert not full[0] and full[-1]


def test_output_redshift_outside_the_table_raises(fiducial_density):
    with pytest.raises(ValueError, match="outside"):
        ebl_intensity(fiducial_density, np.array([7.0]))


@pytest.mark.slow
def test_integration_is_converged(fiducial_density):
    coarse = ebl_intensity(fiducial_density, np.array([1.0]), n_integration=400)
    fine = ebl_intensity(fiducial_density, np.array([1.0]), n_integration=6400)
    usable = np.isfinite(coarse) & np.isfinite(fine) & (fine > 0.0)
    assert np.abs(coarse[usable] / fine[usable] - 1.0).max() < 1e-3


# --------------------------------------------------------------------------
# fidelity to the legacy engine
# --------------------------------------------------------------------------


@pytest.mark.slow
@pytest.mark.regression
def test_matches_the_legacy_engine():
    """Same PAge parameters through both chains, to 1e-8.

    The legacy module imports matplotlib and builds its lookups at import time,
    so this is opt-in rather than part of the default run.
    """
    pytest.importorskip("matplotlib")
    import sys
    from pathlib import Path

    legacy_dir = Path(__file__).resolve().parent.parent / "legacy"
    sys.path.insert(0, str(legacy_dir))
    try:
        import s21_page_tau_exact_core as legacy
    finally:
        sys.path.remove(str(legacy_dir))

    targets = np.array([0.0, 1.0, 2.4])

    legacy.configure_page_parameters(T0, H0, Q0)
    wavelength, redshift, j_fiducial = legacy.load_base_s21_central_table()
    scale_grid, scale_centers = legacy.page_luminosity_density_rescaling(redshift)
    legacy_curve = legacy.ebl_from_luminosity_density(
        wavelength, redshift, j_fiducial * scale_grid[None, :], targets, n_integration=1600
    )

    page = PageCosmology(T0, H0, Q0)
    ported = ebl_intensity(rescale_to_cosmology(page), targets, n_integration=1600)

    np.testing.assert_allclose(rescaling_factors(page), scale_centers, rtol=1e-7)
    for i in range(targets.size):
        # NaN has to land on exactly the same wavelengths, not merely nearby.
        np.testing.assert_array_equal(np.isfinite(ported[i]), np.isfinite(legacy_curve[i]))
        usable = np.isfinite(ported[i]) & (legacy_curve[i] > 0.0)
        np.testing.assert_allclose(ported[i][usable], legacy_curve[i][usable], rtol=1e-8)
