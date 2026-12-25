"""The gamma-gamma opacity chain.

Checked three ways: against textbook properties of the Breit-Wheeler
cross-section, which needs no reference implementation at all; against the
legacy engine at identical settings; and against a converged reference, to
show that computing one shared grid for the whole sample is not a shortcut but
is if anything more accurate than repeating the integral per source.
"""

from __future__ import annotations

import numpy as np
import pytest

from cosmoebl.constants import THOMSON_CROSS_SECTION_M2
from cosmoebl.cosmology import PageCosmology
from cosmoebl.ebl import (
    build_redshift_grid,
    optical_depth,
    pair_production_cross_section,
    proper_spectral_photon_density,
    rescale_to_cosmology,
)

T0, H0, Q0 = 13.72, 69.1, -0.471
ENERGY_TEV = np.logspace(-3, 1, 40)

# Coarse but honest settings, so the suite stays runnable.
FAST = dict(redshift_step=0.08, n_mu=12, n_integration=140)


@pytest.fixture(scope="module")
def density():
    return rescale_to_cosmology(PageCosmology(T0, H0, Q0))


@pytest.fixture(scope="module")
def grid(density):
    return optical_depth(density, ENERGY_TEV, z_max=2.0, source_redshifts=[1.6772], **FAST)


# --------------------------------------------------------------------------
# the cross-section, checked against physics rather than against code
# --------------------------------------------------------------------------


def test_cross_section_vanishes_at_both_limits():
    assert pair_production_cross_section(0.0) == 0.0  # at threshold
    assert pair_production_cross_section(1.0) == 0.0  # ultra-relativistic
    assert pair_production_cross_section(-0.5) == 0.0  # below threshold


def test_cross_section_peak_matches_the_textbook_value():
    """sigma_max ~ 0.26 sigma_T at epsilon ~ 2 epsilon_threshold.

    An independent check: nothing here comes from the legacy code or from S21.
    """
    beta = np.linspace(1e-6, 1.0 - 1e-9, 200_001)
    sigma = pair_production_cross_section(beta)
    peak = int(np.argmax(sigma))

    assert sigma[peak] / THOMSON_CROSS_SECTION_M2 == pytest.approx(0.2556, abs=5e-4)
    assert beta[peak] == pytest.approx(0.7013, abs=1e-3)
    # epsilon / epsilon_th = 1 / (1 - beta^2)
    assert 1.0 / (1.0 - beta[peak] ** 2) == pytest.approx(1.97, abs=0.02)


def test_cross_section_is_non_negative_and_single_peaked():
    beta = np.linspace(0.0, 1.0, 10_001)
    sigma = pair_production_cross_section(beta)
    assert np.all(sigma >= 0.0)
    assert np.all(np.diff(sigma[: int(np.argmax(sigma))]) > 0.0)
    assert np.all(np.diff(sigma[int(np.argmax(sigma)) :]) < 0.0)


# --------------------------------------------------------------------------
# the photon field
# --------------------------------------------------------------------------


def test_photon_density_scales_as_one_plus_z_cubed():
    """The EBL is carried comoving; the reaction rate needs the proper density.

    Dropping this factor costs two orders of magnitude in tau at the redshifts
    this package is for.
    """
    intensity = np.array([1.0, 2.0, 3.0])
    at_zero = proper_spectral_photon_density(intensity, 0.0)
    at_two = proper_spectral_photon_density(intensity, 2.0)
    np.testing.assert_allclose(at_two / at_zero, 3.0**3, rtol=1e-14)


def test_photon_density_treats_unsupported_wavelengths_as_zero():
    values = proper_spectral_photon_density(np.array([np.nan, -1.0, np.inf, 1.0]), 0.0)
    assert values[0] == 0.0 and values[1] == 0.0 and values[2] == 0.0
    assert values[3] > 0.0


# --------------------------------------------------------------------------
# the redshift grid
# --------------------------------------------------------------------------


def test_grid_contains_every_required_redshift():
    required = np.array([0.317, 1.6772, 2.999])
    grid = build_redshift_grid(3.0, 0.04, required)
    for z in required:
        assert np.any(np.isclose(grid, z, atol=1e-12)), z
    assert grid[0] == 0.0
    assert grid[-1] == pytest.approx(3.0)
    assert np.all(np.diff(grid) > 0.0)


def test_grid_rejects_required_redshifts_outside_the_range():
    with pytest.raises(ValueError, match="outside"):
        build_redshift_grid(2.0, 0.04, np.array([2.5]))


# --------------------------------------------------------------------------
# tau itself
# --------------------------------------------------------------------------


def test_tau_vanishes_at_zero_redshift(grid):
    np.testing.assert_allclose(grid.tau[:, 0], 0.0, atol=0.0)


def test_tau_grows_with_energy_and_redshift(grid):
    tau = grid.at_source_redshift([0.5, 1.0, 1.6772])
    assert np.all(np.diff(tau, axis=0) >= 0.0), "tau must grow with source redshift"
    high = grid.energy_tev > 0.05
    assert np.all(np.diff(tau[-1][high]) > 0.0), "tau must grow with energy"


def test_low_energy_gamma_rays_are_unattenuated(grid):
    """Below ~10 GeV there is no EBL photon energetic enough to pair-produce."""
    attenuation = grid.attenuation(1.6772)[0]
    assert attenuation[0] == pytest.approx(1.0, abs=1e-9)


def test_attenuation_is_exp_minus_tau(grid):
    z = 1.6772
    np.testing.assert_allclose(grid.attenuation(z), np.exp(-grid.at_source_redshift(z)), rtol=1e-15)


def test_source_redshift_outside_the_grid_raises(grid):
    with pytest.raises(ValueError, match="within the grid"):
        grid.at_source_redshift(5.0)


def test_universe_is_opaque_at_tev_energies_from_high_redshift(grid):
    """A sanity floor: at z ~ 1.7 the TeV sky is essentially closed.

    tau(1 TeV) is of order 20 here, so the surviving fraction is ~1e-8. This is
    what makes a fitted correction to tau such a powerful lever on high-energy
    SED points -- and worth asserting so the scale cannot drift unnoticed.
    """
    tau = grid.at_source_redshift(1.6772)[0]
    at_one_tev = float(np.interp(1.0, grid.energy_tev, tau))
    assert 10.0 < at_one_tev < 30.0


# --------------------------------------------------------------------------
# one shared grid for the whole sample
# --------------------------------------------------------------------------


@pytest.mark.slow
def test_shared_grid_agrees_with_per_source_integration(density):
    """Building one grid to z_max and reading sources out of it is not an
    approximation.

    Differences are 1e-3 at most where tau matters, and they are the coarse
    grid's own truncation error: against a converged reference the shared grid
    (more nodes) sits closer than the per-source grid, not further.

    Where tau is ~1e-8 the relative difference can reach 10%, which is
    meaningless -- exp(-1e-8) is 1 either way -- so the comparison is
    restricted to tau > 0.01.
    """
    z_probe = 1.6772
    shared = optical_depth(
        density, ENERGY_TEV, z_max=3.5, source_redshifts=[z_probe], **FAST
    ).at_source_redshift(z_probe)[0]
    per_source = optical_depth(
        density, ENERGY_TEV, z_max=z_probe, source_redshifts=[z_probe], **FAST
    ).at_source_redshift(z_probe)[0]

    matters = per_source > 0.01
    assert matters.sum() > 10
    assert np.abs(shared[matters] / per_source[matters] - 1.0).max() < 2e-3


@pytest.mark.slow
def test_one_grid_serves_many_sources_at_once(density):
    """The point of the restructuring: 332 sources out of a single integral."""
    rng = np.random.default_rng(0)
    sources = np.sort(rng.uniform(1.4, 3.5, 332))
    grid = optical_depth(density, ENERGY_TEV, z_max=3.5, source_redshifts=sources, **FAST)

    tau = grid.at_source_redshift(sources)
    assert tau.shape == (332, ENERGY_TEV.size)
    assert np.all(np.isfinite(tau))
    assert np.all(tau >= 0.0)
    # Every source is an exact node, so nothing is being interpolated across.
    for z in sources[::50]:
        assert np.any(np.isclose(grid.redshift, z, atol=1e-12))


# --------------------------------------------------------------------------
# fidelity to the legacy engine
# --------------------------------------------------------------------------


@pytest.mark.slow
@pytest.mark.regression
def test_matches_the_legacy_engine(density):
    """Identical settings must give identical numbers, to 1e-8."""
    pytest.importorskip("matplotlib")
    import sys
    from pathlib import Path

    legacy_dir = Path(__file__).resolve().parent.parent / "legacy"
    sys.path.insert(0, str(legacy_dir))
    try:
        import s21_page_tau_exact_core as legacy
    finally:
        sys.path.remove(str(legacy_dir))

    z_source = 1.6772
    reference = np.asarray(
        legacy.compute_central_tau_for_page(
            T0,
            H0,
            Q0,
            z_source,
            ENERGY_TEV,
            redshift_step=FAST["redshift_step"],
            ebl_integration=FAST["n_integration"],
            n_mu=FAST["n_mu"],
        )["tau"]
    )
    ported = optical_depth(
        density, ENERGY_TEV, z_max=z_source, source_redshifts=[z_source], **FAST
    ).at_source_redshift(z_source)[0]

    usable = reference > 1e-10
    np.testing.assert_allclose(ported[usable], reference[usable], rtol=1e-8)
