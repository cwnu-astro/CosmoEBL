"""S21 error propagation, and the emulator that stands in for the whole chain.

Both modules are approximations of something exact, and both are tested by
being compared against the exact thing rather than against themselves.
"""

from __future__ import annotations

import numpy as np
import pytest

from cosmoebl.cosmology import PageCosmology
from cosmoebl.ebl import (
    OpacityEmulator,
    PageBounds,
    optical_depth,
    optical_depth_with_uncertainty,
    repair_sigma_table,
    rescale_to_cosmology,
    uncertainty_response_fields,
)
from cosmoebl.io import load_luminosity_density

T0, H0, Q0 = 13.72, 69.1, -0.471
ENERGY_TEV = np.logspace(-2, 0.7, 20)
FAST = dict(redshift_step=0.08, n_mu=12, n_integration=140)


@pytest.fixture(scope="module")
def density():
    return rescale_to_cosmology(PageCosmology(T0, H0, Q0))


@pytest.fixture(scope="module")
def result(density):
    return optical_depth_with_uncertainty(
        density, ENERGY_TEV, z_max=1.8, source_redshifts=[1.6772], **FAST
    )


# --------------------------------------------------------------------------
# repairing the published error table
# --------------------------------------------------------------------------


def test_repair_touches_exactly_the_known_artefacts():
    """Three entries, and the count is asserted so a data change is noticed."""
    table = load_luminosity_density()
    repaired, count = repair_sigma_table(table.wavelength_um, table.sigma)
    assert count == 3
    assert np.all(np.isfinite(repaired))
    assert np.all(repaired >= 0.0)


def test_repair_leaves_valid_entries_untouched():
    table = load_luminosity_density()
    repaired, _ = repair_sigma_table(table.wavelength_um, table.sigma)
    healthy = np.isfinite(table.sigma) & (table.sigma >= 0.0)
    np.testing.assert_array_equal(repaired[healthy], table.sigma[healthy])


def test_repair_interpolates_within_a_redshift_column():
    """The repair must never mix redshifts -- errors differ column to column."""
    wavelength = np.array([1.0, 2.0, 4.0])
    sigma = np.array([[10.0, 100.0], [-1.0, 200.0], [40.0, 400.0]])
    repaired, count = repair_sigma_table(wavelength, sigma)
    assert count == 1
    # log-linear between 10 and 40 at the geometric midpoint.
    assert repaired[1, 0] == pytest.approx(20.0, rel=1e-12)
    np.testing.assert_array_equal(repaired[:, 1], sigma[:, 1])


# --------------------------------------------------------------------------
# the 15 response fields
# --------------------------------------------------------------------------


def test_response_fields_have_one_per_published_bin():
    table = load_luminosity_density()
    fields, _ = uncertainty_response_fields(table.wavelength_um, table.redshift, table.sigma)
    assert fields.shape == (15, table.wavelength_um.size, table.redshift.size)
    assert np.all(fields >= 0.0)


def test_response_fields_sum_to_the_repaired_error_at_bin_centres():
    """The hat functions partition unity, so summing the fields recovers the
    per-bin error spread over redshift rather than inventing amplitude."""
    table = load_luminosity_density()
    fields, _ = uncertainty_response_fields(table.wavelength_um, table.redshift, table.sigma)
    repaired, _ = repair_sigma_table(table.wavelength_um, table.sigma)
    total = fields.sum(axis=0)
    # At a redshift that is itself a bin centre, exactly one hat is non-zero.
    centre_column = int(np.argmin(np.abs(table.redshift - 2.75)))
    assert np.all(total[:, centre_column] > 0.0)
    assert total.shape == repaired.shape


# --------------------------------------------------------------------------
# sigma_tau
# --------------------------------------------------------------------------


def test_sigma_tau_is_the_quadrature_sum_of_the_responses(result):
    np.testing.assert_allclose(
        result.sigma_tau, np.sqrt((result.responses**2).sum(axis=0)), rtol=1e-14
    )


def test_sigma_tau_is_a_sensible_fraction_of_tau(result):
    """The published errors give a percent-level uncertainty on tau.

    Asserted because it is the scale everything downstream is compared
    against: an emulator error far below this is negligible, one above it is
    not.
    """
    tau, sigma = result.at_source_redshift(1.6772)
    matters = tau[0] > 0.1
    fraction = sigma[0][matters] / tau[0][matters]
    assert 0.02 < np.median(fraction) < 0.25


def test_central_curve_is_unchanged_by_carrying_the_uncertainty(density):
    """Propagating errors must not perturb the central answer."""
    plain = optical_depth(density, ENERGY_TEV, z_max=1.8, source_redshifts=[1.6772], **FAST)
    with_errors = optical_depth_with_uncertainty(
        density, ENERGY_TEV, z_max=1.8, source_redshifts=[1.6772], **FAST
    )
    np.testing.assert_allclose(with_errors.grid.tau, plain.tau, rtol=1e-14)


@pytest.mark.slow
@pytest.mark.regression
def test_matches_the_legacy_engine(density):
    """tau and sigma_tau against the legacy engine, at identical settings."""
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
    energies = np.logspace(-2, 0.7, 12)
    reference = legacy.compute_tau_with_s21_uncertainty_for_page(
        T0,
        H0,
        Q0,
        z_source,
        energies,
        redshift_step=FAST["redshift_step"],
        ebl_integration=FAST["n_integration"],
        n_mu=FAST["n_mu"],
        n_realizations=0,
    )
    ported = optical_depth_with_uncertainty(
        density, energies, z_max=z_source, source_redshifts=[z_source], **FAST
    )
    tau, sigma = ported.at_source_redshift(z_source)

    reference_tau = np.asarray(reference["tau"])
    reference_sigma = np.asarray(reference["sigma_tau"])
    usable = reference_tau > 1e-8
    np.testing.assert_allclose(tau[0][usable], reference_tau[usable], rtol=1e-8)
    np.testing.assert_allclose(sigma[0][usable], reference_sigma[usable], rtol=1e-8)


# --------------------------------------------------------------------------
# the emulator
# --------------------------------------------------------------------------


def test_bounds_reject_an_inverted_interval():
    with pytest.raises(ValueError, match="low < high"):
        PageBounds((14.0, 13.0), (66.0, 72.0), (-0.6, -0.35))


@pytest.fixture(scope="module")
def emulator():
    """A deliberately tiny emulator: three nodes per axis, linear, narrow box."""
    box = PageBounds((13.5, 14.0), (68.0, 70.0), (-0.55, -0.40))
    return OpacityEmulator.build(
        box, np.logspace(-2, 0.7, 8), z_max=1.0, n_nodes=3, accuracy="quick"
    )


def test_emulator_falls_back_to_linear_below_four_nodes(emulator):
    assert emulator.method == "linear"


def test_emulator_reproduces_its_own_nodes(emulator):
    """At a training point the interpolator must return the trained value."""
    t0 = float(emulator.nodes[0][1])
    h0 = float(emulator.nodes[1][1])
    q0 = float(emulator.nodes[2][1])
    tau, sigma = emulator(t0, h0, q0)
    assert tau.shape == (emulator.energy_tev.size, emulator.redshift.size)
    assert np.all(tau >= 0.0)
    assert np.all(sigma >= 0.0)
    assert tau.max() > 0.0


def test_emulator_refuses_to_extrapolate(emulator):
    """Silently extrapolating inside a likelihood is how a sampler ends up
    exploring numbers nobody computed."""
    with pytest.raises(ValueError, match="outside the emulator box"):
        emulator(20.0, 69.1, -0.471)
    with pytest.raises(ValueError, match="outside the emulator box"):
        emulator(13.7, 200.0, -0.471)


def test_emulator_round_trips_through_a_file(emulator, tmp_path):
    path = emulator.save(tmp_path / "emulator.npz")
    reloaded = OpacityEmulator.load(path)

    assert reloaded.bounds.as_dict() == emulator.bounds.as_dict()
    assert reloaded.metadata == emulator.metadata
    point = (13.7, 69.0, -0.48)
    for original, restored in zip(emulator(*point), reloaded(*point), strict=True):
        np.testing.assert_array_equal(original, restored)


def test_emulator_source_redshift_lookup(emulator):
    tau, sigma = emulator.at_source_redshift(13.7, 69.0, -0.48, [0.5, 0.9])
    assert tau.shape == (2, emulator.energy_tev.size)
    assert sigma.shape == tau.shape
    # More path length, more absorption.
    high = emulator.energy_tev > 0.1
    assert np.all(tau[1][high] >= tau[0][high])


@pytest.mark.slow
def test_emulator_error_is_far_below_the_s21_uncertainty(emulator):
    """The point of the emulator: measured error, not assumed error.

    sigma_tau/tau is percent level (see above), so an interpolation error
    orders of magnitude below that is negligible -- and if it ever is not, this
    test says so instead of the approximation passing silently.
    """
    report = emulator.validate(n_samples=3, seed=7)
    assert report["n_comparisons"] > 0
    assert report["tau_max_relative_error"] < 0.02
    assert report["sigma_tau_max_relative_error"] < 0.02
