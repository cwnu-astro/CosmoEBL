"""PAge: self-consistency, agreement with the legacy code, and convergence.

Three things are checked, in order of what they would catch:

1. the analytic relations really are PAge -- ``a(1) = 1``, ``H(1) = H0``, and
   differentiating ``a(x)`` returns the ``q0`` that went in;
2. the merged implementation reproduces both legacy versions, one to machine
   precision and one to the 0.3 ppm their hard-coded unit conversion cost;
3. the default grid resolutions are converged.
"""

from __future__ import annotations

import math
import re
from pathlib import Path

import numpy as np
import pytest

from cosmoebl.constants import GYR_PER_INVERSE_H0
from cosmoebl.cosmology import Cosmology, FlatLambdaCDM, PageCosmology, s21_fiducial

# The Wang et al. (2024) PAge Type-I reference point.
T0, H0, Q0 = 13.72, 69.1, -0.471

PROBE_Z = np.array([0.0, 0.01, 0.1, 0.5, 1.0, 1.4, 1.6772, 2.5, 3.5, 5.0, 6.0, 8.5])


@pytest.fixture(scope="module")
def page() -> PageCosmology:
    return PageCosmology(T0, H0, Q0)


# --------------------------------------------------------------------------
# 1. the relations are PAge
# --------------------------------------------------------------------------


def test_satisfies_protocol(page):
    assert isinstance(page, Cosmology)


def test_scale_factor_is_unity_today(page):
    assert page.scale_factor(1.0) == pytest.approx(1.0, abs=1e-15)


def test_hubble_ratio_is_unity_today(page):
    assert page.hubble_ratio(1.0) == pytest.approx(1.0, abs=1e-15)


def test_hubble_parameter_at_z_zero_is_h0(page):
    assert float(page.hubble_parameter(0.0)) == pytest.approx(H0, rel=1e-12)


def test_distances_vanish_at_z_zero(page):
    assert float(page.comoving_distance(0.0)) == 0.0
    assert float(page.luminosity_distance(0.0)) == 0.0


@pytest.mark.parametrize("q0", [-1.0, -0.471, 0.0, 0.3])
def test_differentiating_the_scale_factor_returns_q0(q0):
    """q = -(a_xx a) / a_x^2 at x = 1 must give back the input q0.

    This is the check that the analytic form really encodes the parameter it
    claims to, rather than merely being a smooth function of three numbers.

    h = 1e-4 balances truncation (~h^2) against the roundoff of a second
    difference (~eps/h^2); at h = 1e-6 roundoff alone is 2e-4.
    """
    cosmo = PageCosmology(T0, H0, q0)
    h = 1.0e-4
    a_plus = float(cosmo.scale_factor(1.0 + h))
    a_zero = float(cosmo.scale_factor(1.0))
    a_minus = float(cosmo.scale_factor(1.0 - h))
    first = (a_plus - a_minus) / (2.0 * h)
    second = (a_plus - 2.0 * a_zero + a_minus) / h**2
    assert -second * a_zero / first**2 == pytest.approx(q0, abs=1e-7)


def test_time_fraction_inverts_the_scale_factor(page):
    """a(time_fraction(z)) must return 1/(1+z).

    Checked in the scale factor rather than in z. Recovering z means computing
    1/a - 1, which at low redshift subtracts two nearly equal numbers and
    amplifies the relative error by (1+z)/z -- a factor of 101 at z = 0.01.
    That is the conditioning of the check, not the accuracy of the inversion,
    and testing in z would be measuring the wrong thing.
    """
    z = PROBE_Z[PROBE_Z > 0.0]
    np.testing.assert_allclose(page.scale_factor(page.time_fraction(z)), 1.0 / (1.0 + z), rtol=1e-7)


def test_the_quantities_that_are_used_are_accurate_at_low_redshift(page):
    """H, D_C and D_L stay at 1e-7 down to z = 1e-4.

    Pantheon+ reaches z ~ 1e-3, so the low-redshift end has to hold up even
    though the inversion lookup is sparsest there.
    """
    fine = PageCosmology(T0, H0, Q0, n_time_lookup=1_000_000, n_distance_grid=200_001)
    z = np.geomspace(1e-4, 0.1, 60)
    for quantity in ("hubble_parameter", "comoving_distance", "luminosity_distance"):
        relative = np.abs(getattr(page, quantity)(z) / getattr(fine, quantity)(z) - 1.0)
        assert relative.max() < 1e-7, quantity


def test_comoving_distance_is_monotonic(page):
    z = np.linspace(0.0, page.z_max, 500)
    assert np.all(np.diff(page.comoving_distance(z)) > 0.0)


def test_early_universe_approaches_matter_domination(page):
    """a(x) -> C x^(2/3) as x -> 0, the Einstein-de Sitter scaling.

    The constant is not 1: the exponential leaves exp[(2 + eta - 3 p_age)/3]
    behind, which is 0.804 at the reference parameters. What matters is that
    the *shape* is x^(2/3), so the ratio must converge to that constant.
    """
    limit = math.exp((2.0 + page.eta - 3.0 * page.p_age) / 3.0)
    # The exponent is quadratic in x, so the ratio leaves C exp(k x) behind
    # with k = d/dx[(x-1)(eta x + 3 p - eta - 2)/3] at x = 0.
    slope = (3.0 * page.p_age - 2.0 * page.eta - 2.0) / 3.0

    x = np.array([1e-5, 1e-4, 1e-3])
    ratio = page.scale_factor(x) / np.power(x, 2.0 / 3.0)

    np.testing.assert_allclose(ratio, limit * np.exp(slope * x), rtol=1e-6)
    assert ratio[0] == pytest.approx(limit, rel=1e-5)
    # It really is a limit: the deviation shrinks with x.
    assert abs(ratio[0] - limit) < abs(ratio[-1] - limit)


# --------------------------------------------------------------------------
# 2. agreement with the legacy implementations
# --------------------------------------------------------------------------

LEGACY_CORE = Path(__file__).resolve().parent.parent / "legacy" / "s21_page_tau_exact_core.py"


def _exec_legacy_page_functions(p_age: float, eta: float) -> dict:
    """Pull the original PAge functions out of the legacy file and run them.

    Executed rather than transcribed, so the comparison is against the actual
    shipped text. Importing the module is not an option -- it pulls in
    matplotlib and builds 200k-node lookups at import time.
    """
    source = LEGACY_CORE.read_text(encoding="utf-8")
    namespace: dict = {"np": np, "PAGE_P_AGE": p_age, "PAGE_ETA": eta}
    for name in (
        "page_scale_factor_from_time_fraction",
        "page_hubble_ratio_from_time_fraction",
    ):
        body = re.search(rf"^def {name}\(.*?\n(?=^def |^#|\Z)", source, re.DOTALL | re.MULTILINE)
        assert body is not None, f"{name} not found in {LEGACY_CORE.name}"
        exec(compile(body.group(0), "<legacy>", "exec"), namespace)
    return namespace


@pytest.mark.regression
def test_matches_the_legacy_core_relations(page):
    """The exact-engine formulas, run from the legacy source, to machine precision."""
    legacy = _exec_legacy_page_functions(page.p_age, page.eta)
    x = np.geomspace(1e-5, 1.0, 5000)
    np.testing.assert_allclose(
        page.scale_factor(x), legacy["page_scale_factor_from_time_fraction"](x), rtol=1e-15
    )
    np.testing.assert_allclose(
        page.hubble_ratio(x), legacy["page_hubble_ratio_from_time_fraction"](x), rtol=1e-15
    )


@pytest.mark.regression
def test_legacy_core_derived_quantities_match(page):
    """p_age and eta agree with the exact engine's own unit conversion.

    The engine went through seconds (H0 / MPC_KM, t0 * SECONDS_PER_GYR); this
    package goes through GYR_PER_INVERSE_H0. Same number, different route.
    """
    mpc_km = 3.0856775814913673e24 / 1.0e5
    seconds_per_gyr = 1.0e9 * 365.25 * 24.0 * 3600.0
    legacy_p_age = (H0 / mpc_km) * (T0 * seconds_per_gyr)
    legacy_eta = 1.0 - 1.5 * legacy_p_age**2 * (1.0 + Q0)
    assert page.p_age == pytest.approx(legacy_p_age, rel=1e-15)
    assert page.eta == pytest.approx(legacy_eta, rel=1e-15)


@pytest.mark.regression
def test_legacy_visualisation_constant_drift_is_bounded(page):
    """The other legacy file hard-coded Gyr_per_H0 = 977.792.

    That is 0.23 ppm off the exact value, so the SED branch and the EBL branch
    were running slightly different cosmologies. The effect is well below
    anything the data can see -- 3.3e-7 in D_L, 7e-7 mag in distance modulus --
    but it is asserted here so that merging the two implementations is recorded
    as removing a hazard rather than fixing a wrong number.
    """
    assert GYR_PER_INVERSE_H0 == pytest.approx(977.792, rel=1e-6)

    drifted = PageCosmology(T0, H0 * (977.792 / GYR_PER_INVERSE_H0), Q0)
    z = PROBE_Z[PROBE_Z > 0.0]
    relative = np.abs(drifted.luminosity_distance(z) / page.luminosity_distance(z) - 1.0)
    assert relative.max() < 1e-5
    magnitudes = 5.0 * np.log10(drifted.luminosity_distance(z) / page.luminosity_distance(z))
    assert np.abs(magnitudes).max() < 1e-4  # vs ~0.1 mag Pantheon+ scatter


# --------------------------------------------------------------------------
# 3. the defaults are converged, and PAge tracks LCDM
# --------------------------------------------------------------------------


@pytest.mark.slow
def test_default_resolution_is_converged():
    """Default grids must agree with far finer ones to better than 1e-7."""
    default = PageCosmology(T0, H0, Q0)
    fine = PageCosmology(T0, H0, Q0, n_time_lookup=1_000_000, n_distance_grid=200_001)
    z = np.geomspace(1e-3, 8.5, 300)
    for quantity in ("hubble_parameter", "comoving_distance"):
        coarse_values = getattr(default, quantity)(z)
        fine_values = getattr(fine, quantity)(z)
        assert np.abs(coarse_values / fine_values - 1.0).max() < 1e-7, quantity


def test_page_tracks_lcdm_for_matched_parameters():
    """PAge approximates flat LCDM to about a percent -- its whole premise.

    t0 and q0 are the exact LCDM values, so nothing is tuned to make this pass.
    """
    h0, omega_m = 70.0, 0.3
    omega_lambda = 1.0 - omega_m
    h0_per_gyr = h0 / GYR_PER_INVERSE_H0
    t0 = (2.0 / (3.0 * h0_per_gyr * math.sqrt(omega_lambda))) * math.asinh(
        math.sqrt(omega_lambda / omega_m)
    )
    q0 = 0.5 * omega_m - omega_lambda

    page = PageCosmology(t0, h0, q0)
    lcdm = FlatLambdaCDM(h0, omega_m)
    z = np.geomspace(0.01, 6.0, 200)
    relative = np.abs(page.luminosity_distance(z) / lcdm.luminosity_distance(z) - 1.0)
    assert relative.max() < 0.02


def test_lcdm_matches_analytic_hubble_parameter():
    lcdm = FlatLambdaCDM(70.0, 0.3)
    z = np.array([0.0, 1.0, 3.0, 6.0])
    expected = 70.0 * np.sqrt(0.3 * (1.0 + z) ** 3 + 0.7)
    np.testing.assert_allclose(lcdm.hubble_parameter(z), expected, rtol=1e-15)


def test_s21_fiducial_is_the_published_cosmology():
    fid = s21_fiducial()
    assert fid.h0 == 70.0
    assert fid.omega_m == 0.3


# --------------------------------------------------------------------------
# behaviour at the edges
# --------------------------------------------------------------------------


def test_queries_beyond_z_max_raise_rather_than_extrapolate(page):
    """The legacy code clipped, so an out-of-range query returned a plausible number."""
    with pytest.raises(ValueError, match="z_max"):
        page.comoving_distance(page.z_max + 1.0)
    # The boundary itself must work: sqrt(z_max)**2 lands a couple of ulp high.
    assert np.isfinite(page.comoving_distance(page.z_max))


@pytest.mark.parametrize(
    ("t0", "h0", "q0"),
    [(0.0, H0, Q0), (-1.0, H0, Q0), (T0, 0.0, Q0), (T0, -5.0, Q0), (float("nan"), H0, Q0)],
)
def test_unphysical_parameters_raise(t0, h0, q0):
    with pytest.raises(ValueError):
        PageCosmology(t0, h0, q0)


@pytest.mark.parametrize(("t0", "h0", "q0"), [(20.0, 100.0, -5.0), (30.0, 150.0, -8.0)])
def test_non_monotonic_scale_factor_raises(t0, h0, q0):
    """Some parameter combinations make a(x) non-monotonic.

    Then a(x) = 1/(1+z) has no inverse and the expansion history is not usable
    -- which the constructor must say, rather than silently returning garbage
    from a lookup built on a non-monotonic table.
    """
    with pytest.raises(ValueError, match="monotonic"):
        PageCosmology(t0, h0, q0)


def test_instances_are_value_objects(page):
    assert page == PageCosmology(T0, H0, Q0)
    assert hash(page) == hash(PageCosmology(T0, H0, Q0))
    assert page != PageCosmology(T0, H0 + 0.1, Q0)
    assert page != s21_fiducial()


def test_instances_are_immutable(page):
    """What makes an instance safe to share between processes and cache on.

    Every route in is closed, including setting an attribute nobody declared:
    the class carries __slots__ all the way up, so instances have no __dict__.
    """
    assert not hasattr(page, "__dict__")
    for name in ("h0", "_h0", "some_new_attribute"):
        with pytest.raises(AttributeError, match="immutable"):
            setattr(page, name, 100.0)
    with pytest.raises(AttributeError, match="immutable"):
        del page._h0
    assert page.h0 == H0


def test_parameter_independent_arrays_are_shared_not_rebuilt():
    """The x grid and x^(2/3) do not depend on (t0, H0, q0).

    Recomputing them was half the 1.89 ms an instance used to cost, which an
    MCMC over the background pays once per proposal.
    """
    from cosmoebl.cosmology.page import _time_nodes

    first_nodes, first_power = _time_nodes(1000)
    second_nodes, second_power = _time_nodes(1000)
    assert first_nodes is second_nodes
    assert first_power is second_power
    # Shared means a caller must not be able to corrupt them.
    assert not first_nodes.flags.writeable
    assert not first_power.flags.writeable


def test_caching_the_grids_changes_no_result():
    """Two instances built back to back must agree exactly, not approximately."""
    a = PageCosmology(T0, H0, Q0)
    b = PageCosmology(T0, H0, Q0)
    z = np.geomspace(1e-3, 8.0, 200)
    for quantity in ("hubble_parameter", "comoving_distance", "luminosity_distance"):
        np.testing.assert_array_equal(getattr(a, quantity)(z), getattr(b, quantity)(z))
