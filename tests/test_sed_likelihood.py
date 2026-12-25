"""The BL Lac SED term, and the two ways it can get an optical depth."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("agnpy")

from cosmoebl.cosmology import FlatLambdaCDM, PageCosmology
from cosmoebl.ebl import OpacityEmulator, PageBounds
from cosmoebl.likelihood import (
    EmulatedOpacity,
    ExactOpacity,
    JointLikelihood,
    Likelihood,
    OpacitySource,
    SedLikelihood,
    load_sed,
)

T0, H0, Q0 = 13.72, 69.1, -0.471
REDSHIFT = 1.6772
SSC_VALUES = [-5.885, 2.558, 0.645, 4.253, 1.631, 7.295, 29.005, -0.584, 16.7]

SED_CSV = (
    Path(__file__).resolve().parent.parent
    / "legacy"
    / "example_sed"
    / "FL16Y J0159.5+1046_fit_data.csv"
)


@pytest.fixture(scope="module")
def cosmology() -> PageCosmology:
    return PageCosmology(T0, H0, Q0)


@pytest.fixture(scope="module")
def data():
    if not SED_CSV.exists():
        pytest.skip("example SED not available")
    return load_sed(SED_CSV, source_name="FL16Y J0159.5+1046", redshift=REDSHIFT)


@pytest.fixture(scope="module")
def likelihood(data):
    return SedLikelihood(data, ExactOpacity(accuracy="quick"))


@pytest.fixture(scope="module")
def parameters(likelihood):
    return dict(zip(likelihood.parameter_names, [*SSC_VALUES, 0.0], strict=True))


# --------------------------------------------------------------------------
# loading
# --------------------------------------------------------------------------


def test_detections_and_upper_limits_are_kept_apart(data):
    assert data.n_points == 74
    assert data.upper_limit_energy_ev.size == 4
    assert np.all(data.flux_error > 0.0)
    assert np.all(np.diff(data.energy_ev) >= 0.0)


def test_energy_comes_from_the_frequency_column(data):
    """h nu, not whatever an energy column happens to say."""
    assert data.energy_tev.max() == pytest.approx(data.energy_ev.max() / 1e12)
    assert 0.5 < data.energy_tev.max() < 1.0  # this source reaches ~600 GeV


def test_the_upper_limit_flag_is_honoured(tmp_path):
    """The hazard the original loader had.

    It decided detection purely on ``err_flux > 0``, so a catalogue quoting an
    upper limit *with* an error would have been fitted as a real measurement.
    """
    csv = tmp_path / "flagged.csv"
    csv.write_text(
        "freq.,flux,err_flux,is_upper\n"
        "1e9,1e-13,1e-14,False\n"
        "1e15,2e-13,2e-14,False\n"
        "1e25,9e-13,3e-14,True\n",  # a limit that also carries an error
        encoding="utf-8",
    )
    loaded = load_sed(csv, source_name="synthetic", redshift=1.0)
    assert loaded.n_points == 2
    assert loaded.upper_limit_energy_ev.size == 1
    assert 9e-13 not in loaded.flux


def test_a_file_with_no_detections_is_an_error(tmp_path):
    csv = tmp_path / "limits_only.csv"
    csv.write_text("freq.,flux,err_flux,is_upper\n1e9,1e-13,0.0,True\n", encoding="utf-8")
    with pytest.raises(ValueError, match="no detections"):
        load_sed(csv, source_name="synthetic", redshift=1.0)


# --------------------------------------------------------------------------
# the model and the likelihood
# --------------------------------------------------------------------------


def test_it_satisfies_the_likelihood_protocol(likelihood):
    assert isinstance(likelihood, Likelihood)
    assert likelihood.parameter_names[-1] == "delta_comp"
    assert len(likelihood.parameter_names) == 10


def test_model_flux_is_the_attenuated_intrinsic_spectrum(likelihood, cosmology, parameters):
    from cosmoebl.sed import SscParameters, intrinsic_sed

    model, tau_effective, _ = likelihood.model_flux(cosmology, parameters)
    intrinsic = intrinsic_sed(
        SscParameters.from_vector(SSC_VALUES),
        cosmology,
        REDSHIFT,
        likelihood.data.energy_ev,
    )
    np.testing.assert_allclose(model, intrinsic * np.exp(-tau_effective), rtol=1e-12)


def test_delta_comp_scales_the_optical_depth(likelihood, cosmology, parameters):
    _, base_tau, base_sigma = likelihood.model_flux(cosmology, parameters)
    _, scaled_tau, scaled_sigma = likelihood.model_flux(
        cosmology, {**parameters, "delta_comp": -0.5}
    )
    np.testing.assert_allclose(scaled_tau, 0.5 * base_tau, rtol=1e-12)
    np.testing.assert_allclose(scaled_sigma, 0.5 * base_sigma, rtol=1e-12)


def test_the_optical_depth_reaches_the_expected_scale(likelihood, cosmology, parameters):
    """At z ~ 1.68 the TeV sky is essentially closed, which is what makes
    delta_comp such a strong lever on the highest-energy points."""
    result = likelihood(cosmology, parameters)
    assert 10.0 < result.diagnostics["tau_max"] < 20.0
    assert result.diagnostics["transmission_min"] < 1e-4


def test_negative_delta_comp_lowers_the_chi_square(likelihood, cosmology, parameters):
    """On this source less absorption fits better.

    Asserted as behaviour of the likelihood. Whether the EBL, a missing
    emission component or the highest-energy points are responsible is not
    something it can say.
    """
    chi_squares = [
        likelihood(cosmology, {**parameters, "delta_comp": value}).chi_square
        for value in (0.0, -0.5, -0.9)
    ]
    assert chi_squares[0] > chi_squares[1] > chi_squares[2]


def test_the_s21_uncertainty_enters_the_variance(data, cosmology, parameters):
    """Switching the propagation off must change the likelihood, not just the
    diagnostics."""
    with_errors = SedLikelihood(data, ExactOpacity(accuracy="quick"))
    without = SedLikelihood(data, ExactOpacity(accuracy="quick", propagate_uncertainty=False))
    carried = with_errors(cosmology, parameters)
    ignored = without(cosmology, parameters)

    assert carried.diagnostics["sigma_tau_max"] > 0.0
    assert ignored.diagnostics["sigma_tau_max"] == 0.0
    # Inflating the variance lowers chi-square and raises the normalisation.
    assert carried.chi_square < ignored.chi_square
    assert carried.diagnostics["log_normalisation"] > ignored.diagnostics["log_normalisation"]


def test_the_normalisation_is_not_constant(likelihood, cosmology, parameters):
    """It depends on the model through sigma_tau, so it cannot be dropped.

    The shift is small in absolute terms -- a few thousandths on a total near
    -4380 -- because sigma_tau is only appreciable on the handful of points
    where tau is large; the other seventy are dominated by their quoted flux
    errors. Small is not zero, and a term that moves with the parameters
    belongs in the likelihood.
    """
    a = likelihood(cosmology, parameters).diagnostics["log_normalisation"]
    b = likelihood(cosmology, {**parameters, "delta_comp": -0.8})
    b_value = b.diagnostics["log_normalisation"]
    assert abs(a - b_value) > 1e-4
    # Less absorption means a smaller sigma_tau_eff, hence a tighter variance.
    assert b_value < a
    assert (
        b.diagnostics["sigma_tau_max"]
        < likelihood(cosmology, parameters).diagnostics["sigma_tau_max"]
    )


def test_an_amplitude_below_zero_is_rejected(likelihood, cosmology, parameters):
    result = likelihood(cosmology, {**parameters, "delta_comp": -1.2})
    assert not result.is_valid
    assert "amplitude" in str(result.diagnostics["reason"])


def test_it_composes_with_the_cosmological_terms(likelihood, cosmology, parameters):
    joint = JointLikelihood([likelihood])
    total, parts = joint.evaluate(cosmology, parameters)
    assert math.isfinite(total)
    assert set(parts) == {"sed"}


# --------------------------------------------------------------------------
# the two opacity sources
# --------------------------------------------------------------------------


def test_exact_opacity_caches_identical_requests(data, cosmology, parameters):
    opacity = ExactOpacity(accuracy="quick")
    likelihood = SedLikelihood(data, opacity)
    likelihood(cosmology, parameters)
    assert opacity.n_evaluations == 1
    likelihood(cosmology, {**parameters, "log10_B": -0.6})  # same cosmology and energies
    assert opacity.n_evaluations == 1, "the opacity does not depend on the SSC parameters"


def test_exact_opacity_recomputes_for_a_new_cosmology(data, cosmology, parameters):
    opacity = ExactOpacity(accuracy="quick")
    likelihood = SedLikelihood(data, opacity)
    likelihood(cosmology, parameters)
    likelihood(PageCosmology(T0, H0 + 1.0, Q0), parameters)
    assert opacity.n_evaluations == 2


def test_opacity_sources_satisfy_the_protocol():
    assert isinstance(ExactOpacity(), OpacitySource)


def test_low_energy_points_are_transparent(likelihood, cosmology, parameters):
    """Below 1 GeV there is no EBL photon energetic enough to pair-produce."""
    _, tau, sigma = likelihood.model_flux(cosmology, parameters)
    transparent = likelihood.data.energy_tev < 1e-3
    assert np.any(transparent)
    assert np.all(tau[transparent] == 0.0)
    assert np.all(sigma[transparent] == 0.0)


@pytest.mark.slow
def test_the_emulator_reproduces_the_exact_likelihood(data, parameters):
    """What the emulator costs, measured on the quantity that matters.

    Not the opacity in isolation -- the log-likelihood the sampler actually
    sees, since that is where an interpolation error would do its damage.
    """
    box = PageBounds((13.6, 13.9), (68.5, 69.7), (-0.52, -0.42))
    emulator = OpacityEmulator.build(
        box,
        data.energy_tev[data.energy_tev >= 1e-3],
        z_max=REDSHIFT,
        n_nodes=3,
        accuracy="quick",
    )
    exact_likelihood = SedLikelihood(data, ExactOpacity(accuracy="quick"))
    emulated_likelihood = SedLikelihood(data, EmulatedOpacity(emulator))

    for h0 in (68.7, 69.1, 69.5):
        cosmology = PageCosmology(T0, h0, Q0)
        exact = exact_likelihood(cosmology, parameters)
        emulated = emulated_likelihood(cosmology, parameters)
        assert emulated.value == pytest.approx(exact.value, rel=2e-3), h0


def test_the_emulator_refuses_a_cosmology_it_was_not_trained_on(data, parameters):
    """Silently falling back would put a sampler somewhere nobody computed."""
    box = PageBounds((13.6, 13.9), (68.5, 69.7), (-0.52, -0.42))
    emulator = OpacityEmulator.build(
        box, np.logspace(-3, 0, 4), z_max=REDSHIFT, n_nodes=2, accuracy="quick"
    )
    likelihood = SedLikelihood(data, EmulatedOpacity(emulator))
    result = likelihood(FlatLambdaCDM(70.0, 0.3), parameters)
    assert not result.is_valid
    assert "PAge" in str(result.diagnostics["reason"])
