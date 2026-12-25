"""The log-parabolic electron distribution and the Syn+SSC forward model.

The SSA integrand is checked against numerical differentiation rather than
against agnpy or the legacy code, because that is the piece where inheriting
the parent class silently gives a wrong answer and nothing raises.
"""

from __future__ import annotations

import json
import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("agnpy")

import astropy.units as u
from agnpy.spectra import BrokenPowerLaw

from cosmoebl.cosmology import PageCosmology
from cosmoebl.sed import (
    SSC_PARAMETER_NAMES,
    AstropyCosmologyAdapter,
    LogParabolicPowerLaw,
    SscParameters,
    apply_attenuation,
    build_blob,
    intrinsic_sed,
)

T0, H0, Q0 = 13.72, 69.1, -0.471
REDSHIFT = 1.6772

# The initial values of the shipped priors.
THETA = np.array([-5.885, 2.558, 0.645, 4.253, 1.631, 7.295, 29.005, -0.584, 16.7])

REPO_ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def parameters() -> SscParameters:
    return SscParameters.from_vector(THETA)


@pytest.fixture(scope="module")
def cosmology() -> PageCosmology:
    return PageCosmology(T0, H0, Q0)


@pytest.fixture(scope="module")
def distribution() -> LogParabolicPowerLaw:
    return LogParabolicPowerLaw.from_curvature(
        k=1e-5 * u.Unit("cm-3"),
        s=2.558,
        r=0.645,
        gamma_0=10**4.253,
        gamma_min=10**1.631,
        gamma_max=10**7.295,
    )


# --------------------------------------------------------------------------
# the electron distribution
# --------------------------------------------------------------------------


def test_curvature_is_stored_as_agnpys_p2_slot(distribution):
    """``p2`` is plumbing; ``r`` is the physics, and they differ by one."""
    assert distribution.r == pytest.approx(0.645)
    assert float(distribution.p2) == pytest.approx(1.645)


def test_below_the_break_it_is_a_pure_power_law(distribution):
    gamma = np.geomspace(10**2, 10**4.2, 40)
    values = np.asarray(distribution(gamma), dtype=float)
    slope = np.diff(np.log10(values)) / np.diff(np.log10(gamma))
    np.testing.assert_allclose(slope, -2.558, rtol=1e-10)


def test_above_the_break_the_index_steepens_logarithmically(distribution):
    """d ln n / d ln gamma = -s - 2 r log10(gamma/gamma_0)."""
    gamma = np.geomspace(10**4.4, 10**7.0, 60)
    values = np.asarray(distribution(gamma), dtype=float)
    slope = np.diff(np.log10(values)) / np.diff(np.log10(gamma))
    midpoint = np.sqrt(gamma[1:] * gamma[:-1])
    expected = -2.558 - 2.0 * 0.645 * np.log10(midpoint / 10**4.253)
    np.testing.assert_allclose(slope, expected, rtol=1e-4)


def test_it_vanishes_outside_the_lorentz_factor_range(distribution):
    outside = np.array([10**1.0, 10**8.0])
    np.testing.assert_array_equal(np.asarray(distribution(outside), dtype=float), 0.0)


def test_it_is_continuous_at_the_break(distribution):
    gamma_0 = 10**4.253
    below = float(np.asarray(distribution(gamma_0 * (1.0 - 1e-9)), dtype=float))
    above = float(np.asarray(distribution(gamma_0 * (1.0 + 1e-9)), dtype=float))
    assert below == pytest.approx(above, rel=1e-7)


# --------------------------------------------------------------------------
# the SSA integrand -- the piece that fails silently if inherited
# --------------------------------------------------------------------------


def test_ssa_integrand_matches_numerical_differentiation(distribution):
    """It must equal gamma^2 d[n/gamma^2]/dgamma, computed numerically.

    This is the independent check. Nothing here comes from agnpy or from the
    legacy code, so it would catch an error present in both.
    """
    gamma = np.geomspace(10**2.0, 10**7.0, 200)
    step = 1e-5

    def scaled_density(g):
        return np.asarray(distribution(g), dtype=float) / g**2

    numerical = (
        gamma**2
        * (scaled_density(gamma * (1.0 + step)) - scaled_density(gamma * (1.0 - step)))
        / (2.0 * step * gamma)
    )

    analytic = np.asarray(distribution.SSA_integrand(gamma), dtype=float)
    # Skip the two nodes straddling the break, where the second derivative is
    # discontinuous and a centred difference has nothing to converge to.
    away_from_break = np.abs(np.log10(gamma / 10**4.253)) > 0.05
    np.testing.assert_allclose(analytic[away_from_break], numerical[away_from_break], rtol=1e-4)


def test_overriding_the_ssa_integrand_is_load_bearing(distribution):
    """How wrong inheriting agnpy's integrand would be, and where.

    agnpy's BrokenPowerLaw treats the upper branch as a power law of index
    ``p2``, which for this distribution is ``1 + r`` -- a number that is not a
    spectral index at all. Two things must hold:

    * below the break both are the same power law, so they agree exactly;
    * above it the inherited form overstates the integrand by orders of
      magnitude, reaching ~1e7 at gamma_max.

    Nothing raises if the override is dropped. The absorption coefficient just
    comes out wrong.
    """
    arguments = (
        distribution.k,
        distribution.s,
        distribution.p2,
        distribution.gamma_0,
        distribution.gamma_min,
        distribution.gamma_max,
    )

    def ratio_at(log10_gamma):
        gamma = np.atleast_1d(10.0 ** np.asarray(log10_gamma, dtype=float))
        ours = np.asarray(
            LogParabolicPowerLaw.evaluate_SSA_integrand(gamma, *arguments), dtype=float
        )
        inherited = np.asarray(
            BrokenPowerLaw.evaluate_SSA_integrand(gamma, *arguments), dtype=float
        )
        return ours / inherited

    np.testing.assert_allclose(ratio_at([2.0, 3.0, 4.0]), 1.0, rtol=1e-12)

    above = ratio_at([4.5, 5.0, 6.0, 7.0])
    assert np.all(np.diff(above) < 0.0), "the disagreement must grow with gamma"
    assert above[0] < 0.8
    assert above[-1] < 1e-6, f"only {above[-1]:.2g} at gamma = 1e7"


def test_ssa_integrand_is_negative_where_the_distribution_falls(distribution):
    gamma = np.geomspace(10**2.0, 10**7.0, 100)
    integrand = np.asarray(distribution.SSA_integrand(gamma), dtype=float)
    assert np.all(integrand < 0.0)


# --------------------------------------------------------------------------
# parameters and the cosmology adapter
# --------------------------------------------------------------------------


def test_parameter_vector_round_trips(parameters):
    np.testing.assert_array_equal(parameters.as_vector(), THETA)
    assert tuple(parameters.as_dict()) == SSC_PARAMETER_NAMES


def test_parameter_vector_rejects_the_wrong_length():
    with pytest.raises(ValueError, match="Expected 9 parameters"):
        SscParameters.from_vector(THETA[:5])


@pytest.mark.parametrize(
    ("field", "value"),
    [("delta_D", -1.0), ("log10_gamma_min", 8.0), ("s", float("nan"))],
)
def test_unphysical_parameters_are_rejected(parameters, field, value):
    import dataclasses

    broken = dataclasses.replace(parameters, **{field: value})
    with pytest.raises(ValueError):
        broken.validate()


def test_adapter_gives_astropy_the_page_distance(cosmology):
    """agnpy asks astropy for the distance, and astropy wants a Quantity."""
    from astropy.coordinates import Distance

    adapter = AstropyCosmologyAdapter(cosmology)
    quantity = adapter.luminosity_distance(REDSHIFT)
    assert quantity.unit == u.Mpc

    through_astropy = Distance(z=REDSHIFT, cosmology=adapter).to_value(u.Mpc)
    direct = float(cosmology.luminosity_distance(REDSHIFT))
    assert through_astropy == pytest.approx(direct, rel=1e-12)


def test_the_blob_carries_the_page_distance(parameters, cosmology):
    blob = build_blob(parameters, cosmology, REDSHIFT)
    expected_cm = float(cosmology.luminosity_distance(REDSHIFT)) * u.Mpc.to(u.cm)
    assert blob.d_L.to_value(u.cm) == pytest.approx(expected_cm, rel=1e-10)


def test_a_different_cosmology_moves_the_flux_as_one_over_distance_squared(parameters):
    """The only route from the background to the SED, and it is exactly this."""
    near = PageCosmology(T0, H0 + 5.0, Q0)
    far = PageCosmology(T0, H0, Q0)
    energies = np.logspace(0, 6, 12)

    ratio_flux = intrinsic_sed(parameters, near, REDSHIFT, energies) / intrinsic_sed(
        parameters, far, REDSHIFT, energies
    )
    ratio_distance = float(far.luminosity_distance(REDSHIFT)) / float(
        near.luminosity_distance(REDSHIFT)
    )
    np.testing.assert_allclose(ratio_flux, ratio_distance**2, rtol=1e-10)


# --------------------------------------------------------------------------
# the forward model
# --------------------------------------------------------------------------


def test_sed_is_double_humped(parameters, cosmology):
    """The defining shape: synchrotron low, self-Compton high, well separated."""
    energies = np.logspace(-5, 13, 80)
    _, synchrotron, compton = intrinsic_sed(
        parameters, cosmology, REDSHIFT, energies, return_components=True
    )
    synchrotron_peak = energies[np.argmax(synchrotron)]
    compton_peak = energies[np.argmax(compton)]
    assert compton_peak > 1e6 * synchrotron_peak


def test_components_sum_to_the_total(parameters, cosmology):
    energies = np.logspace(0, 10, 20)
    total, synchrotron, compton = intrinsic_sed(
        parameters, cosmology, REDSHIFT, energies, return_components=True
    )
    np.testing.assert_allclose(total, synchrotron + compton, rtol=1e-14)


def test_self_absorption_only_removes_flux_and_only_at_low_energy(parameters, cosmology):
    """SSA is a source-internal transfer effect: it absorbs, never adds."""
    energies = np.logspace(-6, 2, 40)
    with_ssa = intrinsic_sed(parameters, cosmology, REDSHIFT, energies, ssa=True)
    without = intrinsic_sed(parameters, cosmology, REDSHIFT, energies, ssa=False)
    assert np.all(with_ssa <= without * (1.0 + 1e-9))
    assert np.min(with_ssa / without) < 0.9, "SSA should bite somewhere"


def test_attenuation_applies_the_completeness_amplitude():
    intrinsic = np.array([1.0, 1.0, 1.0])
    tau = np.array([0.0, 1.0, 10.0])
    np.testing.assert_allclose(apply_attenuation(intrinsic, tau), np.exp(-tau))
    np.testing.assert_allclose(
        apply_attenuation(intrinsic, tau, delta_comp=-0.5), np.exp(-0.5 * tau)
    )


def test_attenuation_rejects_a_negative_optical_depth_amplitude():
    with pytest.raises(ValueError, match="negative optical-depth amplitude"):
        apply_attenuation(np.ones(3), np.ones(3), delta_comp=-1.5)


def test_attenuation_lever_at_high_optical_depth():
    """Why delta_comp needs reading with care.

    At z ~ 1.68 the ported chain gives tau(1 TeV) ~ 20, so a delta_comp of
    -0.767 raises the predicted flux there by ~1e5-1e6.
    """
    boost = float(
        apply_attenuation(np.array([1.0]), np.array([20.0]), delta_comp=-0.767)[0]
        / apply_attenuation(np.array([1.0]), np.array([20.0]))[0]
    )
    assert 1e5 < boost < 1e8


# --------------------------------------------------------------------------
# fidelity to the legacy engine
# --------------------------------------------------------------------------


@pytest.mark.slow
@pytest.mark.regression
def test_matches_the_legacy_forward_model(tmp_path):
    """Run legacy's evaluate_sed_with_page in a subprocess and compare.

    A subprocess because the legacy module reads its source identity from the
    environment at import time and does a lot of work there; isolating it
    keeps the rest of the suite unaffected.

    It also imports ``sherpa.data.Data1D`` and never uses it -- the name
    appears nowhere else in its 7,140 lines -- which makes a large and
    Windows-hostile package a hard requirement for running any of it. The
    stub below satisfies that import without installing it.
    """
    legacy_dir = REPO_ROOT / "legacy"
    sed_csv = legacy_dir / "example_sed" / "FL16Y J0159.5+1046_fit_data.csv"
    if not sed_csv.exists():
        pytest.skip("legacy example SED not available")

    script = tmp_path / "compare.py"
    script.write_text(
        textwrap.dedent(
            f"""
            import json, sys, types, warnings
            warnings.filterwarnings("ignore")

            stub = types.ModuleType("sherpa.data"); stub.Data1D = object
            package = types.ModuleType("sherpa"); package.data = stub
            sys.modules["sherpa"] = package
            sys.modules["sherpa.data"] = stub

            sys.path.insert(0, {str(legacy_dir)!r})
            import numpy as np
            import PAge_SED_EBL_visualization_on as legacy

            theta = np.array({THETA.tolist()!r})
            energies = np.logspace(-5, 13, 60)
            page = legacy.PAge({T0!r}, {H0!r}, {Q0!r})
            total, syn, ssc = legacy.evaluate_sed_with_page(
                theta, page, energies, return_components=True
            )
            json.dump(
                {{
                    "total": np.asarray(total).tolist(),
                    "syn": np.asarray(syn).tolist(),
                    "ssc": np.asarray(ssc).tolist(),
                    "d_L_mpc": float(page.dL({REDSHIFT!r})),
                    "derived": legacy.compute_derived_physical_quantities(theta),
                }},
                sys.stdout,
            )
            """
        ),
        encoding="utf-8",
    )

    environment = {
        "MPLBACKEND": "Agg",
        "SHOW_INTERACTIVE_PREFIT_GUI": "0",
        "QUICK_TEST": "1",
        "SSC_SOURCE_NAME": "FL16Y J0159.5+1046",
        "SSC_REDSHIFT": str(REDSHIFT),
        "SSC_SED_PATH": str(sed_csv),
        "PATH": "",
        "SYSTEMROOT": "C:\\Windows",
    }
    import os

    completed = subprocess.run(
        [sys.executable, str(script)],
        capture_output=True,
        text=True,
        cwd=str(legacy_dir),
        env={**os.environ, **environment},
        timeout=600,
        check=False,
    )
    if completed.returncode != 0:
        pytest.skip(f"legacy module could not be run here:\n{completed.stderr[-800:]}")

    reference = json.loads(completed.stdout)
    energies = np.logspace(-5, 13, 60)
    cosmology = PageCosmology(T0, H0, Q0)
    total, syn, ssc = intrinsic_sed(
        SscParameters.from_vector(THETA),
        cosmology,
        REDSHIFT,
        energies,
        return_components=True,
    )

    # The only difference between the two implementations is the unit constant
    # this package derives instead of hard-coding: legacy used
    # Gyr_per_H0 = 977.792 against the exact 977.7922216807891. That shifts
    # D_L by 1.8e-7 relative, and since F goes as D_L^-2 the flux shifts by
    # twice that. Asserting the closure means any *other* discrepancy fails.
    distance_ratio = float(cosmology.luminosity_distance(REDSHIFT)) / reference["d_L_mpc"]
    expected_flux_ratio = distance_ratio**-2.0
    assert abs(distance_ratio - 1.0) < 1e-6

    for name, ported in (("total", total), ("syn", syn), ("ssc", ssc)):
        legacy_values = np.asarray(reference[name], dtype=float)
        significant = legacy_values > legacy_values.max() * 1e-12
        ratio = ported[significant] / legacy_values[significant]
        np.testing.assert_allclose(ratio, expected_flux_ratio, rtol=1e-9, err_msg=name)

    # The derived energetics involve no distance at all, so they must agree to
    # the precision of the rest-energy constants -- which this package derives
    # from the particle masses where legacy hard-coded them in erg.
    from cosmoebl.sed import jet_energetics

    ported_derived = jet_energetics(SscParameters.from_vector(THETA)).as_legacy_dict()
    for key, legacy_value in reference["derived"].items():
        assert ported_derived[key] == pytest.approx(legacy_value, rel=1e-10), key


# --------------------------------------------------------------------------
# derived jet energetics
# --------------------------------------------------------------------------


def test_energetics_have_the_expected_signs_and_scales(parameters):
    from cosmoebl.sed import jet_energetics

    energetics = jet_energetics(parameters)
    assert all(value > 0.0 for value in energetics.as_dict().values())
    assert energetics.equipartition_ratio == pytest.approx(
        energetics.electron_energy_density / energetics.magnetic_energy_density
    )
    assert energetics.total_power == pytest.approx(
        energetics.magnetic_power + energetics.electron_power + energetics.proton_power
    )


def test_magnetic_energy_density_is_b_squared_over_eight_pi(parameters):
    from cosmoebl.sed import jet_energetics

    field = 10.0**parameters.log10_B
    assert jet_energetics(parameters).magnetic_energy_density == pytest.approx(
        field**2 / (8.0 * np.pi), rel=1e-14
    )


def test_the_assumed_protons_dominate_the_jet_power(parameters):
    """A leptonic SED says nothing about protons, yet they carry P_jet.

    At these parameters the assumed one-cold-proton-per-electron term is ~93%
    of the total, so a jet power quoted from a leptonic fit is
    largely a statement about that assumption.
    """
    from cosmoebl.sed import jet_energetics

    energetics = jet_energetics(parameters)
    assert energetics.proton_power / energetics.total_power > 0.9

    without_protons = jet_energetics(parameters, protons_per_electron=0.0)
    assert without_protons.proton_power == 0.0
    assert without_protons.total_power < 0.15 * energetics.total_power


def test_jet_power_scales_as_the_square_of_the_radius(parameters):
    import dataclasses

    from cosmoebl.sed import jet_energetics

    bigger = dataclasses.replace(parameters, log10_R=parameters.log10_R + 0.5)
    ratio = jet_energetics(bigger).total_power / jet_energetics(parameters).total_power
    assert ratio == pytest.approx(10.0, rel=1e-12)


def test_energetics_reject_a_non_relativistic_bulk_flow(parameters):
    import dataclasses

    from cosmoebl.sed import jet_energetics

    with pytest.raises(ValueError, match="must exceed 1"):
        jet_energetics(dataclasses.replace(parameters, delta_D=1.0))


@pytest.mark.slow
def test_the_default_integration_resolution_is_converged(parameters):
    """The default must be converged, not merely inherited.

    Trapezoid on a log grid converges as 1/n^2 here. Measured against a
    2e6-node reference at these parameters:

        n =    400   U_e 3.6e-04   n_e 8.1e-04   P_jet 7.8e-04
        n =   1500   U_e 2.5e-05   n_e 5.7e-05   P_jet 5.5e-05   <- default
        n =  20000   U_e 1.4e-07   n_e 3.2e-07   P_jet 3.1e-07

    The legacy code also used 1500, and at 6e-5 that was a fine choice --
    orders of magnitude below the parameter uncertainties it feeds.
    """
    from cosmoebl.sed import jet_energetics

    default = jet_energetics(parameters).as_dict()
    reference = jet_energetics(parameters, n_integration=500_000).as_dict()
    for key, value in default.items():
        assert value == pytest.approx(reference[key], rel=1e-4), key


def test_legacy_column_names_are_preserved(parameters):
    """Downstream tables and plotting scripts key on these."""
    from cosmoebl.sed import jet_energetics

    assert set(jet_energetics(parameters).as_legacy_dict()) == {
        "U_B",
        "U_e",
        "U_e_over_U_B",
        "n_e_total",
        "U_p",
        "P_B",
        "P_e",
        "P_p",
        "P_jet",
    }


@pytest.mark.slow
@pytest.mark.regression
def test_matches_the_legacy_sed_log_likelihood(tmp_path):
    """End to end: legacy ``log_likelihood_sed`` against ``SedLikelihood``.

    The forward model (3.5e-7), tau and sigma_tau (8.4e-9) and the variance
    formula were each checked on their own. This pins the composed number at
    three values of delta_comp, so a change in how the pieces are combined --
    the amplitude on sigma_tau, the model-flux factor in the EBL variance, the
    log-normalisation -- cannot hide between them.

    Both sides run the ``quick`` opacity profile, which is the same
    (redshift_step, n_mu, n_integration) triple in both code bases.
    """
    pytest.importorskip("pandas")
    legacy_dir = REPO_ROOT / "legacy"
    data_dir = REPO_ROOT / "data" / "raw"
    sed_csv = legacy_dir / "example_sed" / "FL16Y J0159.5+1046_fit_data.csv"
    if not sed_csv.exists():
        pytest.skip("legacy example SED not available")
    if not (data_dir / "Hz_data_32points.xlsx").exists():
        pytest.skip("legacy module needs the observational catalogues at import")

    deltas = [0.0, -0.5, 0.3]
    reference_path = tmp_path / "reference.json"
    script = tmp_path / "compare_lnl.py"
    script.write_text(
        textwrap.dedent(
            f"""
            import json, sys, types, warnings
            warnings.filterwarnings("ignore")

            stub = types.ModuleType("sherpa.data"); stub.Data1D = object
            package = types.ModuleType("sherpa"); package.data = stub
            sys.modules["sherpa"] = package
            sys.modules["sherpa.data"] = stub

            sys.path.insert(0, {str(legacy_dir)!r})
            import numpy as np
            import PAge_SED_EBL_visualization_on as legacy

            theta = np.array({THETA.tolist()!r})
            page = legacy.PAge({T0!r}, {H0!r}, {Q0!r})
            sed_data = legacy.load_sed_data({str(sed_csv)!r})
            out = {{}}
            for delta in {deltas!r}:
                lnl, info = legacy.log_likelihood_sed(theta, page, sed_data, delta_comp=delta)
                out[str(delta)] = {{
                    "lnl": float(lnl),
                    "chi2": float(info["chi2_sed"]),
                    "n": int(info["n_sed"]),
                    "tau_max": float(info["tau_max_sed"]),
                    "sigma_tau_max": float(info["sigma_tau_max_sed"]),
                }}
            out["d_L_mpc"] = float(page.dL({REDSHIFT!r}))
            with open({str(reference_path)!r}, "w", encoding="utf-8") as handle:
                json.dump(out, handle)
            """
        ),
        encoding="utf-8",
    )

    environment = {
        "MPLBACKEND": "Agg",
        "SHOW_INTERACTIVE_PREFIT_GUI": "0",
        "QUICK_TEST": "1",
        "EXACT_EBL_PROFILE": "quick",
        "S21_UNCERTAINTY_MODE": "exact_linear_response",
        "SSC_SOURCE_NAME": "FL16Y J0159.5+1046",
        "SSC_REDSHIFT": str(REDSHIFT),
        "SSC_SED_PATH": str(sed_csv),
        "HZ_EXCEL_FILE": str(data_dir / "Hz_data_32points.xlsx"),
        "SYSTEMATICS_FILE": str(data_dir / "data_MM20.dat"),
        "SN_FILE": str(data_dir / "Pantheon+SH0ES.dat"),
        "SN_COV_FILE": str(data_dir / "Pantheon+SH0ES_STAT+SYS.cov"),
        "QUASAR_FILE": str(data_dir / "quasar_lusso2020_real.csv"),
        "PATH": "",
        "SYSTEMROOT": "C:\\Windows",
    }
    import os

    completed = subprocess.run(
        [sys.executable, str(script)],
        capture_output=True,
        text=True,
        cwd=str(legacy_dir),
        env={**os.environ, **environment},
        timeout=900,
        check=False,
    )
    if completed.returncode != 0 or not reference_path.exists():
        pytest.skip(f"legacy module could not be run here:\n{completed.stderr[-800:]}")
    reference = json.loads(reference_path.read_text(encoding="utf-8"))

    from cosmoebl.likelihood import ExactOpacity, SedLikelihood, load_sed

    data = load_sed(sed_csv, source_name="FL16Y J0159.5+1046", redshift=REDSHIFT)
    likelihood = SedLikelihood(data, ExactOpacity(accuracy="quick", z_max=REDSHIFT))
    cosmology = PageCosmology(T0, H0, Q0)
    ssc = dict(zip(SSC_PARAMETER_NAMES, THETA.tolist(), strict=True))

    # The two sides differ by exactly one constant: legacy hard-codes
    # Gyr_per_H0 = 977.792 where this package derives 977.7922216807891. That
    # moves D_L by 1.8e-7, the model flux by 3.5e-7, and tau through H(z) by a
    # comparable relative amount. At the initial parameters the fit is poor
    # (chi-square ~ 1e4 on 74 points), so even a 3.5e-7 model shift moves
    # chi-square by ~1e-2: the first-order change is 2 r dm / sigma^2, and
    # |r|/sigma is ~13 here, not ~1. A first draft of this test guessed "a few
    # 1e-4" and failed by that factor. So the budget is computed at the point
    # under test rather than guessed, and the gap must sit inside it.
    distance_ratio = float(cosmology.luminosity_distance(REDSHIFT)) / reference["d_L_mpc"]
    assert abs(distance_ratio - 1.0) < 1e-6
    flux_shift = abs(distance_ratio**-2.0 - 1.0)
    distance_shift = abs(distance_ratio - 1.0)

    for delta in deltas:
        params = {**ssc, "delta_comp": delta}
        ours = likelihood(cosmology, params)
        theirs = reference[str(delta)]
        assert ours.is_valid, delta
        assert ours.n_points == theirs["n"]

        model, tau_effective, sigma_tau = likelihood.model_flux(cosmology, params)
        assert float(tau_effective.max()) == pytest.approx(theirs["tau_max"], rel=1e-6)
        assert float(sigma_tau.max()) == pytest.approx(theirs["sigma_tau_max"], rel=1e-6)

        variance = data.flux_error**2 + (model * sigma_tau) ** 2
        residual = data.flux - model
        # Per-point relative model shift: the D_L^-2 factor, plus exp(-tau)
        # carrying tau's own shift (bounded generously by 2 tau dD/D).
        model_shift = model * (flux_shift + 2.0 * tau_effective * distance_shift)
        variance_shift = 2.0 * model * sigma_tau**2 * model_shift
        chi2_budget = float(
            np.sum(2.0 * np.abs(residual) * model_shift / variance)
            + np.sum(residual**2 * variance_shift / variance**2)
        )
        lognorm_budget = float(np.sum(variance_shift / variance))
        lnl_budget = 0.5 * (chi2_budget + lognorm_budget)

        chi2_gap = abs(ours.chi_square - theirs["chi2"])
        lnl_gap = abs(ours.value - theirs["lnl"])
        assert chi2_gap <= 3.0 * chi2_budget + 1e-9, (delta, chi2_gap, chi2_budget)
        assert lnl_gap <= 3.0 * lnl_budget + 1e-9, (delta, lnl_gap, lnl_budget)
        # And the budget must itself be small -- this is a constant, not a model.
        assert lnl_gap < 1e-5 * abs(theirs["lnl"]), (delta, lnl_gap)


def test_s_is_the_sampled_index_and_adapts_to_agnpy(parameters, cosmology):
    assert SSC_PARAMETER_NAMES[1] == "s"
    assert parameters.s == THETA[1]
    assert parameters.as_dict()["s"] == THETA[1]
    blob = build_blob(parameters, cosmology, REDSHIFT)
    # The third-party parent still reads its p1 slot; our public property is s.
    assert blob.n_e.s == blob.n_e.p1 == THETA[1]
    assert "s=" in repr(blob.n_e)


def test_gamma_0_adapts_to_agnpy_and_sets_the_normalization(parameters, cosmology):
    assert SSC_PARAMETER_NAMES[3] == "log10_gamma_0"
    assert parameters.as_dict()["log10_gamma_0"] == THETA[3]
    blob = build_blob(parameters, cosmology, REDSHIFT)
    electrons = blob.n_e
    assert electrons.gamma_0 == electrons.gamma_b == 10.0 ** THETA[3]
    np.testing.assert_allclose(electrons(electrons.gamma_0).value, electrons.k.value)
    assert "gamma_0=" in repr(electrons)
