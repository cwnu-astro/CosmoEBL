"""The four dataset terms and their composition.

The catalogues are not in the repository (see ``data/README.md``), so the
tests that need them skip when they are absent rather than failing.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from cosmoebl.cosmology import FlatLambdaCDM, PageCosmology
from cosmoebl.likelihood import (
    HubbleLikelihood,
    JointLikelihood,
    Likelihood,
    LogLikelihood,
    QuasarLikelihood,
    SupernovaLikelihood,
    load_hubble_data,
    load_quasar_data,
    load_supernova_data,
)
from cosmoebl.likelihood.hz import HubbleData
from cosmoebl.likelihood.io import invert_covariance

T0, H0, Q0 = 13.72, 69.1, -0.471
NUISANCE = {"MB": -19.377, "delta": 0.2248, "beta": 7.68, "gamma": 0.579, "alpha": 0.672}


@pytest.fixture(scope="module")
def cosmology() -> PageCosmology:
    return PageCosmology(T0, H0, Q0)


def _load_or_skip(loader, *args, **kwargs):
    try:
        return loader(*args, **kwargs)
    except FileNotFoundError as error:
        pytest.skip(f"catalogue not available: {error}")


@pytest.fixture(scope="module")
def hubble():
    return HubbleLikelihood(_load_or_skip(load_hubble_data))


@pytest.fixture(scope="module")
def supernovae():
    return SupernovaLikelihood(_load_or_skip(load_supernova_data))


@pytest.fixture(scope="module")
def quasars():
    return QuasarLikelihood(_load_or_skip(load_quasar_data))


# --------------------------------------------------------------------------
# the result type and composition
# --------------------------------------------------------------------------


def test_a_rejection_carries_its_reason():
    """`-inf` alone never says why a sampler is stalling."""
    rejected = LogLikelihood.rejected("hz", "non-positive H(z)")
    assert not rejected.is_valid
    assert rejected.value == -math.inf
    assert "non-positive" in str(rejected.diagnostics["reason"])


def test_joint_takes_the_union_of_what_its_parts_need(hubble, supernovae, quasars):
    assert HubbleLikelihood.parameter_names == ()
    assert JointLikelihood([hubble]).parameter_names == ()
    assert JointLikelihood([hubble, supernovae]).parameter_names == ("MB",)
    joint = JointLikelihood([hubble, supernovae, quasars])
    assert joint.parameter_names == ("MB", "delta", "beta", "gamma", "alpha")
    assert joint.n_points == hubble.n_points + supernovae.n_points + quasars.n_points


def test_components_satisfy_the_protocol(hubble, supernovae, quasars):
    for component in (hubble, supernovae, quasars):
        assert isinstance(component, Likelihood)


def test_dropping_a_dataset_is_configuration_not_editing(hubble, supernovae, quasars, cosmology):
    """The point of the split: an ablation is a different argument list."""
    everything = JointLikelihood([hubble, supernovae, quasars])
    without_quasars = JointLikelihood([hubble, supernovae])

    full, parts = everything.evaluate(cosmology, NUISANCE)
    reduced, _ = without_quasars.evaluate(cosmology, NUISANCE)
    assert full == pytest.approx(reduced + parts["qso"].value, rel=1e-12)


def test_joint_reports_every_term_not_just_the_sum(hubble, supernovae, cosmology):
    total, parts = JointLikelihood([hubble, supernovae]).evaluate(cosmology, NUISANCE)
    assert set(parts) == {"hz", "sn"}
    assert total == pytest.approx(parts["hz"].value + parts["sn"].value)
    assert all(part.n_points > 0 for part in parts.values())


def test_joint_stops_at_the_first_rejection(hubble, supernovae, cosmology):
    """Later terms can be expensive and the total is already settled."""
    total, parts = JointLikelihood([hubble, supernovae]).evaluate(
        cosmology, {**NUISANCE, "MB": float("nan")}
    )
    assert total == -math.inf
    assert parts["hz"].is_valid
    assert not parts["sn"].is_valid


def test_joint_rejects_duplicate_component_names(hubble):
    with pytest.raises(ValueError, match="unique"):
        JointLikelihood([hubble, hubble])


def test_joint_reports_missing_parameters(hubble, supernovae, cosmology):
    with pytest.raises(KeyError, match="MB"):
        JointLikelihood([hubble, supernovae]).evaluate(cosmology, {})


# --------------------------------------------------------------------------
# H(z)
# --------------------------------------------------------------------------


def test_hubble_split_is_the_published_one(hubble):
    assert hubble.data.redshift_moresco.size == 15
    assert hubble.data.redshift_other.size == 17
    assert hubble.n_points == 32


def test_hubble_chi_square_vanishes_for_a_perfect_fit(hubble, cosmology):
    """Feed the model its own predictions and the chi-square must be zero.

    Catches a sign error or a mismatched redshift ordering, neither of which
    changes the shape of anything else.
    """
    data = hubble.data
    perfect = HubbleData(
        redshift_other=data.redshift_other,
        hubble_other=cosmology.hubble_parameter(data.redshift_other),
        sigma_other=data.sigma_other,
        redshift_moresco=data.redshift_moresco,
        hubble_moresco=cosmology.hubble_parameter(data.redshift_moresco),
        moresco_inverse_covariance=data.moresco_inverse_covariance,
        source="synthetic",
    )
    result = HubbleLikelihood(perfect)(cosmology, {})
    assert result.chi_square == pytest.approx(0.0, abs=1e-18)
    assert result.value == pytest.approx(0.0, abs=1e-18)


def test_hubble_correlated_and_independent_terms_are_reported_separately(hubble, cosmology):
    result = hubble(cosmology, {})
    assert result.chi_square == pytest.approx(
        result.diagnostics["chi2_independent"] + result.diagnostics["chi2_moresco"]
    )


def test_moresco_covariance_is_more_than_its_diagonal(hubble):
    """The systematic terms are fully correlated, so they are off-diagonal."""
    inverse = hubble.data.moresco_inverse_covariance
    covariance = np.linalg.inv(inverse)
    off_diagonal = covariance - np.diag(np.diag(covariance))
    assert np.abs(off_diagonal).max() > 0.0


def test_covariance_inversion_refuses_a_bad_conditioning():
    singular = np.ones((4, 4))
    with pytest.raises(ValueError, match=r"quietly wrong|not symmetric"):
        invert_covariance(singular, label="singular")


# --------------------------------------------------------------------------
# supernovae
# --------------------------------------------------------------------------


def test_supernova_count_after_the_redshift_cut(supernovae):
    assert supernovae.n_points == 1590
    assert supernovae.data.redshift_hubble_diagram.min() >= 0.01


def test_the_two_redshift_convention_is_not_cosmetic(supernovae, cosmology):
    """zHD integrates the expansion history; zHEL sets the (1+z) prefactor.

    They differ per object, so using one for both is a real error. It is small,
    which is exactly why it needs a test rather than a reader's attention.
    """
    data = supernovae.data
    assert not np.allclose(data.redshift_hubble_diagram, data.redshift_heliocentric)

    correct = supernovae.distance_modulus(cosmology)
    naive = (
        5.0
        * np.log10(
            (1.0 + data.redshift_hubble_diagram)
            * cosmology.comoving_distance(data.redshift_hubble_diagram)
        )
        + 25.0
    )
    assert np.abs(correct - naive).max() > 1e-4


def test_absolute_magnitude_shifts_the_residual_by_exactly_itself(supernovae, cosmology):
    """M_B is a pure offset on the distance modulus, hence its degeneracy with H0."""
    base = supernovae(cosmology, {"MB": -19.377})
    shifted = supernovae(cosmology, {"MB": -19.377 + 0.1})
    assert base.chi_square != pytest.approx(shifted.chi_square)

    # Moving M_B and compensating with the same shift in the model must cancel.
    residual = (
        supernovae.data.apparent_magnitude - (-19.377) - supernovae.distance_modulus(cosmology)
    )
    inverse = supernovae.data.inverse_covariance
    assert base.chi_square == pytest.approx(residual @ inverse @ residual, rel=1e-12)


def test_supernova_chi_square_is_sensible(supernovae, cosmology):
    """Around one per degree of freedom at the reference parameters."""
    result = supernovae(cosmology, {"MB": -19.377})
    assert 0.5 < result.reduced_chi_square < 1.5


# --------------------------------------------------------------------------
# quasars
# --------------------------------------------------------------------------


def test_quasars_reach_beyond_the_supernovae(quasars, supernovae):
    """Their whole purpose: distance information where supernovae stop."""
    assert quasars.data.max_redshift > supernovae.data.max_redshift


def test_the_gaussian_normalisation_is_not_constant(quasars, cosmology):
    """It depends on the fitted scatter, so it has to be carried.

    Dropping it would let the fit buy likelihood by inflating ``delta``.
    """
    narrow = quasars(cosmology, {**NUISANCE, "delta": 0.20})
    wide = quasars(cosmology, {**NUISANCE, "delta": 0.40})
    assert narrow.diagnostics["log_normalisation"] != pytest.approx(
        wide.diagnostics["log_normalisation"]
    )
    # Wider scatter lowers the chi-square but costs more normalisation, which
    # is the only thing stopping delta from running away.
    assert wide.chi_square < narrow.chi_square
    assert wide.diagnostics["log_normalisation"] > narrow.diagnostics["log_normalisation"]


def test_a_unit_slope_removes_all_distance_sensitivity(quasars):
    """The distance enters as ``gamma - 1``; at gamma = 1 it drops out entirely."""
    near = PageCosmology(T0, H0 + 10.0, Q0)
    far = PageCosmology(T0, H0 - 10.0, Q0)
    unit_slope = {**NUISANCE, "gamma": 1.0}
    assert quasars(near, unit_slope).chi_square == pytest.approx(
        quasars(far, unit_slope).chi_square, rel=1e-12
    )
    # And with the fitted slope it does depend on the cosmology.
    assert quasars(near, NUISANCE).chi_square != pytest.approx(quasars(far, NUISANCE).chi_square)


@pytest.mark.parametrize(
    ("field", "value"),
    [("delta", 0.0), ("delta", -0.1), ("gamma", 0.0), ("beta", float("nan"))],
)
def test_quasars_reject_unphysical_relation_parameters(quasars, cosmology, field, value):
    result = quasars(cosmology, {**NUISANCE, field: value})
    assert not result.is_valid


# --------------------------------------------------------------------------
# the cosmology really is an argument
# --------------------------------------------------------------------------


def test_the_same_likelihoods_run_under_lcdm(hubble, supernovae, quasars):
    """Nothing in these terms names PAge."""
    lcdm = FlatLambdaCDM(70.0, 0.3)
    total, parts = JointLikelihood([hubble, supernovae, quasars]).evaluate(lcdm, NUISANCE)
    assert math.isfinite(total)
    assert all(part.is_valid for part in parts.values())


# --------------------------------------------------------------------------
# fidelity to the legacy engine
# --------------------------------------------------------------------------


@pytest.mark.slow
@pytest.mark.regression
def test_matches_the_legacy_likelihoods(hubble, supernovae, quasars, cosmology):
    """Chi-squares against the original functions, run in a subprocess.

    The residual is the intentional ``Gyr_per_H0`` correction propagating
    through H(z) and D_L, so the tolerance is set at the 1e-6 that leaves and
    not looser.
    """
    reference = _run_legacy_likelihoods()
    if reference is None:
        pytest.skip("legacy module could not be run here")

    hz_result = hubble(cosmology, NUISANCE)
    sn_result = supernovae(cosmology, NUISANCE)
    qso_result = quasars(cosmology, NUISANCE)

    assert hz_result.diagnostics["chi2_independent"] == pytest.approx(
        reference["chi2_other17"], rel=1e-6
    )
    assert hz_result.diagnostics["chi2_moresco"] == pytest.approx(
        reference["chi2_moresco15"], rel=1e-6
    )
    assert sn_result.chi_square == pytest.approx(reference["chi2_sn"], rel=1e-6)
    assert qso_result.chi_square == pytest.approx(reference["chi2_qso"], rel=1e-6)
    # The normalisation involves no cosmology at all, so it must agree exactly.
    assert qso_result.diagnostics["log_normalisation"] == pytest.approx(
        reference["lognorm_qso"], rel=1e-13
    )


def _run_legacy_likelihoods() -> dict | None:
    import json
    import os
    import subprocess
    import sys
    import tempfile
    import textwrap
    from pathlib import Path

    repo = Path(__file__).resolve().parent.parent
    legacy_dir = repo / "legacy"
    data = repo / "data" / "raw"
    if not (data / "Pantheon+SH0ES_STAT+SYS.cov").exists():
        return None

    script = Path(tempfile.mkdtemp()) / "legacy_likelihoods.py"
    script.write_text(
        textwrap.dedent(
            f"""
            import contextlib, io, json, sys, types, warnings
            warnings.filterwarnings("ignore")
            stub = types.ModuleType("sherpa.data"); stub.Data1D = object
            package = types.ModuleType("sherpa"); package.data = stub
            sys.modules["sherpa"] = package; sys.modules["sherpa.data"] = stub

            sys.path.insert(0, {str(legacy_dir)!r})
            import numpy as np
            with contextlib.redirect_stdout(io.StringIO()):
                import PAge_SED_EBL_visualization_on as legacy
                hz, sn, qso = legacy.load_hz(), legacy.load_sn(), legacy.load_quasar()

            page = legacy.PAge({T0!r}, {H0!r}, {Q0!r})
            _, hsn = legacy.log_likelihood_hz_sn(
                [{T0!r}, {H0!r}, {Q0!r}, {NUISANCE["MB"]!r}], hz, sn
            )
            theta = np.array([
                {T0!r}, {H0!r}, {Q0!r}, {NUISANCE["MB"]!r},
                {NUISANCE["delta"]!r}, {NUISANCE["beta"]!r},
                {NUISANCE["gamma"]!r}, {NUISANCE["alpha"]!r},
            ])
            _, quasar = legacy.log_likelihood_quasar(
                theta, qso, page, legacy.RELATION_CONFIGS["typeI"]
            )
            json.dump({{**{{k: hsn[k] for k in
                ("chi2_other17", "chi2_moresco15", "chi2_sn")}},
                "chi2_qso": quasar["chi2_qso"],
                "lognorm_qso": quasar["lognorm_qso"]}}, sys.stdout)
            """
        ),
        encoding="utf-8",
    )

    environment = {
        **os.environ,
        "MPLBACKEND": "Agg",
        "SHOW_INTERACTIVE_PREFIT_GUI": "0",
        "QUICK_TEST": "1",
        "SSC_SOURCE_NAME": "FL16Y J0159.5+1046",
        "SSC_REDSHIFT": "1.6772",
        "SSC_SED_PATH": str(legacy_dir / "example_sed" / "FL16Y J0159.5+1046_fit_data.csv"),
        "HZ_EXCEL_FILE": str(data / "Hz_data_32points.xlsx"),
        "SYSTEMATICS_FILE": str(data / "data_MM20.dat"),
        "SN_FILE": str(data / "Pantheon+SH0ES.dat"),
        "SN_COV_FILE": str(data / "Pantheon+SH0ES_STAT+SYS.cov"),
        "QUASAR_FILE": str(data / "quasar_lusso2020_real.csv"),
    }
    completed = subprocess.run(
        [sys.executable, str(script)],
        capture_output=True,
        text=True,
        cwd=str(legacy_dir),
        env=environment,
        timeout=900,
        check=False,
    )
    if completed.returncode != 0:
        return None
    return json.loads(completed.stdout)
