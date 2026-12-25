from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("yaml")

from cosmoebl.inference import SAMPLING_PROFILES
from cosmoebl.legacy_compat import (
    LEGACY_PARAMETER_NAMES,
    NelderMeadSettings,
    in_legacy_prior,
    initialise_walkers_joint,
    legacy_output_manifest,
    load_legacy_priors,
    nelder_mead_prefit,
    repair_joint_theta,
)
from cosmoebl.pipeline import load_configuration

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_legacy_prior_file_is_the_exact_18_parameter_order():
    priors = load_legacy_priors()
    assert priors.names == LEGACY_PARAMETER_NAMES
    assert len(priors) == 18
    assert priors["log10_gamma_min"].lower == 0.0
    assert priors["log10_gamma_min"].upper == 4.0
    assert priors["delta_comp"].walker_scatter == pytest.approx(0.05)


def test_legacy_sampling_profiles_match_reference_thinning():
    quick = SAMPLING_PROFILES["legacy_quick"]
    science = SAMPLING_PROFILES["legacy_science"]
    assert (quick.n_walkers, quick.n_burn, quick.n_steps, quick.thin) == (38, 2, 4, 2)
    assert (science.n_walkers, science.n_burn, science.n_steps, science.thin) == (64, 800, 2000, 5)


def test_legacy_scheme_enables_native_prefit_and_exact_opacity():
    configuration = load_configuration(REPO_ROOT / "configs" / "legacy_joint.yaml")
    assert configuration.sample_cosmology
    assert configuration.likelihoods == ("hz", "sn", "qso", "sed")
    assert configuration.opacity_backend == "exact"
    assert configuration.accuracy == "quick"
    assert configuration.legacy_compatibility
    assert configuration.legacy_settings["nelder_mead_runs"] == 3


def test_repair_joint_theta_restores_gamma_order_and_interiors():
    priors = load_legacy_priors()
    theta = priors.initial.copy()
    theta[priors.names.index("log10_gamma_min")] = 3.9
    theta[priors.names.index("log10_gamma_0")] = 3.0
    theta[priors.names.index("log10_gamma_max")] = 4.05
    theta[0] = priors["t0"].lower

    repaired = repair_joint_theta(theta, priors)
    values = priors.to_dict(repaired)
    assert values["log10_gamma_min"] + 0.15 < values["log10_gamma_0"]
    assert values["log10_gamma_0"] < values["log10_gamma_max"] - 0.15
    assert repaired[0] > priors["t0"].lower
    assert in_legacy_prior(repaired, priors)


def test_legacy_walker_initialisation_makes_38_finite_walkers():
    priors = load_legacy_priors()
    calls = 0

    def log_probability(theta):
        nonlocal calls
        calls += 1
        return (
            -0.5 * float(np.sum((theta - priors.initial) ** 2))
            if in_legacy_prior(theta, priors)
            else -np.inf
        )

    positions = initialise_walkers_joint(
        priors.initial,
        np.random.default_rng(42),
        n_walkers=38,
        priors=priors,
        log_probability=log_probability,
    )
    assert positions.shape == (38, 18)
    assert calls >= 38
    assert all(in_legacy_prior(row, priors) for row in positions)


def test_nelder_mead_prefit_moves_only_the_sed_plus_completeness_block():
    priors = load_legacy_priors()
    centre = priors.initial.copy()
    target = centre.copy()
    varied = [name for name in LEGACY_PARAMETER_NAMES if name not in LEGACY_PARAMETER_NAMES[:8]]
    # Shift the target by a small, valid amount in each of the 10 prefit dimensions.
    for name in varied:
        idx = priors.names.index(name)
        target[idx] += 0.01 * priors[name].width
    target = repair_joint_theta(target, priors)

    def log_sed_posterior(theta):
        # A synthetic quadratic with its maximum at target. The first eight
        # dimensions deliberately do not enter the function.
        delta = theta[8:] - target[8:]
        return -0.5 * float(delta @ delta)

    result = nelder_mead_prefit(
        centre,
        log_sed_posterior,
        priors=priors,
        settings=NelderMeadSettings(n_runs=2, maxiter=300, maxfev=1000),
    )
    np.testing.assert_array_equal(result.theta[:8], centre[:8])
    assert result.final_objective <= result.initial_objective
    assert result.passes_completed == 2


def test_phase1_raw_catalogues_match_recorded_sha256():
    """The catalogues on disk are the versions the analysis used.

    `data/raw/` is not in git -- the Pantheon+ covariance alone is 32 MB -- so
    this skips where they are absent, the way `tests/test_likelihood.py` does.
    `cosmoebl fetch-data` downloads them.
    """
    expected = {}
    for line in (REPO_ROOT / "data" / "raw.sha256").read_text(encoding="utf-8").splitlines():
        digest, name = line.split(maxsplit=1)
        expected[name.lstrip("* ")] = digest
    assert expected

    missing = [name for name in expected if not (REPO_ROOT / "data" / "raw" / name).exists()]
    if missing:
        pytest.skip(f"catalogues not available: {', '.join(missing)}")

    for name, digest in expected.items():
        path = REPO_ROOT / "data" / "raw" / name
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        assert actual == digest


def test_example_fl16y_sed_is_shipped():
    path = REPO_ROOT / "examples" / "FL16Y_J0159" / "FL16Y J0159.5+1046_fit_data.csv"
    assert path.exists()
    text = path.read_text(encoding="utf-8", errors="replace")
    assert "freq" in text.splitlines()[0].lower()
    assert "flux" in text.splitlines()[0].lower()


def test_golden_output_manifest_covers_all_requested_file_types(tmp_path):
    products = legacy_output_manifest(tmp_path, "quick")
    assert len(products) == 19
    assert "fit_parameter_summary_csv" in products
    assert "parameter_summary_csv" not in products
    suffixes = {path.suffix for path in products.values()}
    assert {".csv", ".png", ".pdf", ".txt"} <= suffixes
    assert any("joint_quick_chain.csv" in path.name for path in products.values())
    assert any("joint_sed_ebl_plot_quick.pdf" in path.name for path in products.values())
