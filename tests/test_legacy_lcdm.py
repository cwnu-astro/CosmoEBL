"""Model selection must reach the likelihood, opacity, GUI and sampled columns."""

from __future__ import annotations

import importlib.util
import sys
from dataclasses import replace

import numpy as np
import pytest

from cosmoebl.legacy_compat.config import LegacyFitConfig, load_legacy_fit_config
from cosmoebl.legacy_compat.lcdm import FlatLCDM, LcdmOpacity
from cosmoebl.legacy_compat.parameters import (
    initialise_walkers_joint,
    load_legacy_priors,
    parameter_names,
)
from cosmoebl.legacy_compat.runner import _reference_directory
from cosmoebl.legacy_compat.visualization import save_visual_initial_parameters


@pytest.mark.parametrize("model", ["LCDM", "ΛCDM", "lcdm", "PAge"])
def test_model_configuration_roundtrip(tmp_path, model):
    path = tmp_path / "run.yaml"
    path.write_text(f"model: {model}\n", encoding="utf-8")
    config = load_legacy_fit_config(path)
    expected = "PAge" if model == "PAge" else "LCDM"
    assert config.model == expected
    assert tuple(config.resolved_priors.names) == parameter_names(expected)
    path.write_text(config.to_yaml(), encoding="utf-8")
    restored = load_legacy_fit_config(path)
    assert restored.model == expected
    assert restored.overrides() == config.overrides()


@pytest.mark.parametrize(
    "text",
    [
        "model: unknown",
        "model: LCDM\nparameters: {t0: {init: 13.7}}",
        "model: PAge\nparameters: {Om0: {init: 0.3}}",
        "model: LCDM\nvisualization: {parameters: [q0]}",
        "model: LCDM\nparameters: {Om0: {prior: [-0.1, 1.2]}}",
    ],
)
def test_invalid_model_parameters_are_rejected(tmp_path, text):
    path = tmp_path / "invalid.yaml"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError):
        load_legacy_fit_config(path)


def test_lcdm_sampler_and_saved_gui_dimensions(tmp_path):
    priors = load_legacy_priors(model="LCDM")
    assert len(priors) == 17
    config = LegacyFitConfig(model="LCDM", walkers=36, visualization_parameters=("H0", "Om0"))
    with pytest.raises(ValueError, match="ndim"):
        replace(config, walkers=34)
    positions = initialise_walkers_joint(
        priors.initial, np.random.default_rng(42), priors=priors, n_walkers=36
    )
    assert positions.shape == (36, 17)
    base = tmp_path / "base.yaml"
    base.write_text(config.to_yaml(), encoding="utf-8")
    saved = save_visual_initial_parameters(
        tmp_path / "saved.yaml",
        base_configuration=base,
        values={"H0": 71, "Om0": 0.32},
        visible_parameters=("H0", "Om0"),
    )
    again = load_legacy_fit_config(saved)
    assert again.model == "LCDM"
    assert again.resolved_priors["Om0"].initial == 0.32
    assert set(again.resolved_priors.names).isdisjoint({"t0", "q0"})


@pytest.fixture
def lcdm_driver(monkeypatch):
    pytest.importorskip("agnpy")
    monkeypatch.setenv("COSMOEBL_MODEL", "LCDM")
    monkeypatch.setenv("SHOW_INTERACTIVE_PREFIT_GUI", "0")
    monkeypatch.setenv("MPLBACKEND", "Agg")
    monkeypatch.delenv("COSMOEBL_LEGACY_OVERRIDES", raising=False)
    monkeypatch.delenv("GUI_PARAMETER_NAMES", raising=False)
    monkeypatch.syspath_prepend(str(_reference_directory()))
    path = _reference_directory() / "PAge_SED_EBL_visualization_on.py"
    spec = importlib.util.spec_from_file_location("_lcdm_test_driver", path)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    return module


def test_real_driver_samples_two_cosmology_coordinates(lcdm_driver):
    m = lcdm_driver
    assert tuple(m.JOINT_PARAM_NAMES) == parameter_names("LCDM")
    assert m.NDIM_JOINT == 17
    assert m.GUI_PARAMETER_NAMES == m.JOINT_PARAM_NAMES[-10:]
    assert m._GUI_ALL_PARAMETER_NAMES == m.JOINT_PARAM_NAMES
    background, sed = m.split_joint_theta(m.JOINT_INIT)
    assert background.shape == (7,)
    assert sed.shape == (9,)
    model = m.build_page_from_joint(m.JOINT_INIT)
    assert isinstance(model, FlatLCDM)
    assert model.H0 == 70 and model.Om0 == 0.3
    assert m.in_prior_free_cosmo(background)
    np.testing.assert_array_equal(m.repair_joint_theta(m.JOINT_INIT), m.JOINT_INIT)
    # Low-energy mask must dispatch without touching PAge-only attributes.
    np.testing.assert_array_equal(m.evaluate_exact_s21_tau(model, [1e-4], 1.0), [0.0])


def opacity(engine, mode="exact_linear_response"):
    return LcdmOpacity(
        {
            "EXACT_EBL_ENGINE": engine,
            "EXACT_EBL_SETTINGS": {"redshift_step": 0.25, "ebl_integration": 60, "n_mu": 8},
            "EXACT_EBL_MIN_ENERGY_TEV": 1e-3,
            "S21_UNCERTAINTY_MODE": mode,
            "S21_UNCERTAINTY_TAU_FLOOR": 1e-10,
            "EXACT_EBL_CACHE_SIZE": 16,
        }
    )


@pytest.mark.slow
@pytest.mark.regression
@pytest.mark.parametrize("h0,om", [(70, 0.3), (63, 0.42)])
def test_lcdm_opacity_against_supplied_reference(h0, om):
    model = FlatLCDM(h0, om)
    energy = np.geomspace(0.002, 20, 12)
    reference = opacity("legacy").evaluate(model, energy, 1.6772, uncertainty=True)
    packaged = opacity("packaged").evaluate(model, energy, 1.6772, uncertainty=True)
    # Measured on these grids: max relative residual 1.36e-9 (tau), 1.11e-9 (sigma).
    for actual, expected in zip(packaged, reference, strict=True):
        np.testing.assert_allclose(actual, expected, rtol=1e-8, atol=0)


def test_lcdm_fractional_reference_uses_new_central_tau():
    engine = opacity("packaged", "reference_fractional")
    energies = np.array([0.0001, 0.1, 1.0])
    first = FlatLCDM(70, 0.3)
    second = FlatLCDM(63, 0.42)
    tau0, sigma0 = engine.evaluate(first, energies, 0.3, uncertainty=True)
    tau, sigma = engine.evaluate(second, energies, 0.3, uncertainty=True)
    np.testing.assert_array_equal(tau, engine.evaluate(second, energies, 0.3))
    np.testing.assert_allclose(sigma[1:] / tau[1:], sigma0[1:] / tau0[1:])
    assert tau[0] == sigma[0] == 0
    assert not np.allclose(tau[1:], tau0[1:])


@pytest.mark.parametrize("model", ["PAge", "LCDM"])
@pytest.mark.parametrize(
    "relative_path,sed_only",
    [
        ("configs/legacy_fit.yaml", True),
        ("site/public/downloads/tutorials/legacy_fit.yaml", False),
    ],
)
def test_example_switch_needs_only_model_key(tmp_path, model, relative_path, sed_only):
    import re
    from pathlib import Path

    from cosmoebl.legacy_compat.parameters import LEGACY_SED_NAMES

    source = Path(__file__).resolve().parents[1] / relative_path
    path = tmp_path / "example.yaml"
    path.write_text(
        re.sub(
            r"^model:.*$",
            f"model: {model}",
            source.read_text(encoding="utf-8"),
            count=1,
            flags=re.MULTILINE,
        ),
        encoding="utf-8",
    )
    config = load_legacy_fit_config(path)
    expected = (*LEGACY_SED_NAMES, "delta_comp") if sed_only else parameter_names(model)
    assert config.visualization_parameters == expected
    assert tuple(config.resolved_priors.names) == parameter_names(model)
    assert config.resolved_priors["H0"].initial == (69.1 if model == "PAge" else 70.0)


def test_model_blocks_reject_duplicate_cosmology_parameters(tmp_path):
    path = tmp_path / "duplicate.yaml"
    path.write_text(
        "model: LCDM\ncosmology:\n  LCDM:\n    H0: {init: 70}\nparameters:\n  H0: {init: 65}\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="twice"):
        load_legacy_fit_config(path)


def test_lcdm_fit_statistics_count_only_active_coordinates(lcdm_driver):
    _, _, table = lcdm_driver.build_map_fit_statistics_tables({}, -1.0)
    assert list(table.N_free_parameters) == [17, 10, 2, 3, 6]


def test_background_and_intrinsic_sed_match_supplied_script(lcdm_driver):
    """Frozen evaluations from S2-ΛCDM+SED+EBL.py, with its source hash recorded."""
    import json
    from pathlib import Path

    reference = json.loads(
        (Path(__file__).parent / "fixtures/lcdm_reference.json").read_text(encoding="utf-8")
    )
    for case in reference["cases"]:
        model = FlatLCDM(case["H0"], case["Om0"])
        np.testing.assert_allclose(model.Hz(case["z"]), case["Hz"], rtol=1e-12)
        np.testing.assert_allclose(model.dL(case["z"]), case["dL"], rtol=1e-12)
        actual = lcdm_driver.evaluate_sed_with_page(
            np.asarray(case["sed_theta"]), model, np.asarray(case["energy_eV"])
        )
        # Bit-identical on Linux CI; on Windows (local and CI, 2026-11-09) 6 of
        # the 17 points differ by up to 7.2e-11 relative, platform roundoff in
        # the SED integrals. 1e-9 keeps a >10x margin over that and is still
        # far below anything a changed formula or constant would produce.
        np.testing.assert_allclose(actual, case["sed"], rtol=1e-9, atol=0)


def test_lcdm_reference_core_is_unchanged():
    import hashlib

    path = _reference_directory() / "s21_lcdm_tau_exact_core.py"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == (
        "3025d14351fa041eb613653c255e582488e982df3b435a12203a1baeaad514b8"
    )


def test_gui_save_accepts_model_switching_template(tmp_path):
    from pathlib import Path

    base = Path(__file__).resolve().parents[1] / "configs/legacy_fit.yaml"
    saved = save_visual_initial_parameters(
        tmp_path / "saved.yaml",
        base_configuration=base,
        values={"H0": 72.0},
        visible_parameters=("H0",),
    )
    config = load_legacy_fit_config(saved)
    assert config.resolved_priors["H0"].initial == 72.0
    assert "cosmology:" not in saved.read_text(encoding="utf-8")
