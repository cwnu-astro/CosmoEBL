"""Every setting in the YAML file, checked where it lands: the driver.

The rest of the configuration tests check the file is read correctly and that
the names it writes exist on the other side. Neither would notice a setting
that is parsed, written, and then quietly ignored -- which is the failure mode
that matters, because the run still succeeds and the number is just wrong.

So this executes the driver's own configuration block, with a configuration
applied exactly as `legacy-fit` applies it, and reads the constants back out.
The block is taken from the driver's source by :mod:`ast`, not imported: an
import would load six catalogues and build an agnpy model. Statements whose
dependencies are outside the block are skipped, and the default-value test
below is what proves nothing load-bearing was skipped -- if it were, the
defaults would not come out right either.
"""

from __future__ import annotations

import ast
import json
import os
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import pytest

pytest.importorskip("yaml")

from cosmoebl.legacy_compat import LEGACY_PARAMETER_NAMES, load_legacy_fit_config
from cosmoebl.legacy_compat.runner import _reference_directory

DRIVER = _reference_directory() / "PAge_SED_EBL_visualization_on.py"

#: Where the configuration block ends: everything the 18-vector is built from
#: has been assembled by this line.
LAST_STATEMENT = "NDIM_JOINT"


@pytest.mark.parametrize("profile", ["quick", "science"])
@pytest.mark.parametrize("model", ["PAge", "LCDM"])
def test_background_always_disables_the_driver_window(tmp_path, profile, model):
    path = tmp_path / "background.yaml"
    path.write_text(
        f"model: {model}\nprofile: {profile}\nbackground: true\nvisualization:\n  enabled: true\n"
    )
    config = load_legacy_fit_config(path).with_command_line(visualize=True)
    constants = driver_constants(config.environment(), config.overrides(), tmp_path)
    assert constants["SHOW_INTERACTIVE_PREFIT_GUI"] is False


def _configuration_block() -> list[ast.stmt]:
    tree = ast.parse(DRIVER.read_text(encoding="utf-8"))
    body: list[ast.stmt] = []
    for node in tree.body:
        body.append(node)
        if (
            isinstance(node, ast.Assign)
            and isinstance(node.targets[0], ast.Name)
            and node.targets[0].id == LAST_STATEMENT
        ):
            return body
    raise AssertionError(f"{LAST_STATEMENT} is no longer assigned at the top level of the driver")


def driver_constants(
    environment: dict[str, str], overrides: dict[str, Any] | None, tmp_path: Path
) -> dict[str, Any]:
    """Run the driver's configuration block and return its module namespace.

    ``environment`` and ``overrides`` are what
    :meth:`LegacyFitConfig.environment` and :meth:`~LegacyFitConfig.overrides`
    produce, passed the same way ``runner`` passes them.
    """
    namespace: dict[str, Any] = {"os": os, "json": json, "np": np, "__name__": "driver_config"}
    if overrides is not None:
        document = tmp_path / "overrides.json"
        document.write_text(json.dumps(overrides), encoding="utf-8")
        environment = {**environment, "COSMOEBL_LEGACY_OVERRIDES": str(document)}

    skipped = 0
    with patch.dict(os.environ, environment, clear=False):
        for statement in _configuration_block():
            module = ast.Module(body=[statement], type_ignores=[])
            try:
                exec(compile(module, str(DRIVER), "exec"), namespace)
            except Exception:
                # Depends on something outside the configuration block (astropy
                # units, the PAge class, a plotting import). The assertions
                # below fail if anything that mattered went this way.
                skipped += 1
    namespace["_skipped_statements"] = skipped
    return namespace


@pytest.fixture(scope="module")
def defaults(tmp_path_factory) -> dict[str, Any]:
    """The block with no configuration at all: the driver's own constants."""
    return driver_constants({}, None, tmp_path_factory.mktemp("defaults"))


# --------------------------------------------------------------------------
# the block executes, and without a configuration nothing has moved
# --------------------------------------------------------------------------


def test_the_unconfigured_block_is_the_reference_defaults(defaults):
    """No override document means the driver's own numbers, unchanged.

    This is also what says the extraction worked: every one of these comes
    from a different part of the block, so a statement that failed to execute
    would show up here.
    """
    assert defaults["QUICK_TEST"] is True
    assert (defaults["N_WALKERS"], defaults["N_BURN"], defaults["N_STEPS"]) == (38, 2, 4)
    assert defaults["THIN"] == 2
    assert defaults["MAX_INITIAL_RANDOM_TRIALS"] == 50
    assert defaults["EXACT_EBL_PROFILE"] == "quick"
    assert defaults["EXACT_EBL_SETTINGS"] == {
        "redshift_step": 0.08,
        "ebl_integration": 140,
        "n_mu": 12,
    }
    assert defaults["EXACT_EBL_ENGINE"] == "packaged"
    assert defaults["SOURCE_NAME"] == "FL16Y J0159.5+1046"
    assert defaults["REDSHIFT"] == pytest.approx(1.6772)
    assert defaults["COSMO_QSO_PRIOR_RANGES"]["H0"] == (50.0, 90.0)
    assert defaults["SED_PRIOR_RANGES"]["delta_D"] == (5.0, 70.0)
    assert defaults["COMPLETENESS_DELTA_BOUNDS"] == (-0.9, 0.9)
    assert defaults["NDIM_JOINT"] == 18
    assert list(defaults["JOINT_PARAM_NAMES"]) == list(LEGACY_PARAMETER_NAMES)


@pytest.mark.parametrize("name", ["log10_gamma_0", "log10_gamma_b"])
def test_transition_lorentz_factor_reaches_driver_with_paper_name(tmp_path, name):
    path = tmp_path / "transition.yaml"
    path.write_text(
        f"parameters:\n  {name}: {{init: 4.7, prior: [2.5, 6.5]}}\n"
        f"visualization:\n  parameters: [{name}]\n",
        encoding="utf-8",
    )
    run = load_legacy_fit_config(path)
    actual = driver_constants(run.environment(), run.overrides(), tmp_path)
    names = actual["SED_PARAM_NAMES"]
    assert "log10_gamma_b" not in names
    assert actual["SED_INIT"][names.index("log10_gamma_0")] == 4.7
    assert actual["SED_PRIOR_RANGES"]["log10_gamma_0"] == (2.5, 6.5)
    assert actual["GUI_PARAMETER_NAMES"] == ["log10_gamma_0"]


def test_the_default_configuration_changes_nothing(defaults, tmp_path):
    """A generated default YAML must not move a single driver constant."""
    path = tmp_path / "defaults.yaml"
    path.write_text(load_legacy_fit_config().to_yaml(), encoding="utf-8")
    configuration = load_legacy_fit_config(path)
    applied = driver_constants(configuration.environment(), configuration.overrides(), tmp_path)

    for name in ("JOINT_INIT", "JOINT_LOWER", "JOINT_UPPER", "JOINT_SCATTER"):
        np.testing.assert_allclose(applied[name], defaults[name], rtol=0, atol=0, err_msg=name)
    for name in (
        "QUICK_TEST",
        "N_WALKERS",
        "N_BURN",
        "N_STEPS",
        "THIN",
        "MAX_INITIAL_RANDOM_TRIALS",
        "EXACT_EBL_PROFILE",
        "EXACT_EBL_SETTINGS",
        "EXACT_EBL_MIN_ENERGY_TEV",
        "EXACT_EBL_CACHE_SIZE",
        "EBL_TAU_SCALE",
        "SOURCE_NAME",
        "REDSHIFT",
        "S21_UNCERTAINTY_MODE",
        "GUI_NM_MAXITER",
        "GUI_NM_MAXFEV",
        "AUTO_NM_N_RUNS",
    ):
        assert applied[name] == defaults[name], name


# --------------------------------------------------------------------------
# every section, changed and then found on the other side
# --------------------------------------------------------------------------

CONFIGURED = """
profile: science
source:
  name: "TEST J1234.5+6789"
  redshift: 0.77
  class: "FSRQ"
sampler:
  walkers: 44
  burn_in: 7
  steps: 9
  thin: 3
  seed: 1234
  processes: 6
prefit:
  enabled: true
  runs: 2
  maxiter: 111
  maxfev: 222
  adaptive: false
  xatol: 0.011
  fatol: 0.022
  walker_trials: 33
visualization:
  enabled: true
  parameters: [log10_k, s, delta_comp]
  nelder_mead_parameters: [log10_k, delta_comp]
  save_file: tuned-initial.yaml
opacity:
  accuracy: standard
  engine: legacy
  redshift_step: 0.055
  integration_points: 321
  mu_points: 14
  min_energy_tev: 2.0e-3
  tau_scale: 1.5
  attenuation: false
  cache_size: 64
  uncertainty:
    propagate: false
    mode: reference_fractional
    tau_floor: 3.0e-9
sed:
  synchrotron_self_absorption: false
parameters:
  H0: {init: 71.5, prior: [55.0, 85.0], scatter: 0.09}
  delta_D: {prior: [6.0, 66.0]}
  delta_comp: {init: 0.02, prior: [-0.4, 0.4], scatter: 0.03}
output:
  corner_plot: false
  sed_plot: false
  supplementary_files: false
  posterior_band: true
  band_samples: 12
  energy_points_plot: 34
  energy_points_peak: 56
  derived_chunk_size: 78
"""


@pytest.fixture(scope="module")
def configured(tmp_path_factory) -> tuple[Any, dict[str, Any]]:
    directory = tmp_path_factory.mktemp("configured")
    path = directory / "everything.yaml"
    path.write_text(CONFIGURED, encoding="utf-8")
    configuration = load_legacy_fit_config(path)
    return configuration, driver_constants(
        configuration.environment(), configuration.overrides(), directory
    )


@pytest.mark.parametrize(
    ("constant", "expected"),
    [
        # profile
        ("QUICK_TEST", False),
        # source
        ("SOURCE_NAME", "TEST J1234.5+6789"),
        ("REDSHIFT", 0.77),
        ("SOURCE_CLASS", "FSRQ"),
        # sampler
        ("N_WALKERS", 44),
        ("N_BURN", 7),
        ("N_STEPS", 9),
        ("THIN", 3),
        ("RANDOM_SEED_JOINT", 1234),
        ("NPROCESSES", 6),
        # prefit
        ("RUN_AUTOMATED_NELDERMEAD_PREFIT", True),
        ("AUTO_NM_N_RUNS", 2),
        ("GUI_NM_MAXITER", 111),
        ("GUI_NM_MAXFEV", 222),
        ("GUI_NM_ADAPTIVE", False),
        ("GUI_NM_XATOL", 0.011),
        ("GUI_NM_FATOL", 0.022),
        ("SHOW_INTERACTIVE_PREFIT_GUI", True),
        ("GUI_PARAMETER_NAMES", ["log10_k", "s", "delta_comp"]),
        ("GUI_NM_FIT_PARAMETER_NAMES", ["log10_k", "s", "delta_comp"]),
        ("MAX_INITIAL_RANDOM_TRIALS", 33),
        # opacity
        ("EXACT_EBL_PROFILE", "standard"),
        ("EXACT_EBL_ENGINE", "legacy"),
        ("EXACT_EBL_MIN_ENERGY_TEV", 2.0e-3),
        ("EXACT_EBL_CACHE_SIZE", 64),
        ("EBL_TAU_SCALE", 1.5),
        ("USE_EBL_ATTENUATION", False),
        ("PROPAGATE_S21_PHYSICAL_UNCERTAINTY", False),
        ("S21_UNCERTAINTY_MODE", "reference_fractional"),
        ("S21_UNCERTAINTY_TAU_FLOOR", 3.0e-9),
        # sed
        ("USE_SYNCHROTRON_SELF_ABSORPTION", False),
        # output
        ("MAKE_CORNER_PLOT", False),
        ("MAKE_SED_PLOT", False),
        ("WRITE_SUPPLEMENTARY_FILES", False),
        ("MAKE_POSTERIOR_BAND", True),
        ("N_BAND_SAMPLES", 12),
        ("N_E_PLOT", 34),
        ("N_E_PEAK", 56),
        ("DERIVED_POSTERIOR_CHUNK_SIZE", 78),
    ],
)
def test_a_setting_reaches_the_driver(configured, constant, expected):
    _, applied = configured
    actual = applied[constant]
    if isinstance(expected, float):
        assert actual == pytest.approx(expected), constant
    else:
        assert actual == expected, constant


def test_the_integration_grid_reaches_the_driver(configured):
    """The three grid values beat the preset their accuracy name would give."""
    _, applied = configured
    assert applied["EXACT_EBL_SETTINGS"] == {
        "redshift_step": 0.055,
        "ebl_integration": 321,
        "n_mu": 14,
    }


def test_edited_priors_reach_the_joint_vectors(configured):
    """The three edited parameters, read out of the 18-vectors themselves."""
    _, applied = configured
    names = list(applied["JOINT_PARAM_NAMES"])
    lower, upper = applied["JOINT_LOWER"], applied["JOINT_UPPER"]
    initial, scatter = applied["JOINT_INIT"], applied["JOINT_SCATTER"]

    h0 = names.index("H0")
    assert (lower[h0], upper[h0]) == (55.0, 85.0)
    assert initial[h0] == pytest.approx(71.5)
    assert scatter[h0] == pytest.approx(0.09)

    delta_d = names.index("delta_D")
    assert (lower[delta_d], upper[delta_d]) == (6.0, 66.0)
    # No scatter was given, so it follows the new width: 1e-4 x 60.
    assert scatter[delta_d] == pytest.approx(1.0e-4 * 60.0)

    comp = names.index("delta_comp")
    assert (lower[comp], upper[comp]) == (-0.4, 0.4)
    assert initial[comp] == pytest.approx(0.02)
    assert scatter[comp] == pytest.approx(0.03)


def test_the_other_fifteen_parameters_are_untouched(configured, defaults):
    """Editing three priors must not move the other fifteen."""
    _, applied = configured
    names = list(applied["JOINT_PARAM_NAMES"])
    edited = {"H0", "delta_D", "delta_comp"}
    for index, name in enumerate(names):
        if name in edited:
            continue
        for vector in ("JOINT_INIT", "JOINT_LOWER", "JOINT_UPPER", "JOINT_SCATTER"):
            assert applied[vector][index] == defaults[vector][index], f"{vector}[{name}]"


def test_the_vectors_stay_consistent_with_the_tables(configured):
    """JOINT_* is rebuilt from the overridden tables, not left stale."""
    configuration, applied = configured
    names = list(applied["JOINT_PARAM_NAMES"])
    priors = configuration.resolved_priors
    for index, name in enumerate(names):
        assert applied["JOINT_LOWER"][index] == pytest.approx(priors[name].lower), name
        assert applied["JOINT_UPPER"][index] == pytest.approx(priors[name].upper), name
        assert applied["JOINT_INIT"][index] == pytest.approx(priors[name].initial), name
        assert applied["JOINT_SCATTER"][index] == pytest.approx(priors[name].walker_scatter), name


def test_an_override_naming_an_unknown_constant_is_refused(tmp_path):
    """A typo in the override document must not be silently dropped."""
    configuration = load_legacy_fit_config(profile="quick")
    overrides = configuration.overrides()
    overrides["model"]["EXACT_EBL_SETTNIGS"] = {}
    document = tmp_path / "typo.json"
    document.write_text(json.dumps(overrides), encoding="utf-8")

    namespace: dict[str, Any] = {"os": os, "json": json, "np": np}
    environment = {**configuration.environment(), "COSMOEBL_LEGACY_OVERRIDES": str(document)}
    raised = None
    with patch.dict(os.environ, environment, clear=False):
        for statement in _configuration_block():
            try:
                exec(
                    compile(ast.Module(body=[statement], type_ignores=[]), str(DRIVER), "exec"),
                    namespace,
                )
            except KeyError as error:
                raised = error
                break
            except Exception:
                continue
    assert raised is not None, "an unknown constant name was accepted"
    assert "EXACT_EBL_SETTNIGS" in str(raised)


@pytest.mark.parametrize("cli_override", [False, True])
def test_yaml_inputs_visualization_and_output_reach_launched_driver(
    tmp_path, monkeypatch, cli_override
):
    """Exercise the actual CLI and staging; replace only the costly child process."""
    from types import SimpleNamespace

    import yaml

    from cosmoebl.io import provenance
    from cosmoebl.legacy_compat import runner
    from cosmoebl.legacy_compat.config import DATA_FILE_VARIABLES, DEFAULT_DATA_FILES
    from cosmoebl.pipeline.cli import main

    monkeypatch.chdir(tmp_path)
    raw = tmp_path / "inputs"
    raw.mkdir()
    files = {key: f"custom-{name}" for key, name in DEFAULT_DATA_FILES.items()}
    for name in files.values():
        (raw / name).touch()
    sed = raw / "observed SED.csv"
    sed.write_text("selected SED input", encoding="utf-8")
    path = tmp_path / "run.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "data": {"root": "inputs", "sed": sed.name, **files},
                "visualization": {"enabled": True},
                "output": {"directory": "results/from-yaml", "supplementary_files": False},
            }
        ),
        encoding="utf-8",
    )
    expected_out = tmp_path / "results" / ("from-cli" if cli_override else "from-yaml")
    expected_sed = sed
    argv = ["legacy-fit", "--config", str(path)]
    if cli_override:
        expected_sed = tmp_path / "override.csv"
        expected_sed.write_text("CLI input", encoding="utf-8")
        argv += ["--no-visualize", "--out", str(expected_out), "--sed", str(expected_sed)]
    launched = []

    def launch(command, **kwargs):
        env = kwargs["env"]
        launched.append(env)
        assert env["SHOW_INTERACTIVE_PREFIT_GUI"] == ("0" if cli_override else "1")
        staged = Path(env["SSC_SED_PATH"])
        assert staged.parent == expected_out
        assert staged.read_bytes() == expected_sed.read_bytes()
        for key, name in files.items():
            assert Path(env[DATA_FILE_VARIABLES[key]]) == raw / name
        config = load_legacy_fit_config(expected_out / "legacy_fit_config.yaml")
        assert config.output_directory == expected_out
        assert config.sed_path == expected_sed
        assert config.supplementary_files is False
        record = json.loads(
            (expected_out / "legacy_fit_provenance.json").read_text(encoding="utf-8")
        )
        assert set(record["inputs_sha256"]) == {"sed", *files}
        constants = driver_constants(env, config.overrides(), tmp_path)
        assert constants["_explicit_sed_path"] == str(staged)
        assert constants["SHOW_INTERACTIVE_PREFIT_GUI"] is (not cli_override)
        if not cli_override:
            from cosmoebl.legacy_compat.visualization import save_visual_initial_parameters

            target = expected_out / config.visualization_save_file
            assert Path(env["GUI_INITIAL_PARAMETERS_PATH"]) == target
            assert Path(constants["GUI_INITIAL_PARAMETERS_PATH"]) == target
            # The child runs in the repository, which may differ from the
            # directory where the user launched the command. Save must still
            # follow output.directory, including in the reusable YAML.
            with monkeypatch.context() as child:
                child.chdir(kwargs["cwd"])
                saved = save_visual_initial_parameters(
                    constants["GUI_INITIAL_PARAMETERS_PATH"],
                    base_configuration=constants["GUI_BASE_CONFIGURATION_PATH"],
                    values={"s": 2.75},
                    visible_parameters=config.visualization_parameters,
                )
                assert saved == target
                reused = load_legacy_fit_config(saved)
                assert reused.output_directory == expected_out
                assert reused.resolved_priors["s"].initial == 2.75
        for product in runner.legacy_output_manifest(
            expected_out, supplementary_files=False
        ).values():
            product.touch()
        return SimpleNamespace(stdout=[], wait=lambda: 0)

    monkeypatch.setattr(runner, "REQUIRED_MODULES", ())
    monkeypatch.setattr(runner.subprocess, "Popen", launch)
    # Asking git and the platform for the provenance record goes through Popen too.
    monkeypatch.setattr(provenance, "run_provenance", lambda **extra: extra)
    assert main(argv) == 0
    assert len(launched) == 1


def test_one_visual_list_controls_both_driver_lists(tmp_path):
    path = tmp_path / "selected.yaml"
    path.write_text(
        "visualization:\n  enabled: true\n  parameters: [s, log10_B]\n",
        encoding="utf-8",
    )
    run = load_legacy_fit_config(path)
    applied = driver_constants(run.environment(), run.overrides(), tmp_path)
    assert applied["GUI_PARAMETER_NAMES"] == ["s", "log10_B"]
    assert applied["GUI_NM_FIT_PARAMETER_NAMES"] == ["s", "log10_B"]
    assert "nelder_mead_parameters" not in run.to_yaml()


@pytest.mark.parametrize("enabled", [True, False])
def test_supplementary_outputs_roundtrip_and_completion(tmp_path, enabled):
    from dataclasses import replace

    from cosmoebl.legacy_compat.runner import legacy_output_manifest

    config = replace(load_legacy_fit_config(), supplementary_files=enabled)
    path = tmp_path / "saved.yaml"
    path.write_text(config.to_yaml(), encoding="utf-8")
    restored = load_legacy_fit_config(path)
    assert restored.supplementary_files is enabled
    constants = driver_constants(restored.environment(), restored.overrides(), tmp_path)
    assert constants["WRITE_SUPPLEMENTARY_FILES"] is enabled
    excluded = {
        "tau_transmission_csv",
        "chi2_contributions_csv",
        "corner_parameters_csv",
        "sed_fit_statistics_csv",
        "corner_png",
        "sed_corner_png",
        "sed_png",
        "joint_fit_statistics_csv",
    }
    full = legacy_output_manifest(tmp_path)
    selected = legacy_output_manifest(tmp_path, supplementary_files=enabled)
    assert full.keys() - selected.keys() == (set() if enabled else excluded)
    for product in selected.values():
        product.write_bytes(b"output")
    # The reference batch completion check must accept the reduced output set.
    tree = ast.parse(DRIVER.read_text(encoding="utf-8"))
    functions = [
        n
        for n in tree.body
        if isinstance(n, ast.FunctionDef)
        and n.name
        in {
            "_joint_expected_output_files",
            "_joint_done_status",
        }
    ]
    namespace = {
        "Path": Path,
        "QUICK_TEST": True,
        "WRITE_SUPPLEMENTARY_FILES": enabled,
        "MAKE_SED_PLOT": True,
        "MAKE_CORNER_PLOT": True,
    }
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(DRIVER), "exec"), namespace)
    files = namespace["_joint_expected_output_files"](tmp_path, config.source_name)
    complete, _, missing = namespace["_joint_done_status"](files)
    assert complete and not missing


@pytest.mark.parametrize(
    "relative_path,sed_only",
    [
        ("configs/legacy_fit.yaml", True),
        ("site/public/downloads/tutorials/legacy_fit.yaml", False),
    ],
)
def test_example_config_exposes_selected_parameters_in_gui(tmp_path, relative_path, sed_only):
    from cosmoebl.legacy_compat.parameters import LEGACY_SED_NAMES, parameter_names

    config = load_legacy_fit_config(DRIVER.parents[4] / relative_path)
    names = parameter_names(config.model)
    selected = (*LEGACY_SED_NAMES, "delta_comp") if sed_only else names
    assert config.visualization_parameters == selected
    constants = driver_constants(config.environment(), config.overrides(), tmp_path)
    assert constants["GUI_PARAMETER_NAMES"] == list(selected)
    assert constants["GUI_NM_FIT_PARAMETER_NAMES"] == list(selected)
    assert constants["_GUI_ALL_PARAMETER_NAMES"] == list(names)
    assert constants["_unknown_gui_names"] == []
    for i, name in enumerate(constants["JOINT_PARAM_NAMES"]):
        assert constants["JOINT_INIT"][i] == config.resolved_priors[name].initial
        assert constants["JOINT_LOWER"][i] == config.resolved_priors[name].lower
        assert constants["JOINT_UPPER"][i] == config.resolved_priors[name].upper


@pytest.mark.parametrize("model,ndim", [("PAge", 18), ("LCDM", 17)])
def test_model_selection_and_cosmology_overrides_reach_driver(tmp_path, model, ndim):
    path = tmp_path / "model.yaml"
    cosmology = "t0: {init: 14.0}" if model == "PAge" else "Om0: {init: 0.42}"
    path.write_text(
        f"model: {model}\nparameters:\n  H0: {{init: 65.0}}\n  {cosmology}\n",
        encoding="utf-8",
    )
    config = load_legacy_fit_config(path)
    actual = driver_constants(config.environment(), config.overrides(), tmp_path)
    assert actual["COSMOLOGY_MODEL"] == model
    assert actual["NDIM_JOINT"] == ndim
    assert tuple(actual["JOINT_PARAM_NAMES"]) == config.resolved_priors.names
    np.testing.assert_array_equal(actual["JOINT_INIT"], config.resolved_priors.initial)
    np.testing.assert_array_equal(actual["JOINT_LOWER"], config.resolved_priors.lower)
    np.testing.assert_array_equal(actual["JOINT_UPPER"], config.resolved_priors.upper)
