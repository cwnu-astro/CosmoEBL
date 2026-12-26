"""The legacy-fit configuration, checked against the driver it configures.

Every default in :mod:`cosmoebl.legacy_compat.config` and every number in
the packaged ``priors_legacy.yaml`` also exists as a constant in the reference
driver. Two copies of a number with nothing relating them drift apart, and
nothing detects it because the two live in different files.

So these tests read the driver's own source with :mod:`ast` and compare. They
never import it: that would load six catalogues and build an agnpy model.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("yaml")

from cosmoebl.inference.priors import load_priors
from cosmoebl.legacy_compat import (
    ACCURACY_PRESETS,
    LEGACY_PARAMETER_NAMES,
    PROFILE_PRESETS,
    load_legacy_fit_config,
    load_legacy_priors,
)
from cosmoebl.legacy_compat.config import DATA_FILE_VARIABLES, DEFAULT_DATA_FILES
from cosmoebl.legacy_compat.runner import _reference_directory

REPO_ROOT = Path(__file__).resolve().parent.parent
DRIVER = _reference_directory() / "PAge_SED_EBL_visualization_on.py"


def _driver_tree() -> ast.Module:
    return ast.parse(DRIVER.read_text(encoding="utf-8"))


def _literal(node: ast.AST) -> Any:
    """Evaluate a constant expression, seeing through ``np.array([...])``."""
    if isinstance(node, ast.Call):
        func = node.func
        name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", "")
        if name in {"array", "asarray"} and node.args:
            return _literal(node.args[0])
        raise ValueError(f"not a literal call: {name}")
    return ast.literal_eval(node)


def _module_constants(names: set[str]) -> dict[str, Any]:
    """Top-level assignments whose right-hand side is a literal."""
    found: dict[str, Any] = {}
    for node in _driver_tree().body:
        if not isinstance(node, ast.Assign):
            continue
        for target in node.targets:
            if isinstance(target, ast.Name) and target.id in names:
                try:
                    found[target.id] = _literal(node.value)
                except (ValueError, TypeError):
                    pass
    return found


def _quick_test_block() -> dict[str, dict[str, int]]:
    """The driver's ``if QUICK_TEST: ... else: ...`` sampling shape."""
    for node in _driver_tree().body:
        if (
            isinstance(node, ast.If)
            and isinstance(node.test, ast.Name)
            and node.test.id == "QUICK_TEST"
            and node.orelse
        ):
            branches = {}
            for label, body in (("quick", node.body), ("science", node.orelse)):
                values: dict[str, int] = {}
                for statement in body:
                    if isinstance(statement, ast.Assign) and isinstance(
                        statement.targets[0], ast.Name
                    ):
                        try:
                            values[statement.targets[0].id] = _literal(statement.value)
                        except (ValueError, TypeError):
                            continue
                branches[label] = values
            return branches
    raise AssertionError("the driver no longer has an if QUICK_TEST: / else: block")


def _environment_names() -> set[str]:
    """Every environment variable name the driver reads."""
    names: set[str] = set()
    for node in ast.walk(_driver_tree()):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if isinstance(func, ast.Attribute) and func.attr == "get":
            owner = func.value
            if (
                isinstance(owner, ast.Attribute)
                and owner.attr == "environ"
                and node.args
                and isinstance(node.args[0], ast.Constant)
            ):
                names.add(str(node.args[0].value))
    return names


def _assigned_names() -> set[str]:
    names: set[str] = set()
    for node in _driver_tree().body:
        if isinstance(node, ast.Assign):
            names.update(t.id for t in node.targets if isinstance(t, ast.Name))
        elif isinstance(node, ast.If):
            for statement in [*node.body, *node.orelse]:
                if isinstance(statement, ast.Assign):
                    names.update(t.id for t in statement.targets if isinstance(t, ast.Name))
    return names


# --------------------------------------------------------------------------
# the defaults, against the driver
# --------------------------------------------------------------------------


def test_profile_presets_match_the_driver_sampling_block():
    branches = _quick_test_block()
    mapping = {
        "walkers": "N_WALKERS",
        "burn_in": "N_BURN",
        "steps": "N_STEPS",
        "thin": "THIN",
        "band_samples": "N_BAND_SAMPLES",
        "energy_points_plot": "N_E_PLOT",
        "energy_points_peak": "N_E_PEAK",
    }
    for profile, preset in PROFILE_PRESETS.items():
        for ours, theirs in mapping.items():
            assert preset[ours] == branches[profile][theirs], f"{profile}.{ours}"


def test_walker_trials_match_the_driver_conditional_expression():
    # MAX_INITIAL_RANDOM_TRIALS = 50 if QUICK_TEST else 200
    for node in _driver_tree().body:
        if (
            isinstance(node, ast.Assign)
            and isinstance(node.targets[0], ast.Name)
            and node.targets[0].id == "MAX_INITIAL_RANDOM_TRIALS"
        ):
            expression = node.value
            assert isinstance(expression, ast.IfExp)
            assert PROFILE_PRESETS["quick"]["walker_trials"] == _literal(expression.body)
            assert PROFILE_PRESETS["science"]["walker_trials"] == _literal(expression.orelse)
            return
    raise AssertionError("MAX_INITIAL_RANDOM_TRIALS is gone from the driver")


def test_accuracy_presets_match_the_driver_integration_grids():
    profiles = _module_constants({"EXACT_EBL_PROFILES"})["EXACT_EBL_PROFILES"]
    assert set(profiles) == set(ACCURACY_PRESETS)
    for name, grid in profiles.items():
        preset = ACCURACY_PRESETS[name]
        assert preset["redshift_step"] == grid["redshift_step"], name
        assert preset["integration_points"] == grid["ebl_integration"], name
        assert preset["mu_points"] == grid["n_mu"], name


def test_shipped_priors_match_the_driver_parameter_tables():
    """The packaged `priors_legacy.yaml` against the 18 constants in the driver."""
    constants = _module_constants(
        {
            "COSMO_QSO_INIT",
            "COSMO_QSO_PRIOR_RANGES",
            "COSMO_QSO_SCATTER",
            "SED_INIT",
            "SED_PRIOR_RANGES",
            "COMPLETENESS_DELTA_INIT",
            "COMPLETENESS_DELTA_BOUNDS",
            "COMPLETENESS_DELTA_SCATTER",
        }
    )
    priors = load_legacy_priors()
    background = LEGACY_PARAMETER_NAMES[:8]
    sed_names = LEGACY_PARAMETER_NAMES[8:17]

    for name in background:
        prior = priors[name]
        assert prior.initial == constants["COSMO_QSO_INIT"][name], name
        assert (prior.lower, prior.upper) == tuple(constants["COSMO_QSO_PRIOR_RANGES"][name]), name
        assert prior.walker_scatter == constants["COSMO_QSO_SCATTER"][name], name

    for index, name in enumerate(sed_names):
        prior = priors[name]
        assert prior.initial == constants["SED_INIT"][index], name
        assert (prior.lower, prior.upper) == tuple(constants["SED_PRIOR_RANGES"][name]), name
        # SED_SCATTER = maximum(1e-4 * (upper - lower), 1e-5) in the driver.
        assert prior.walker_scatter == pytest.approx(
            max(1.0e-4 * (prior.upper - prior.lower), 1.0e-5)
        ), name

    completeness = priors["delta_comp"]
    assert completeness.initial == constants["COMPLETENESS_DELTA_INIT"]
    assert (completeness.lower, completeness.upper) == tuple(constants["COMPLETENESS_DELTA_BOUNDS"])
    assert completeness.walker_scatter == constants["COMPLETENESS_DELTA_SCATTER"]


def test_the_general_priors_have_the_same_ranges():
    """`configs/priors.yaml` against the packaged `priors_legacy.yaml`."""
    general, packaged = load_priors(), load_legacy_priors()
    for name in LEGACY_PARAMETER_NAMES:
        assert (general[name].lower, general[name].upper) == (
            packaged[name].lower,
            packaged[name].upper,
        ), name


def test_every_environment_variable_written_is_one_the_driver_reads():
    configuration = load_legacy_fit_config(profile="quick")
    readable = _environment_names() | {"MPLBACKEND", "PYTHONUNBUFFERED", "SSC_SED_PATH"}
    unread = sorted(set(configuration.environment()) - readable)
    assert not unread, f"written but never read by the driver: {unread}"


def test_every_override_names_a_constant_of_the_driver():
    configuration = load_legacy_fit_config(profile="quick")
    assigned = _assigned_names()
    for section, block in configuration.overrides().items():
        unknown = sorted(set(block) - assigned)
        assert not unknown, f"{section}: not constants of the driver: {unknown}"


def test_data_file_variables_are_all_read_by_the_driver():
    readable = _environment_names()
    assert set(DATA_FILE_VARIABLES.values()) <= readable
    assert set(DATA_FILE_VARIABLES) == set(DEFAULT_DATA_FILES)


# --------------------------------------------------------------------------
# reading a file
# --------------------------------------------------------------------------


def test_no_file_means_no_override_document():
    configuration = load_legacy_fit_config(profile="quick")
    assert not configuration.from_file
    assert configuration.walkers == 38
    assert configuration.prefit_runs == 3
    assert configuration.accuracy == "quick"


def test_science_profile_takes_its_sampler_and_grid():
    configuration = load_legacy_fit_config(profile="science")
    assert (configuration.walkers, configuration.burn_in, configuration.steps) == (64, 800, 2000)
    assert configuration.thin == 5
    assert configuration.accuracy == "science"
    assert configuration.mu_points == 24


def test_absent_keys_keep_their_defaults(tmp_path):
    path = tmp_path / "partial.yaml"
    path.write_text("sampler:\n  steps: 11\n", encoding="utf-8")
    configuration = load_legacy_fit_config(path)
    assert configuration.steps == 11
    assert configuration.walkers == 38  # untouched
    assert configuration.prefit_runs == 3
    assert configuration.resolved_priors["H0"].upper == 90.0
    assert configuration.from_file


def test_one_parameter_may_state_one_field(tmp_path):
    path = tmp_path / "one.yaml"
    path.write_text("parameters:\n  H0: {prior: [60.0, 80.0]}\n", encoding="utf-8")
    priors = load_legacy_fit_config(path).resolved_priors
    assert (priors["H0"].lower, priors["H0"].upper) == (60.0, 80.0)
    assert priors["H0"].initial == 69.1  # kept
    assert priors["H0"].walker_scatter == 0.08  # kept: not an SSC parameter
    assert priors["t0"].upper == 15.5  # every other parameter untouched


def test_widening_an_ssc_prior_rescales_its_walker_scatter(tmp_path):
    # The driver derives SSC scatter from the prior width, so a wider prior
    # with no stated scatter must not leave walkers packed in the old ball.
    path = tmp_path / "wide.yaml"
    path.write_text("parameters:\n  delta_D: {prior: [5.0, 105.0]}\n", encoding="utf-8")
    priors = load_legacy_fit_config(path).resolved_priors
    assert priors["delta_D"].walker_scatter == pytest.approx(1.0e-4 * 100.0)


def test_an_init_outside_its_prior_is_refused(tmp_path):
    path = tmp_path / "bad.yaml"
    path.write_text("parameters:\n  H0: {init: 99.0, prior: [60.0, 80.0]}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="outside its prior"):
        load_legacy_fit_config(path)


@pytest.mark.parametrize(
    ("document", "message"),
    [
        ("samplr:\n  steps: 4\n", "unknown key"),
        ("sampler:\n  stpes: 4\n", "unknown key"),
        ("parameters:\n  H0: {prior: [60, 80], scater: 1}\n", "unknown key"),
        ("parameters:\n  H_0: {init: 70}\n", "unknown key"),
        ("sampler:\n  walkers: 20\n", "must exceed"),
        ("opacity:\n  accuracy: fast\n", "opacity.accuracy"),
        ("opacity:\n  uncertainty: {mode: guess}\n", "uncertainty.mode"),
        ("sampler:\n  steps: 0\n", "at least 1"),
        ("source:\n  redshift: 0\n", "must be positive"),
    ],
)
def test_a_bad_file_says_what_is_wrong(tmp_path, document, message):
    path = tmp_path / "bad.yaml"
    path.write_text(document, encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        load_legacy_fit_config(path)


def test_command_line_outranks_the_file_but_leaves_pinned_fields(tmp_path):
    path = tmp_path / "pinned.yaml"
    path.write_text("sampler:\n  walkers: 40\n  steps: 9\n", encoding="utf-8")
    configuration = load_legacy_fit_config(path).with_command_line(profile="science", nm_runs=1)
    assert configuration.profile == "science"
    assert configuration.walkers == 40  # pinned by the file
    assert configuration.steps == 9  # pinned by the file
    assert configuration.burn_in == 800  # not pinned: takes the science preset
    assert configuration.accuracy == "science"
    assert configuration.prefit_runs == 1


def test_zero_prefit_runs_disables_the_prefit_switch():
    configuration = load_legacy_fit_config(profile="quick").with_command_line(nm_runs=0)
    environment = configuration.environment()
    assert environment["AUTO_NM_N_RUNS"] == "0"
    assert environment["RUN_AUTOMATED_NELDERMEAD_PREFIT"] == "0"


def test_the_visualize_flag_outranks_the_file_in_both_directions(tmp_path):
    """`--visualize` and `--no-visualize` decide, whatever the file says.

    A run can enable the window without editing its file, and a file saved
    by the window itself should not force it open on every reuse.
    """
    path = tmp_path / "visual.yaml"
    path.write_text("visualization:\n  enabled: true\n", encoding="utf-8")
    saved = load_legacy_fit_config(path)
    assert saved.visualization_enabled

    assert not saved.with_command_line(visualize=False).visualization_enabled
    assert saved.with_command_line(visualize=None).visualization_enabled
    assert load_legacy_fit_config().with_command_line(visualize=True).visualization_enabled
    assert (
        load_legacy_fit_config()
        .with_command_line(visualize=True)
        .environment()["SHOW_INTERACTIVE_PREFIT_GUI"]
        == "1"
    )


def test_visualization_settings_select_sliders_and_optimizer_parameters(tmp_path):
    path = tmp_path / "visual.yaml"
    path.write_text(
        """visualization:
  enabled: true
  parameters: [log10_k, s, delta_comp]
  nelder_mead_parameters: [log10_k, delta_comp]
  save_file: tuned-initial.yaml
""",
        encoding="utf-8",
    )

    configuration = load_legacy_fit_config(path)

    assert configuration.visualization_enabled
    assert configuration.visualization_parameters == ("log10_k", "s", "delta_comp")
    assert configuration.visualization_save_file == "tuned-initial.yaml"
    environment = configuration.environment()
    assert environment["SHOW_INTERACTIVE_PREFIT_GUI"] == "1"
    assert json.loads(environment["GUI_PARAMETER_NAMES"]) == ["log10_k", "s", "delta_comp"]
    assert "GUI_NM_FIT_PARAMETER_NAMES" not in environment


@pytest.mark.parametrize(
    ("visualization", "message"),
    [
        ("parameters: [unknown]", "visualization.parameters"),
        ("parameters: [s, s]", "duplicate"),
        ("save_file: ../outside.yaml", "inside the output directory"),
    ],
)
def test_invalid_visualization_settings_are_refused(tmp_path, visualization, message):
    path = tmp_path / "bad-visual.yaml"
    path.write_text(f"visualization:\n  {visualization}\n", encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        load_legacy_fit_config(path)


# --------------------------------------------------------------------------
# what the user sees
# --------------------------------------------------------------------------


def test_printed_configuration_reads_back_identically(tmp_path):
    original = load_legacy_fit_config(profile="science")
    path = tmp_path / "printed.yaml"
    path.write_text(original.to_yaml(), encoding="utf-8")
    restored = load_legacy_fit_config(path, profile="science")

    for field in (
        "source_name",
        "redshift",
        "source_class",
        "walkers",
        "burn_in",
        "steps",
        "thin",
        "seed",
        "processes",
        "prefit_enabled",
        "prefit_runs",
        "prefit_maxiter",
        "prefit_maxfev",
        "prefit_adaptive",
        "prefit_xatol",
        "prefit_fatol",
        "walker_trials",
        "visualization_enabled",
        "visualization_parameters",
        "visualization_save_file",
        "accuracy",
        "redshift_step",
        "integration_points",
        "mu_points",
        "min_energy_tev",
        "tau_scale",
        "attenuation",
        "cache_size",
        "propagate_uncertainty",
        "uncertainty_mode",
        "uncertainty_tau_floor",
        "synchrotron_self_absorption",
        "corner_plot",
        "sed_plot",
        "posterior_band",
        "band_samples",
        "energy_points_plot",
        "energy_points_peak",
        "derived_chunk_size",
    ):
        assert getattr(original, field) == getattr(restored, field), field

    before, after = original.resolved_priors, restored.resolved_priors
    for name in LEGACY_PARAMETER_NAMES:
        assert before[name].lower == after[name].lower, name
        assert before[name].upper == after[name].upper, name
        assert before[name].initial == after[name].initial, name
        assert before[name].walker_scatter == pytest.approx(after[name].walker_scatter), name


def test_printed_paths_survive_backslashes(tmp_path):
    """A Windows path in the printed configuration is a path, not an escape.

    `--print-config` wrote double-quoted YAML, where `\\F` is a scanner error,
    so on Windows the printed file could not be read back and neither could
    the legacy_fit_config.yaml written beside every run -- which is what the
    interactive window's Save button builds its output from.
    """
    import yaml

    windows_sed = r"D:\runs\FL16Y_J0159\FL16Y J0159.5+1046_fit_data.csv"
    configuration = load_legacy_fit_config(profile="quick").with_command_line(sed=windows_sed)

    document = yaml.safe_load(configuration.to_yaml())
    assert document["data"]["sed"] == windows_sed

    path = tmp_path / "printed.yaml"
    path.write_text(configuration.to_yaml(), encoding="utf-8")
    assert load_legacy_fit_config(path).sed_path == Path(windows_sed)


def test_generated_default_template_is_the_reference_defaults(tmp_path):
    reference = load_legacy_fit_config(profile="quick")
    path = tmp_path / "defaults.yaml"
    path.write_text(reference.to_yaml(), encoding="utf-8")
    template = load_legacy_fit_config(path)
    assert template.overrides() == reference.overrides()
    assert {k: v for k, v in template.environment().items() if not k.startswith("JOINT_DATA")} == {
        k: v for k, v in reference.environment().items() if not k.startswith("JOINT_DATA")
    }


def test_sed_migration_preserves_paths_and_output_on_yaml_roundtrip(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "run.yaml"
    path.write_text(
        "data:\n  root: inputs\n  sed: 'observations/source.csv'\n"
        "output:\n  directory: 'results/my run'\n",
        encoding="utf-8",
    )
    run = load_legacy_fit_config(path)
    assert run.sed_path == tmp_path / "inputs/observations/source.csv"
    path.write_text(run.to_yaml(), encoding="utf-8")
    saved = load_legacy_fit_config(path)
    assert saved.sed_path == run.sed_path
    assert saved.output_directory == Path("results/my run")
    # Older files keep their working-directory-relative source.sed semantics.
    path.write_text("source:\n  sed: old.csv\ndata:\n  root: inputs\n", encoding="utf-8")
    old = load_legacy_fit_config(path)
    assert old.sed_path == tmp_path / "old.csv"
    path.write_text(old.to_yaml(), encoding="utf-8")
    assert load_legacy_fit_config(path).sed_path == old.sed_path


def test_sed_input_cannot_be_declared_in_two_sections(tmp_path):
    path = tmp_path / "run.yaml"
    path.write_text("source:\n  sed: null\ndata:\n  sed: new.csv\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"data\.sed only"):
        load_legacy_fit_config(path)


def test_cli_print_config_includes_output_override(tmp_path, capsys):
    import yaml

    from cosmoebl.pipeline.cli import main

    path = tmp_path / "run.yaml"
    path.write_text("output:\n  directory: from-yaml\n", encoding="utf-8")
    assert main(["legacy-fit", "--config", str(path), "--print-config", "--out", "from-cli"]) == 0
    assert yaml.safe_load(capsys.readouterr().out)["output"]["directory"] == "from-cli"


def test_old_electron_index_config_loads_and_serializes_as_s(tmp_path):
    path = tmp_path / "old.yaml"
    path.write_text(
        "parameters:\n  p1: {init: 2.6, prior: [1.0, 4.0]}\n"
        "visualization:\n  parameters: [p1, r]\n  nelder_mead_parameters: [p1]\n",
        encoding="utf-8",
    )
    run = load_legacy_fit_config(path)
    assert run.resolved_priors["s"].initial == 2.6
    assert run.visualization_parameters == ("s", "r")
    assert "GUI_NM_FIT_PARAMETER_NAMES" not in run.environment()
    assert "nelder_mead_parameters" not in run.to_yaml()
    assert '"s"' in run.environment()["GUI_PARAMETER_NAMES"]
    assert "p1" not in run.to_yaml()
    path.write_text(run.to_yaml(), encoding="utf-8")
    assert load_legacy_fit_config(path).overrides() == run.overrides()


def test_conflicting_electron_index_names_are_rejected(tmp_path):
    path = tmp_path / "conflict.yaml"
    path.write_text("parameters:\n  p1: {init: 2.6}\n  s: {init: 2.7}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Both p1 and s"):
        load_legacy_fit_config(path)


def test_old_transition_name_roundtrips_as_gamma_0(tmp_path):
    path = tmp_path / "old.yaml"
    path.write_text(
        "parameters:\n  log10_gamma_b: {init: 4.5, prior: [2.0, 7.0]}\n"
        "visualization:\n  parameters: [log10_gamma_b, r]\n",
        encoding="utf-8",
    )
    run = load_legacy_fit_config(path)
    assert run.resolved_priors["log10_gamma_0"].initial == 4.5
    assert run.visualization_parameters == ("log10_gamma_0", "r")
    assert "log10_gamma_b" not in run.to_yaml()
    assert "log10_gamma_b" not in str(run.overrides())
    path.write_text(run.to_yaml(), encoding="utf-8")
    assert load_legacy_fit_config(path).overrides() == run.overrides()


def test_conflicting_transition_names_are_rejected(tmp_path):
    path = tmp_path / "conflict.yaml"
    path.write_text(
        "parameters:\n  log10_gamma_b: {init: 4.5}\n  log10_gamma_0: {init: 4.6}\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Multiple names specify log10_gamma_0"):
        load_legacy_fit_config(path)


@pytest.mark.parametrize("model", ["PAge", "LCDM"])
def test_default_export_omits_initial_spreads_without_changing_them(tmp_path, model):
    path = tmp_path / "run.yaml"
    path.write_text(f"model: {model}\n", encoding="utf-8")
    original = load_legacy_fit_config(path)
    exported = original.to_yaml()
    assert "scatter" not in exported
    path.write_text(exported, encoding="utf-8")
    restored = load_legacy_fit_config(path)
    assert restored.overrides() == original.overrides()


@pytest.mark.parametrize("name,value", [("H0", 0.12), ("delta_D", 0.02)])
def test_custom_initial_spreads_survive_export(tmp_path, name, value):
    path = tmp_path / "run.yaml"
    path.write_text(f"parameters:\n  {name}: {{scatter: {value}}}\n", encoding="utf-8")
    original = load_legacy_fit_config(path)
    path.write_text(original.to_yaml(), encoding="utf-8")
    restored = load_legacy_fit_config(path)
    assert restored.resolved_priors[name].walker_scatter == value
    assert restored.overrides() == original.overrides()


@pytest.mark.parametrize(
    "shipped",
    ["configs/legacy_fit.yaml", "site/public/downloads/tutorials/legacy_fit.yaml"],
)
def test_shipped_configuration_points_at_the_bundled_example(shipped):
    # A new user runs these from a fresh checkout, so a path from someone's own
    # machine (2026-11-09: '/home/user/桌面/...') fails before anything starts.
    import yaml

    root = Path(__file__).resolve().parents[1]
    data = yaml.safe_load((root / shipped).read_text(encoding="utf-8"))["data"]
    assert data.get("root") is None
    sed = Path(data["sed"])
    assert not sed.is_absolute() and not str(sed).startswith(("/", "~"))
    assert (root / sed).is_file()
