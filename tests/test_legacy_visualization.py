from __future__ import annotations

import re
from pathlib import Path

import pytest

yaml = pytest.importorskip("yaml")

from cosmoebl.legacy_compat import load_legacy_fit_config  # noqa: E402
from cosmoebl.legacy_compat.config import VISUALIZATION_PARAMETER_NAMES  # noqa: E402
from cosmoebl.legacy_compat.runner import _reference_directory  # noqa: E402
from cosmoebl.legacy_compat.visualization import (  # noqa: E402
    save_visual_initial_parameters,
)


def test_saved_visual_parameters_are_a_reusable_full_configuration(tmp_path: Path):
    base = tmp_path / "base.yaml"
    base.write_text(
        """profile: science
data:
  root: /catalogues
parameters:
  log10_k: {init: -5.885, prior: [-14.0, 4.0]}
  s: {init: 2.558, prior: [1.0, 4.0]}
visualization:
  enabled: true
  parameters: [log10_k, s]
  nelder_mead_parameters: [log10_k]
  save_file: tuned.yaml
""",
        encoding="utf-8",
    )
    target = tmp_path / "tuned.yaml"

    save_visual_initial_parameters(
        target,
        base_configuration=base,
        values={"log10_k": -4.25, "s": 2.75},
        visible_parameters=("log10_k", "s"),
    )

    saved = yaml.safe_load(target.read_text(encoding="utf-8"))
    assert saved["profile"] == "science"
    assert saved["data"]["root"] == "/catalogues"
    assert saved["parameters"]["log10_k"]["init"] == -4.25
    assert saved["parameters"]["log10_k"]["prior"] == [-14.0, 4.0]
    assert saved["parameters"]["s"]["init"] == 2.75
    assert saved["visualization"] == {
        "enabled": True,
        "parameters": ["log10_k", "s"],
        "save_file": "tuned.yaml",
    }


def test_visual_save_refuses_values_outside_the_configured_parameter_set(tmp_path: Path):
    base = tmp_path / "base.yaml"
    base.write_text("parameters: {}\n", encoding="utf-8")

    with pytest.raises(ValueError, match="unsupported"):
        save_visual_initial_parameters(
            tmp_path / "tuned.yaml",
            base_configuration=base,
            values={"unknown": 70.0},
            visible_parameters=("unknown",),
        )


def test_the_save_button_round_trips_the_run_it_was_opened_from(tmp_path: Path):
    """The whole chain the Save button is: run -> base -> saved -> next run.

    Its base is the `legacy_fit_config.yaml` the runner writes, so this builds
    that file the same way, with a Windows SED path -- a double-quoted path is
    a YAML escape error, which broke this on Windows for every run configured
    with `--sed`.
    """
    windows_sed = r"D:\runs\FL16Y_J0159\FL16Y J0159.5+1046_fit_data.csv"
    run = load_legacy_fit_config(profile="quick").with_command_line(sed=windows_sed, visualize=True)
    base = tmp_path / "legacy_fit_config.yaml"
    base.write_text(run.to_yaml(), encoding="utf-8")

    # What the sliders hold when Save is clicked: every visible parameter,
    # here with one of them moved off its prefit value.
    values = {name: run.resolved_priors[name].initial for name in VISUALIZATION_PARAMETER_NAMES}
    values["log10_B"] = values["log10_B"] + 0.25

    saved = save_visual_initial_parameters(
        tmp_path / run.visualization_save_file,
        base_configuration=base,
        values=values,
        visible_parameters=VISUALIZATION_PARAMETER_NAMES,
    )

    reused = load_legacy_fit_config(saved)
    assert reused.sed_path == Path(windows_sed)
    assert reused.profile == run.profile
    assert reused.visualization_parameters == VISUALIZATION_PARAMETER_NAMES
    assert "nelder_mead_parameters" not in saved.read_text(encoding="utf-8")
    assert reused.resolved_priors["log10_B"].initial == values["log10_B"]
    # The moved slider is the only initial value that changed, and the prior
    # it moves inside is the one the run started with.
    for name in VISUALIZATION_PARAMETER_NAMES:
        if name != "log10_B":
            assert reused.resolved_priors[name].initial == run.resolved_priors[name].initial, name
        assert reused.resolved_priors[name].lower == run.resolved_priors[name].lower, name
        assert reused.resolved_priors[name].upper == run.resolved_priors[name].upper, name


def test_reference_gui_has_four_fitting_and_initialization_buttons():
    driver = (_reference_directory() / "PAge_SED_EBL_visualization_on.py").read_text(
        encoding="utf-8"
    )
    gui = driver[driver.index("def interactive_joint_prefit_gui") :]

    # Read the labels out of the Button() calls themselves. A label that only
    # appears in a comment or a print is not a button, and the order is the
    # order used by the responsive window layout.
    assert re.findall(r'Button\(\s*\w+,\s*"([^"]+)"\s*\)', gui) == [
        "Do Nelder-Mead fit",
        "Reset initial values",
        "Save initial parameters",
        "Save and start run",
    ]
    assert "GUI_PARAMETER_NAMES" in gui
    assert "save_visual_initial_parameters(" in gui
