"""Detached execution must survive its launcher and never open a GUI."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from cosmoebl.legacy_compat import LegacyFitConfig, load_legacy_fit_config, runner
from cosmoebl.pipeline.cli import main


@pytest.mark.parametrize("model", ["PAge", "LCDM"])
def test_background_round_trip_and_visualize_override(tmp_path, model):
    path = tmp_path / "run.yaml"
    path.write_text(f"model: {model}\nbackground: true\nvisualization:\n  enabled: true\n")
    config = load_legacy_fit_config(path).with_command_line(visualize=True)
    assert config.background and not config.visualization_enabled
    assert config.environment()["SHOW_INTERACTIVE_PREFIT_GUI"] == "0"
    path.write_text(config.to_yaml())
    restored = load_legacy_fit_config(path)
    assert restored.background and not restored.visualization_enabled
    assert restored.model == model


@pytest.mark.parametrize("value", ['"false"', "1", "null", "{}"])
def test_background_requires_boolean(tmp_path, value):
    path = tmp_path / "run.yaml"
    path.write_text(f"background: {value}\n")
    with pytest.raises(ValueError, match="background"):
        load_legacy_fit_config(path)


def test_foreground_remains_the_default():
    config = LegacyFitConfig(visualization_enabled=True)
    assert not config.background and config.visualization_enabled


def test_print_config_does_not_launch_background_job(tmp_path, monkeypatch, capsys):
    path = tmp_path / "run.yaml"
    path.write_text("background: true\nvisualization:\n  enabled: true\n")
    monkeypatch.setattr(runner.subprocess, "Popen", lambda *a, **k: pytest.fail("launched"))
    assert main(["legacy-fit", "--config", str(path), "--print-config", "--visualize"]) == 0
    import yaml

    resolved = yaml.safe_load(capsys.readouterr().out)
    assert resolved["background"] is True
    assert resolved["visualization"]["enabled"] is False


def test_cli_reports_started_not_finished(tmp_path, monkeypatch, capsys):
    import cosmoebl.legacy_compat

    path = tmp_path / "run.yaml"
    path.write_text("background: true\nvisualization:\n  enabled: true\n")

    def launch(**kwargs):
        assert kwargs["configuration"].background
        assert not kwargs["configuration"].visualization_enabled
        return runner.LegacyFitArtifacts(
            tmp_path,
            tmp_path / "sed.csv",
            tmp_path / "legacy_fit_console.log",
            {},
            None,
            pid=12345,
        )

    monkeypatch.setattr(cosmoebl.legacy_compat, "run_fl16y_legacy_fit", launch)
    assert main(["legacy-fit", "--config", str(path), "--visualize"]) == 0
    output = capsys.readouterr().out
    assert "Background fit started" in output and "12345" in output
    assert "fit complete" not in output


@pytest.mark.skipif(os.name != "posix", reason="POSIX session isolation")
def test_background_survives_launcher_exit_and_logs_without_a_pipe(tmp_path):
    raw, reference, out = (tmp_path / name for name in ("raw", "reference", "out"))
    raw.mkdir()
    reference.mkdir()
    for name in runner.DEFAULT_DATA_FILES.values():
        (raw / name).touch()
    sed = tmp_path / "sed.csv"
    sed.touch()
    (reference / "s21_page_tau_exact_core.py").touch()
    (reference / "PAge_SED_EBL_visualization_on.py").write_text("""
import json, os, sys, time
from pathlib import Path
out = Path(os.environ["SSC_SED_PATH"]).parent
state = {"pid": os.getpid(), "session": os.getsid(0),
         "gui": os.environ["SHOW_INTERACTIVE_PREFIT_GUI"], "backend": os.environ["MPLBACKEND"]}
(out / "child.json").write_text(json.dumps(state))
deadline = time.monotonic() + 15
while not (out / "release").exists():
    if time.monotonic() > deadline:
        raise SystemExit(2)
    time.sleep(0.02)
print("stdout after launcher exit", flush=True)
print("后台任务", flush=True)
print("stderr after launcher exit", file=sys.stderr, flush=True)
(out / "finished").touch()
""")
    launcher = tmp_path / "launch.py"
    launcher.write_text("""
import json, sys
from pathlib import Path
from cosmoebl.legacy_compat import runner, LegacyFitConfig
root = Path(sys.argv[1])
runner.REQUIRED_MODULES = ()
runner._reference_directory = lambda: root / "reference"
config = LegacyFitConfig(background=True, visualization_enabled=True, from_file=True,
    data_root=root / "raw", sed_path=root / "sed.csv", output_directory=root / "out")
result = runner.run_fl16y_legacy_fit(configuration=config)
print(json.dumps({"pid": result.pid, "returncode": result.returncode, "complete": result.complete}))
""")
    env = {**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src")}
    result = subprocess.run(
        [sys.executable, str(launcher), str(tmp_path)],
        env=env,
        capture_output=True,
        text=True,
        timeout=10,
        check=True,
    )
    launched = json.loads(result.stdout)
    assert launched["returncode"] is None and not launched["complete"]
    assert int((out / "legacy_fit.pid").read_text(encoding="utf-8")) == launched["pid"]
    # Only release the child after subprocess.run confirms the launcher exited.
    (out / "release").touch()
    deadline = time.monotonic() + 10
    while not (out / "finished").exists() and time.monotonic() < deadline:
        time.sleep(0.02)
    assert (out / "finished").exists()
    state = json.loads((out / "child.json").read_text(encoding="utf-8"))
    assert state["session"] == state["pid"] == launched["pid"]
    assert state["gui"] == "0" and state["backend"] == "Agg"
    log = (out / "legacy_fit_console.log").read_text(encoding="utf-8")
    assert "stdout after launcher exit" in log and "stderr after launcher exit" in log
    assert "后台任务" in log
    saved = load_legacy_fit_config(out / "legacy_fit_config.yaml")
    assert saved.background and not saved.visualization_enabled
    record = json.loads((out / "legacy_fit_provenance.json").read_text(encoding="utf-8"))
    assert record["command"] == "legacy-fit"
    assert set(record["inputs_sha256"]) == {"sed", *runner.DEFAULT_DATA_FILES}
