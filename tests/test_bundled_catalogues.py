"""Offline installed-data defaults and explicit per-catalogue overrides."""

import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from cosmoebl.io import provenance
from cosmoebl.io.bundled import default_catalogue_directory
from cosmoebl.io.fetch import CATALOGUES, sha256_of
from cosmoebl.legacy_compat import runner
from cosmoebl.legacy_compat.config import DATA_FILE_VARIABLES, load_legacy_fit_config


def test_bundled_data_is_verified_reused_and_repaired(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    directory = default_catalogue_directory()
    assert directory.is_relative_to(tmp_path / "cache")
    for item in CATALOGUES:
        assert sha256_of(directory / item.name) == item.sha256
    times = {p.name: p.stat().st_mtime_ns for p in directory.iterdir()}
    assert default_catalogue_directory() == directory
    assert {p.name: p.stat().st_mtime_ns for p in directory.iterdir()} == times
    damaged = directory / CATALOGUES[0].name
    damaged.write_text("corrupted cache", encoding="utf-8")
    assert default_catalogue_directory() == directory
    assert sha256_of(damaged) == CATALOGUES[0].sha256


def test_sed_only_config_and_single_catalogue_override_reach_driver(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    monkeypatch.chdir(tmp_path)
    sed = tmp_path / "my-sed.csv"
    sed.write_text("user SED", encoding="utf-8")
    updated_hz = tmp_path / "updated-hz.xlsx"
    updated_hz.write_bytes(b"custom data selected explicitly")
    config_file = tmp_path / "run.yaml"
    config_file.write_text("data:\n  sed: my-sed.csv\n", encoding="utf-8")
    monkeypatch.setattr(runner, "REQUIRED_MODULES", ())
    calls = []

    def launch(command, **kwargs):
        env = kwargs["env"]
        raw = default_catalogue_directory()
        assert Path(env["JOINT_DATA_ROOT"]) == raw
        staged = Path(env["SSC_SED_PATH"])
        assert staged.read_bytes() == sed.read_bytes()
        for key, variable in DATA_FILE_VARIABLES.items():
            expected = (
                updated_hz if key == "hz" and calls else raw / config.resolved_data_files[key]
            )
            assert Path(env[variable]) == expected
        for product in runner.legacy_output_manifest(staged.parent).values():
            product.touch()
        calls.append(env)
        return SimpleNamespace(stdout=[], wait=lambda: 0)

    monkeypatch.setattr(runner.subprocess, "Popen", launch)
    # Asking git and the platform for the provenance record goes through Popen too.
    monkeypatch.setattr(provenance, "run_provenance", lambda **extra: extra)
    config = load_legacy_fit_config(config_file)
    assert config.data_root is None
    result = runner.run_fl16y_legacy_fit(configuration=config, output_directory=tmp_path / "first")
    assert result.complete
    config_file.write_text(f"data:\n  sed: my-sed.csv\n  hz: '{updated_hz}'\n", encoding="utf-8")
    config = load_legacy_fit_config(config_file)
    result = runner.run_fl16y_legacy_fit(configuration=config, output_directory=tmp_path / "second")
    assert result.complete
    assert len(calls) == 2
    reused = load_legacy_fit_config(tmp_path / "second" / "legacy_fit_config.yaml")
    assert reused.data_root == default_catalogue_directory()
    assert reused.resolved_data_files["hz"] == str(updated_hz)


def test_native_loader_falls_back_to_bundle_but_keeps_explicit_paths(tmp_path, monkeypatch):
    from cosmoebl.likelihood import io

    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    monkeypatch.setattr(io, "DATA_SEARCH_DIRECTORIES", ())
    name = CATALOGUES[0].name
    assert io.resolve_data_file(name) == default_catalogue_directory() / name
    replacement = tmp_path / name
    replacement.write_text("explicit replacement", encoding="utf-8")
    assert io.resolve_data_file(replacement) == replacement
    with pytest.raises(FileNotFoundError):
        io.resolve_data_file(tmp_path / "missing" / name)


def test_default_priors_and_sed_work_without_repository_configs(tmp_path):
    """A source copy must contain the same defaults as an installed wheel."""
    import cosmoebl

    install = tmp_path / "install"
    shutil.copytree(
        Path(cosmoebl.__file__).parent,
        install / "cosmoebl",
        ignore=shutil.ignore_patterns("__pycache__", "catalogues.zip", "reference"),
    )
    config = tmp_path / "run.yaml"
    config.write_text("parameters:\n  H0: {init: 71.0}\n", encoding="utf-8")
    script = """
import sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from cosmoebl.legacy_compat.config import load_legacy_fit_config
from cosmoebl.legacy_compat.parameters import LEGACY_PRIOR_FILE, load_legacy_priors
from cosmoebl.legacy_compat.runner import _default_sed
assert LEGACY_PRIOR_FILE.is_relative_to(sys.argv[1])
assert LEGACY_PRIOR_FILE.is_file()
assert _default_sed().is_file()
assert _default_sed().is_relative_to(sys.argv[1])
priors = load_legacy_priors()
assert len(priors) == 18
configuration = load_legacy_fit_config(sys.argv[2])
assert configuration.resolved_priors['H0'].initial == 71.0
assert configuration.resolved_priors['t0'].initial == priors['t0'].initial
"""
    subprocess.run(
        [sys.executable, "-I", "-c", script, str(install), str(config)],
        cwd=tmp_path,
        check=True,
        capture_output=True,
        text=True,
    )
