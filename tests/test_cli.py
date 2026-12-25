from __future__ import annotations

import itertools

import numpy as np
import pytest

from cosmoebl.inference import SAMPLING_PROFILES
from cosmoebl.pipeline.cli import main


def test_info_runs(capsys):
    assert main(["info"]) == 0
    assert "cosmoebl" in capsys.readouterr().out


def test_no_command_prints_help(capsys):
    assert main([]) == 0
    assert "COMMAND" in capsys.readouterr().out


@pytest.mark.parametrize("command", ["fit", "batch"])
def test_profile_has_no_default(command):
    """Omitting --profile must be an error, not a silent smoke-test run.

    This is the guard against the legacy behaviour where QUICK_TEST defaulted
    to on and an ordinary invocation produced a 6-step chain.
    """
    argv = ["fit", "--config", "c.yaml", "--source", "S"]
    if command == "batch":
        argv = ["batch", "--config", "c.yaml", "--catalogue", "cat.xlsx"]
    with pytest.raises(SystemExit) as exc:
        main(argv)
    assert exc.value.code == 2


def test_smoke_profile_is_flagged_unsafe():
    assert SAMPLING_PROFILES["smoke"].publication_safe is False
    assert all(SAMPLING_PROFILES[name].publication_safe for name in ("standard", "science"))


def test_info_lists_both_kinds_of_profile(capsys):
    main(["info"])
    out = capsys.readouterr().out
    assert "sampling profiles" in out
    assert "numerical accuracy profiles" in out


def test_tau_runs_end_to_end(tmp_path):
    """The whole chain through the CLI: tables, cosmology, EBL, opacity, output."""
    import csv
    import json

    code = main(
        [
            "tau",
            "--z-max",
            "1.0",
            "--source-redshift",
            "0.5",
            "--accuracy",
            "quick",
            "--n-energy",
            "12",
            "--out",
            str(tmp_path),
        ]
    )
    assert code == 0

    with (tmp_path / "tau.csv").open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 12
    assert "tau_z0.5" in rows[0]
    tau = [float(row["tau_z0.5"]) for row in rows]
    assert tau[0] == 0.0  # no attenuation at low energy
    assert tau[-1] > tau[0]  # and plenty at high energy
    assert all(b >= a for a, b in itertools.pairwise(tau))

    record = json.loads((tmp_path / "provenance.json").read_text(encoding="utf-8"))
    assert record["cosmology"]["model"] == "PAge"
    assert record["accuracy_profile"] == "quick"
    assert len(record["rescaling_factors"]) == 15
    assert set(record["reference_tables_sha256"]) == {
        "s21_luminosity_density",
        "s21_official_ebl",
    }


def test_tau_accepts_lcdm(tmp_path):
    assert (
        main(
            [
                "tau",
                "--lcdm",
                "70",
                "0.3",
                "--z-max",
                "0.5",
                "--accuracy",
                "quick",
                "--n-energy",
                "8",
                "--out",
                str(tmp_path),
            ]
        )
        == 0
    )
    import json

    record = json.loads((tmp_path / "provenance.json").read_text(encoding="utf-8"))
    assert record["cosmology"] == {"model": "FlatLambdaCDM", "H0": 70.0, "omega_m": 0.3}
    # The fiducial cosmology is its own reference, so the geometry factors are 1.
    assert all(abs(s - 1.0) < 1e-9 for s in record["rescaling_factors"])


def test_tau_with_uncertainty(tmp_path):
    import csv
    import json

    assert (
        main(
            [
                "tau",
                "--z-max",
                "1.0",
                "--source-redshift",
                "0.8",
                "--with-uncertainty",
                "--accuracy",
                "quick",
                "--n-energy",
                "10",
                "--out",
                str(tmp_path),
            ]
        )
        == 0
    )

    with (tmp_path / "tau.csv").open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert "sigma_tau_z0.8" in rows[0]
    pairs = [(float(r["tau_z0.8"]), float(r["sigma_tau_z0.8"])) for r in rows]
    assert all(sigma >= 0.0 for _, sigma in pairs)
    # Where there is absorption there is an uncertainty on it.
    assert any(sigma > 0.0 for tau, sigma in pairs if tau > 0.1)

    record = json.loads((tmp_path / "provenance.json").read_text(encoding="utf-8"))
    assert record["s21_uncertainty_propagated"] is True
    assert record["repaired_sigma_entries"] == 3


def test_emulator_build_writes_a_usable_file(tmp_path):
    """Smallest possible emulator: 2 nodes per axis, no validation pass."""
    import json

    from cosmoebl.ebl import OpacityEmulator

    out = tmp_path / "emulator.npz"
    assert (
        main(
            [
                "emulator",
                "--t0-range",
                "13.6",
                "13.8",
                "--h0-range",
                "69.0",
                "69.2",
                "--q0-range",
                "-0.48",
                "-0.46",
                "--n-nodes",
                "2",
                "--z-max",
                "0.5",
                "--n-energy",
                "6",
                "--accuracy",
                "quick",
                "--validate",
                "0",
                "--out",
                str(out),
            ]
        )
        == 0
    )

    emulator = OpacityEmulator.load(out)
    assert emulator.method == "linear"
    tau, sigma = emulator(13.7, 69.1, -0.47)
    assert tau.shape == (6, emulator.redshift.size)
    assert np.all(tau >= 0.0) and np.all(sigma >= 0.0)

    record = json.loads(out.with_suffix(".provenance.json").read_text(encoding="utf-8"))
    assert record["command"] == "emulator"
    assert record["validation"] is None
    assert record["bounds"]["h0"] == [69.0, 69.2]
