"""Selection contracts and the public single-source preparation entry points."""

from __future__ import annotations

import os
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from cosmoebl.io.sed_preparation import H_EV_S, read_input, select_fit_data
from cosmoebl.pipeline import prepare_sed
from cosmoebl.pipeline.cli import main


def test_latest_gamma_year_and_largest_upper_are_independent_of_detections():
    high = 100e6 / H_EV_S
    raw = pd.DataFrame(
        {
            "freq.": [high] * 5 + [1e12] * 3,
            "flux": [100.0, 4, 8, 3, 7, 5, 9, 2],
            "err_flux": [0, 1, 1, 0, 0, 0, 0, 1],
            "reference": ["2020", "2023", "2023", "2023", "2023", "2020", "2010", "2023"],
            "flag": [np.nan] * 8,
        }
    )
    original = raw.copy(deep=True)
    selected = select_fit_data(raw, "Example")
    pd.testing.assert_frame_equal(raw, original)
    gamma = selected[selected["freq."] == high]
    assert gamma["year"].tolist() == [2023, 2023]
    det = gamma[~gamma.is_upper].iloc[0]
    assert det.flux == 6
    # formal variance = 1/2; weighted scatter variance / N = 4/2.
    assert det.err_flux == pytest.approx(np.sqrt(2.5))
    assert det.n_averaged == 2
    assert gamma[gamma.is_upper].iloc[0].flux == 7
    low = selected[selected["freq."] == 1e12]
    assert low[low.is_upper].iloc[0].flux == 9
    assert low[low.is_upper].iloc[0].n_averaged == 2
    assert set(selected.flag) == {"", "UL"}


def test_flags_missing_errors_floor_and_exact_frequency():
    raw = pd.DataFrame(
        {
            "freq.": [1, 1, 1.00001, 2, 3, 4, 5, -1, np.nan],
            "flux": [10.0] * 9,
            "err_flux": [0.01, 0.01, np.nan, 2, 2, -1, 0, 2, 2],
            "flag": ["", "", "", " ul ", "", "", "", "", ""],
            "is_upper": ["false", "false", "false", "false", "yes", "false", "0", "0", "0"],
        }
    )
    selected = select_fit_data(raw, "Example")
    assert len(selected) == 6
    det = selected[~selected.is_upper]
    assert det["freq."].tolist() == [1, 1.00001]
    assert det.err_flux.tolist() == [0.5, 0.5]
    assert det.year.tolist() == [0, 2000]
    assert len(selected[selected.is_upper]) == 4
    assert (selected.loc[selected.is_upper, "err_flux"] == 0).all()


def test_integer_errors_and_empty_flag_column(tmp_path):
    path = tmp_path / "raw.csv"
    path.write_text("freq.,flux,err_flux,flag\n10,30,1,\n10,9,0,\n")
    selected = select_fit_data(read_input(path), "Example")
    assert selected.is_upper.sum() == 1
    assert selected[selected.is_upper].iloc[0].flag == "UL"
    assert selected[~selected.is_upper].iloc[0].err_flux == 1.5


def test_reader_aliases_encodings_and_validation(tmp_path):
    path = tmp_path / "raw.csv"
    path.write_bytes("Frequency,nuFnu,error,Reference\n10,2,1,资料2023\n".encode("gbk"))
    raw = read_input(path)
    assert raw.columns.tolist() == ["freq.", "flux", "err_flux", "reference"]
    path.write_text("freq,Frequency,flux,err_flux\n1,1,1,1\n")
    with pytest.raises(ValueError, match="Duplicate"):
        read_input(path)
    path.write_text("freq.,flux\n1,1\n")
    with pytest.raises(ValueError, match="err_flux"):
        read_input(path)
    path.write_text("freq.,flux,err_flux\n1,1,1\n1,1,1,extra\n")
    with pytest.raises(pd.errors.ParserError):
        read_input(path)


@pytest.fixture
def source_csv(tmp_path):
    folder = tmp_path / "Source Name"
    folder.mkdir()
    path = folder / "raw_Sed.csv"
    path.write_text("freq.,flux,err_flux\n1e12,3e-12,1e-12\n1e13,9e-12,0\n")
    return path


def test_public_api_generates_csv_and_two_pngs(source_csv):
    # The plots need the prepare extra, which the minimum-versions CI job omits.
    pytest.importorskip("matplotlib")
    original = source_csv.read_bytes()
    result = prepare_sed(source_csv)
    assert result.source_name == "Source Name"
    assert result.raw_rows == result.fit_rows == result.raw_plot_points == 2
    assert result.detections == result.upper_limits == 1
    assert [p.name for p in result.files] == [
        "Source Name_fit_data.csv",
        "Source_Name_SED.png",
        "Source_Name_fit_data_SED_plot.png",
    ]
    for plot in (result.raw_plot, result.fit_plot):
        assert plot.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    assert pd.read_csv(result.fit_csv).is_upper.tolist() == [False, True]
    assert source_csv.read_bytes() == original
    with pytest.raises(FileExistsError):
        prepare_sed(source_csv)


def test_plot_failure_preserves_existing_outputs(source_csv, monkeypatch):
    from cosmoebl.pipeline import _sed_plot

    result = prepare_sed(source_csv, plots=False)
    before = result.fit_csv.read_bytes()

    def fail(*args, **kwargs):
        raise ValueError("plot failed")

    monkeypatch.setattr(_sed_plot, "plot_sed", fail)
    with pytest.raises(ValueError, match="plot failed"):
        prepare_sed(source_csv, overwrite=True)
    assert result.fit_csv.read_bytes() == before
    assert not list(source_csv.parent.glob("*.png"))
    assert not list(source_csv.parent.glob(".prepare-sed-*"))


def test_cli_csv_only_and_errors(source_csv, tmp_path, capsys):
    out = tmp_path / "out"
    args = ["prepare-sed", str(source_csv), "--output-dir", str(out), "--no-plots"]
    assert main(args) == 0
    assert "detections: 1; upper limits: 1" in capsys.readouterr().out
    assert len(list(out.iterdir())) == 1
    assert main(args) == 1
    assert "--overwrite" in capsys.readouterr().err
    assert main([*args, "--overwrite"]) == 0
    assert main(["prepare-sed", str(source_csv), "--source-name", "../bad"]) == 1
    assert "Source name" in capsys.readouterr().err


def test_input_cannot_be_overwritten(source_csv):
    result = prepare_sed(source_csv, plots=False)
    with pytest.raises(ValueError, match="coincide"):
        prepare_sed(result.fit_csv, overwrite=True)


def test_prepared_table_is_accepted_by_fitting_loader(source_csv):
    from cosmoebl.likelihood import load_sed

    result = prepare_sed(source_csv, plots=False)
    data = load_sed(result.fit_csv, source_name=result.source_name, redshift=1.0)
    assert data.flux.tolist() == [3e-12]
    assert data.upper_limit_flux.tolist() == [9e-12]


def test_no_valid_input_writes_no_outputs(source_csv, tmp_path):
    source_csv.write_text("freq.,flux,err_flux\n-1,1,1\n1,0,1\n")
    out = tmp_path / "no-output"
    with pytest.raises(ValueError, match="No valid rows"):
        prepare_sed(source_csv, output_directory=out)
    assert not out.exists()


def test_api_import_is_light_and_csv_only_needs_no_matplotlib(source_csv, tmp_path):
    code = """
import sys
from cosmoebl.pipeline import prepare_sed
assert 'pandas' not in sys.modules
assert 'matplotlib' not in sys.modules
assert 'agnpy' not in sys.modules
result = prepare_sed(sys.argv[1], output_directory=sys.argv[2], plots=False)
assert len(result.files) == 1
assert 'matplotlib' not in sys.modules
"""
    env = {**os.environ, "PYTHONPATH": "src"}
    subprocess.run(
        [sys.executable, "-c", code, str(source_csv), str(tmp_path / "out")],
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
