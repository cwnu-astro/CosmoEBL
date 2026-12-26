"""Assembling a fit from configuration, and running a catalogue of them."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

pytest.importorskip("yaml")

from cosmoebl.pipeline import (
    BatchEntry,
    BatchOutcome,
    BatchSummary,
    FitConfiguration,
    fit_source,
    load_catalogue,
    load_configuration,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
SED_CSV = REPO_ROOT / "legacy" / "example_sed" / "FL16Y J0159.5+1046_fit_data.csv"


# --------------------------------------------------------------------------
# configuration
# --------------------------------------------------------------------------


def test_the_shipped_schemes_load():
    fixed = load_configuration(REPO_ROOT / "configs" / "scheme_a.yaml")
    assert fixed.sample_cosmology is False
    assert fixed.likelihoods == ("sed",)
    assert len(fixed.sampled_parameters) == 10

    free = load_configuration(REPO_ROOT / "configs" / "scheme_b.yaml")
    assert free.sample_cosmology is True
    assert set(free.likelihoods) == {"hz", "sn", "qso", "sed"}
    assert len(free.sampled_parameters) == 18
    assert free.opacity_backend == "emulated"


def test_a_fixed_background_needs_its_values():
    with pytest.raises(ValueError, match="background is fixed"):
        FitConfiguration(
            name="broken",
            description="",
            sample_cosmology=False,
            likelihoods=("sed",),
        )


def test_a_configuration_with_nothing_to_sample_is_refused():
    """Fixing the background and then fitting only datasets that constrain it.

    Every sampled parameter would be unconstrained -- a run that produces a
    chain and means nothing.
    """
    with pytest.raises(ValueError, match="constrain nothing"):
        FitConfiguration(
            name="empty",
            description="",
            sample_cosmology=False,
            likelihoods=("hz", "sn"),
            fixed_cosmology={"t0": 13.72, "H0": 69.1, "q0": -0.471},
        )


def _scheme(tmp_path, old: str, new: str) -> Path:
    text = (REPO_ROOT / "configs" / "scheme_a.yaml").read_text(encoding="utf-8")
    assert old in text
    path = tmp_path / "scheme.yaml"
    path.write_text(text.replace(old, new), encoding="utf-8")
    return path


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ("sampled: false", "sample: true", r"cosmology: unknown key\(s\) \['sample'\]"),
        ("priors: priors.yaml", "prior: priors.yaml", r"unknown key\(s\) \['prior'\]"),
        ("model: page", "model: lcdm", "cosmology.model: 'lcdm' is not supported"),
        ("completeness_nuisance: true", "completeness_nuisance: false", "only choice is true"),
        ("ebl_attenuation: true", "ebl_attenuation: false", "only choice is true"),
        ("sampled: false", 'sampled: "false"', "must be true or false"),
    ],
)
def test_a_setting_that_would_do_nothing_is_refused(tmp_path, old, new, message):
    """Each of these used to load without a word and run the unmodified fit."""
    with pytest.raises(ValueError, match=message):
        load_configuration(_scheme(tmp_path, old, new))


@pytest.mark.parametrize("redshift", [0.0, -1.0, float("nan")])
def test_an_impossible_redshift_is_named_as_the_problem(tmp_path, redshift):
    configuration = load_configuration(REPO_ROOT / "configs" / "scheme_a.yaml")
    with pytest.raises(ValueError, match="redshift must be positive"):
        fit_source(
            configuration,
            source_name="S",
            redshift=redshift,
            sed_path=SED_CSV,
            profile="smoke",
            output_directory=tmp_path,
        )


def test_a_source_beyond_the_s21_table_is_named_as_the_problem(tmp_path):
    """It used to surface as "the starting point or the priors are wrong"."""
    pytest.importorskip("pandas")
    configuration = load_configuration(REPO_ROOT / "configs" / "scheme_a.yaml")
    with pytest.raises(ValueError, match="table's range"):
        fit_source(
            configuration,
            source_name="S",
            redshift=7.0,
            sed_path=SED_CSV,
            profile="smoke",
            output_directory=tmp_path,
        )


def test_unknown_terms_and_backends_are_refused():
    common = {
        "name": "x",
        "description": "",
        "sample_cosmology": True,
        "fixed_cosmology": {},
    }
    with pytest.raises(ValueError, match="Unknown likelihood"):
        FitConfiguration(**common, likelihoods=("sed", "radio"))
    with pytest.raises(ValueError, match="Unknown opacity backend"):
        FitConfiguration(**common, likelihoods=("sed",), opacity_backend="magic")


# --------------------------------------------------------------------------
# catalogues
# --------------------------------------------------------------------------


def _write_catalogue(directory: Path, rows: list[tuple[str, str]]) -> Path:
    path = directory / "sources.csv"
    lines = ["Source_Name,Best_Redshift"]
    lines += [f"{name},{redshift}" for name, redshift in rows]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_catalogue_finds_each_source_its_sed(tmp_path):
    sed_root = tmp_path / "seds"
    for name in ("SRC A", "SRC B"):
        folder = sed_root / name
        folder.mkdir(parents=True)
        (folder / f"{name}_fit_data.csv").write_text(
            "freq.,flux,err_flux\n1e9,1e-13,1e-14\n", encoding="utf-8"
        )
    catalogue = _write_catalogue(tmp_path, [("SRC A", "1.5"), ("SRC B", "2.0")])

    entries = load_catalogue(catalogue, sed_root=sed_root)
    assert [entry.source_name for entry in entries] == ["SRC A", "SRC B"]
    assert entries[0].redshift == 1.5
    assert entries[0].sed_path.exists()
    assert entries[0].safe_name == "SRC_A"


def test_catalogue_drops_rows_it_cannot_use(tmp_path):
    """A missing SED or an unusable redshift must not end the batch."""
    sed_root = tmp_path / "seds"
    folder = sed_root / "GOOD"
    folder.mkdir(parents=True)
    (folder / "GOOD_fit_data.csv").write_text(
        "freq.,flux,err_flux\n1e9,1e-13,1e-14\n", encoding="utf-8"
    )
    catalogue = _write_catalogue(
        tmp_path,
        [("GOOD", "1.5"), ("NO_SED", "1.5"), ("BAD_Z", "nan"), ("NEGATIVE", "-1.0")],
    )
    entries = load_catalogue(catalogue, sed_root=sed_root)
    assert [entry.source_name for entry in entries] == ["GOOD"]


def test_catalogue_without_the_needed_columns_is_an_error(tmp_path):
    path = tmp_path / "wrong.csv"
    path.write_text("a,b\n1,2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="source-name and redshift"):
        load_catalogue(path, sed_root=tmp_path)


# --------------------------------------------------------------------------
# the summary
# --------------------------------------------------------------------------


def _outcome(name: str, status: str) -> BatchOutcome:
    return BatchOutcome(BatchEntry(name, 1.5, Path("x.csv")), status, Path("d"), "why")


def test_the_summary_counts_tables_not_runs():
    """ "It ran" and "it produced a table" are different questions.

    A batch of 332 chains that all fail their diagnostics is not a successful
    batch, and the summary has to be able to say so.
    """
    summary = BatchSummary(
        (
            _outcome("a", "table"),
            _outcome("b", "refused"),
            _outcome("c", "refused"),
            _outcome("d", "failed"),
            _outcome("e", "skipped"),
        )
    )
    assert summary.n_tables == 1
    assert summary.count("refused") == 2
    report = summary.report()
    assert "parameter table written" in report
    assert "refused" in report


def test_a_batch_with_no_tables_says_so_prominently():
    summary = BatchSummary(tuple(_outcome(str(i), "refused") for i in range(332)))
    assert summary.n_tables == 0
    assert "No source produced a table" in summary.report()


def test_a_batch_with_tables_does_not_warn():
    summary = BatchSummary((_outcome("a", "table"),))
    assert "No source produced a table" not in summary.report()


def test_summary_writes_a_csv(tmp_path):
    import csv

    summary = BatchSummary((_outcome("a", "table"), _outcome("b", "refused")))
    path = summary.to_csv(tmp_path / "summary.csv")
    with path.open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert [row["status"] for row in rows] == ["table", "refused"]
    assert rows[0]["source_name"] == "a"


# --------------------------------------------------------------------------
# end to end
# --------------------------------------------------------------------------


@pytest.mark.slow
def test_a_smoke_fit_writes_everything_except_the_table(tmp_path):
    """The asymmetry that is the point of the design.

    A refused chain still writes its samples and its diagnostics -- those are
    what say *why* it was refused. What it does not write is a parameter
    table.
    """
    pytest.importorskip("agnpy")
    pytest.importorskip("emcee")
    if not SED_CSV.exists():
        pytest.skip("example SED not available")

    configuration = load_configuration(REPO_ROOT / "configs" / "scheme_a.yaml")
    result = fit_source(
        configuration,
        source_name="FL16Y J0159.5+1046",
        redshift=1.6772,
        sed_path=SED_CSV,
        profile="smoke",
        output_directory=tmp_path,
        seed=0,
    )

    assert not result.publication_safe
    assert result.table_path is None
    assert "wiring check" in result.refusal

    assert result.chain_path.exists()
    assert (tmp_path / "FL16Y_J0159.5+1046_convergence.txt").exists()
    assert result.provenance_path.exists()
    assert not list(tmp_path.glob("*_parameters.json"))

    record = json.loads(result.provenance_path.read_text(encoding="utf-8"))
    assert record["command"] == "fit"
    assert record["publication_safe"] is False
    assert record["parameter_table_written"] is False
    assert record["refusal"]
    assert len(record["sampled_parameters"]) == 10
    # The files the run read, by content: a path alone does not say which version.
    assert set(record["inputs_sha256"]) == {"configuration", "priors", "sed"}
    assert record["inputs_sha256"]["sed"] == hashlib.sha256(SED_CSV.read_bytes()).hexdigest()

    # What the SED file said about itself travels with the run.
    quality = record["sed_data_quality"]
    assert quality["n_detections"] == 74
    assert quality["gamma_ray_catalogues"] == ["2BIGB", "CGH", "FL16Y"]


@pytest.mark.slow
def test_a_batch_can_fit_sources_in_parallel_processes(tmp_path):
    """Two sources, two worker processes, outcomes back in catalogue order.

    Source-level parallelism is the one that pays: the SSC forward model is
    per source and dominates the call. This exercises the process boundary --
    the configuration, entry and profile must survive pickling, and the worker
    must build everything heavy on its own side.
    """
    pytest.importorskip("agnpy")
    pytest.importorskip("emcee")
    if not SED_CSV.exists():
        pytest.skip("example SED not available")

    from cosmoebl.pipeline import fit_catalogue

    sed_root = tmp_path / "seds"
    for name in ("SRC A", "SRC B"):
        folder = sed_root / name
        folder.mkdir(parents=True)
        (folder / f"{name}_fit_data.csv").write_bytes(SED_CSV.read_bytes())
    catalogue = _write_catalogue(tmp_path, [("SRC A", "1.6772"), ("SRC B", "1.6772")])
    entries = load_catalogue(catalogue, sed_root=sed_root)
    assert len(entries) == 2

    configuration = load_configuration(REPO_ROOT / "configs" / "scheme_a.yaml")
    summary = fit_catalogue(
        configuration,
        entries,
        profile="smoke",
        output_root=tmp_path / "out",
        seed=0,
        progress=False,
        workers=2,
    )

    assert [outcome.entry.source_name for outcome in summary.outcomes] == ["SRC A", "SRC B"]
    # smoke refuses tables by design; what matters here is that both ran.
    assert all(outcome.status == "refused" for outcome in summary.outcomes)
    for outcome in summary.outcomes:
        assert (outcome.directory / f"{outcome.entry.safe_name}_chain.npz").exists()
        assert (outcome.directory / f"{outcome.entry.safe_name}_provenance.json").exists()
