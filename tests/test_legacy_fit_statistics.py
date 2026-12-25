"""Per-relation diagnostics preserve the joint likelihood decomposition."""

from __future__ import annotations

import ast
import io
from types import SimpleNamespace

import numpy as np
import pytest

from cosmoebl.legacy_compat.runner import _reference_directory

pd = pytest.importorskip("pandas")


@pytest.mark.parametrize("mode", ["quick", "mcmc"])
@pytest.mark.parametrize("supplementary", [False, True])
def test_single_summary_export_and_completion_reports(tmp_path, capsys, mode, supplementary):
    """Execute export and both report tails without running the scientific fit."""
    path = _reference_directory() / "PAge_SED_EBL_visualization_on.py"
    main = next(
        node
        for node in ast.parse(path.read_text(encoding="utf-8")).body
        if isinstance(node, ast.FunctionDef) and node.name == "main"
    )

    def assigned(node, name):
        return isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == name for target in node.targets
        )

    start = next(i for i, node in enumerate(main.body) if assigned(node, "summary_df"))
    end = next(i for i, node in enumerate(main.body) if assigned(node, "plot_file"))
    report = next(
        node
        for node in main.body
        if isinstance(node, ast.With) and "Saved chain CSV:" in ast.unparse(node)
    )
    report_start = next(
        i for i, node in enumerate(report.body) if "Saved chain CSV:" in ast.unparse(node)
    )
    console_start = next(
        i
        for i, node in enumerate(main.body)
        if isinstance(node, ast.Expr) and "Saved results:" in ast.unparse(node)
    )
    rows = [{"parameter": "t0", "median": 13.72}]
    stream = io.StringIO()
    namespace = {
        "pd": pd,
        "summary_rows": rows,
        "outdir": tmp_path,
        "safe_source": "Source_Name",
        "mode_tag": mode,
        "WRITE_SUPPLEMENTARY_FILES": supplementary,
        "f": stream,
        "plot_file": None,
        "relation_plot_files": {},
    }
    for name in (
        "results_file",
        "chain_file",
        "contribution_csv",
        "joint_fit_statistics_csv",
        "sed_fit_statistics_csv",
        "fit_statistics_csv",
    ):
        namespace[name] = tmp_path / name
    nodes = main.body[start:end] + report.body[report_start:] + main.body[console_start:]
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), namespace)

    expected = tmp_path / f"Source_Name_joint_{mode}_fit_parameter_summary.csv"
    assert list(tmp_path.iterdir()) == [expected]
    assert pd.read_csv(expected).to_dict("records") == rows
    for text in (stream.getvalue(), capsys.readouterr().out):
        assert str(expected) in text
        assert "backward-compatible" not in text


@pytest.fixture
def statistics():
    """Load report functions without importing the model or launching a fit."""
    path = _reference_directory() / "PAge_SED_EBL_visualization_on.py"
    names = {
        "_safe_likelihood_from_log",
        "build_fit_statistics_row",
        "build_map_fit_statistics_tables",
    }
    nodes = [
        node
        for node in ast.parse(path.read_text(encoding="utf-8")).body
        if (isinstance(node, ast.FunctionDef) and node.name in names)
        or (
            isinstance(node, ast.Assign)
            and any(
                isinstance(target, ast.Name) and target.id == "FIT_STATISTIC_COLUMNS"
                for target in node.targets
            )
        )
    ]
    namespace = {
        "np": np,
        "pd": pd,
        "NDIM_JOINT": 18,
        "COSMOLOGY_PARAM_NAMES": ["t0", "H0", "q0"],
        "COSMO_PARAM_NAMES": ["t0", "H0", "q0", "MB", "delta", "beta", "gamma", "alpha"],
        "SED_PARAM_NAMES": list(range(9)),
        "COMPLETENESS_PARAM_NAMES": ["delta_comp"],
    }
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), namespace)
    return SimpleNamespace(**namespace)


@pytest.fixture
def components():
    # Nonzero quasar normalization and completeness prior expose both omissions
    # and accidental inclusion of the prior in information criteria.
    return {
        "n_hz": 32,
        "n_sn": 100,
        "n_qso": 200,
        "n_sed": 74,
        "chi2_hz_total32": 20.0,
        "chi2_sn": 120.0,
        "chi2_qso": 160.0,
        "lnL_qso": -50.0,
        "lognorm_qso": -60.0,
        "chi2_sed": 60.0,
        "chi2_sed_gt10gev": 12.5,
        "lnL_sed": -10.0,
        "lnprior_completeness": -0.7,
        "chi2_total_residual_only": 360.0,
        "lnL_total": -130.0,
    }


def test_all_columns_counts_and_existing_rows(statistics, components):
    joint, sed, all_rows = statistics.build_map_fit_statistics_tables(components, -130.7)
    assert list(all_rows.columns) == ["scope", *statistics.FIT_STATISTIC_COLUMNS]
    assert len(all_rows.columns) == 18
    assert list(all_rows.scope) == ["joint_total", "SED_only", "Hz_only", "SNe_only", "QSO_only"]
    pd.testing.assert_frame_equal(all_rows.iloc[:1, 1:].reset_index(drop=True), joint)
    pd.testing.assert_frame_equal(all_rows.iloc[1:2, 1:].reset_index(drop=True), sed)
    assert list(all_rows.N_data) == [406, 74, 32, 100, 200]
    assert list(all_rows.N_free_parameters) == [18, 10, 3, 4, 7]
    assert list(all_rows.degrees_of_freedom) == [388, 64, 29, 96, 193]


def test_high_energy_sed_statistic_survives_csv_output(statistics, components):
    from io import StringIO

    _, sed, all_rows = statistics.build_map_fit_statistics_tables(components, -130.7)
    column = "chi_square_SED_gt10GeV_MAP"
    assert sed.loc[0, column] == 12.5
    restored = pd.read_csv(StringIO(all_rows.to_csv(index=False))).set_index("scope")
    assert restored.loc["SED_only", column] == 12.5
    assert restored.drop(index="SED_only")[column].isna().all()
    components["chi2_sed_gt10gev"] = np.nan
    _, _, no_high_energy = statistics.build_map_fit_statistics_tables(components, -130.7)
    assert no_high_energy[column].isna().all()


@pytest.mark.parametrize(
    "scope,n,k,chi2,lnl,norm",
    [
        ("Hz_only", 32, 3, 20.0, -10.0, 0.0),
        ("SNe_only", 100, 4, 120.0, -60.0, 0.0),
        ("QSO_only", 200, 7, 160.0, -50.0, -60.0),
    ],
)
def test_relation_likelihood_and_information_criteria(
    statistics,
    components,
    scope,
    n,
    k,
    chi2,
    lnl,
    norm,
):
    _, _, table = statistics.build_map_fit_statistics_tables(components, -130.7)
    row = table.set_index("scope").loc[scope]
    expected = {
        "chi_square_MAP": chi2,
        "reduced_chi_square_MAP": chi2 / (n - k),
        "log_likelihood_MAP": lnl,
        "log10_likelihood_MAP": lnl / np.log(10),
        "likelihood_MAP": np.exp(lnl),
        "minus2_log_likelihood_MAP": -2 * lnl,
        "AIC_MAP": -2 * lnl + 2 * k,
        "AICc_MAP": -2 * lnl + 2 * k + 2 * k * (k + 1) / (n - k - 1),
        "BIC_MAP": -2 * lnl + k * np.log(n),
        "AIC_chi2_only_MAP": chi2 + 2 * k,
        "BIC_chi2_only_MAP": chi2 + k * np.log(n),
        "normalization_term_MAP": norm,
        "log_probability_MAP": lnl,
    }
    for name, value in expected.items():
        assert row[name] == pytest.approx(value, abs=0), name


def test_components_sum_to_joint_without_repeating_prior(statistics, components):
    _, _, table = statistics.build_map_fit_statistics_tables(components, -130.7)
    rows = table.set_index("scope")
    for name in (
        "N_data",
        "chi_square_MAP",
        "log_likelihood_MAP",
        "normalization_term_MAP",
        "log_probability_MAP",
    ):
        assert rows.loc["joint_total", name] == pytest.approx(rows.iloc[1:][name].sum())
    assert rows.loc["SED_only", "log_probability_MAP"] == pytest.approx(-10.7)


def test_filtered_catalogue_sizes_take_precedence(statistics, components):
    hz = pd.DataFrame(index=range(32))
    sn = pd.DataFrame(index=range(120))
    qso = pd.DataFrame(index=range(250))
    sn.attrs["sn_cache"] = {"n_sn": 90}
    qso.attrs["qso_cache"] = {"n_qso": 180}
    _, _, table = statistics.build_map_fit_statistics_tables(
        components,
        -130.7,
        hz,
        sn,
        qso,
        {"y_measure": np.ones(70)},
    )
    assert list(table.N_data) == [372, 70, 32, 90, 180]


def test_undefined_degrees_of_freedom_and_aicc(statistics, components):
    components.update(n_hz=3, n_sn=5)
    _, _, table = statistics.build_map_fit_statistics_tables(components, -130.7)
    rows = table.set_index("scope")
    assert np.isnan(rows.loc["Hz_only", "reduced_chi_square_MAP"])
    assert np.isnan(rows.loc["Hz_only", "AICc_MAP"])
    assert np.isnan(rows.loc["SNe_only", "AICc_MAP"])
