"""Exercise the shipped GUI callbacks and measure rendered control bounds."""

from __future__ import annotations

import ast
import warnings
from itertools import pairwise
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

matplotlib = pytest.importorskip("matplotlib")
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.widgets import Button, Slider  # noqa: E402

from cosmoebl.legacy_compat.config import load_legacy_fit_config  # noqa: E402


@pytest.fixture
def gui(monkeypatch, tmp_path):
    from matplotlib.text import Text

    from cosmoebl.legacy_compat.visualization import _LatestPreview, _SliderPainter

    # The test's show() returns immediately; keep the live controls available
    # after setup, then exercise real close behavior and release workers below.
    setting_up = [True]
    preview_close, painter_close = _LatestPreview.close, _SliderPainter.close
    monkeypatch.setattr(
        _LatestPreview, "close", lambda self: None if setting_up[0] else preview_close(self)
    )
    monkeypatch.setattr(
        _SliderPainter, "close", lambda self: None if setting_up[0] else painter_close(self)
    )

    status_updates = []
    original_set_text = Text.set_text

    def capture_status(self, value):
        if isinstance(value, str) and (r"\ln\mathcal" in value or "Fast Nelder-Mead done" in value):
            status_updates.append(value)
        return original_set_text(self, value)

    monkeypatch.setattr(Text, "set_text", capture_status)
    source = Path(
        "src/cosmoebl/legacy_compat/reference/PAge_SED_EBL_visualization_on.py"
    ).read_text(encoding="utf-8")
    fn = next(
        n
        for n in ast.parse(source).body
        if isinstance(n, ast.FunctionDef) and n.name == "interactive_joint_prefit_gui"
    )
    names = [
        "log10_k",
        "s",
        "r",
        "log10_gamma_0",
        "log10_gamma_min",
        "log10_gamma_max",
        "delta_D",
        "log10_B",
        "log10_R",
    ]
    initial = np.array([-6.242, 1.374, 0.512, 3.523, 2.221, 8.065, 22.538, -2.234, 18.256])
    lo = np.array([-14, 1, 0.01, 2, 0, 4, 5, -4, 14])
    hi = np.array([4, 4, 2, 7, 4, 8.5, 70, 1, 19])
    data = np.genfromtxt(
        "examples/FL16Y_J0159/FL16Y J0159.5+1046_fit_data.csv",
        delimiter=",",
        names=True,
        dtype=None,
        encoding="utf-8-sig",
    )
    upper = data["is_upper"] == "True" if data["is_upper"].dtype.kind in "US" else data["is_upper"]
    sed = {
        "x_measure": data["energy_eV"][~upper],
        "y_measure": data["flux"][~upper],
        "total_err": data["err_flux"][~upper],
        "x_upper": data["energy_eV"][upper],
        "y_upper": data["flux"][upper],
    }

    def intrinsic(theta, page, x):
        return (
            2e-12
            * (10 ** (-0.09 * (np.log10(x) - 1) ** 2) + 10 ** (-0.13 * (np.log10(x) - 10) ** 2))
            * 10 ** (0.1 * (theta[0] - initial[0]))
        )

    def observed(theta, page, x, delta_comp=0):
        return intrinsic(theta, page, x) * np.exp(-(1 + delta_comp) * (x / 1e11) ** 0.8)

    def autoscale(ax, **kw):
        ax.set(xlim=(1e-7, 3e12), ylim=(1e-17, 1e-11))

    ns = dict(
        np=np,
        plt=plt,
        Slider=Slider,
        Button=Button,
        warnings=warnings,
        repair_joint_theta=lambda x: x,
        split_joint_theta=lambda x: (x[:8], x[8:17]),
        completeness_delta_from_joint=lambda x: x[-1],
        unpack_free_cosmo_theta=lambda x: dict(t0=13.7, H0=70, q0=-0.5),
        PAge=lambda *args: None,
        SED_DATA=sed,
        SED_PARAM_NAMES=names,
        JOINT_PARAM_NAMES=[f"cosmo_{i}" for i in range(8)] + names + ["delta_comp"],
        JOINT_INIT=np.r_[np.zeros(8), initial, -0.893],
        SED_LOWER=lo,
        SED_UPPER=hi,
        COMPLETENESS_LOWER=np.array([-0.9]),
        COMPLETENESS_UPPER=np.array([0.9]),
        GUI_PARAMETER_NAMES=[*names, "delta_comp"],
        GUI_NM_FIT_PARAMETER_NAMES=[*names, "delta_comp"],
        observed_sed_model_grid=lambda data, n: np.geomspace(1e-7, 3e12, n),
        N_E_PLOT=300,
        evaluate_observed_sed_with_ebl=observed,
        evaluate_sed_with_page=intrinsic,
        SOURCE_NAME="FL16Y J0159.5+1046",
        REDSHIFT=1.6772,
        sed_y_label="flux",
        apply_sed_log_autoscale=autoscale,
        log_likelihood_sed=lambda *a, **kw: (1685.36, {"valid": True, "chi2_sed": 100}),
        log_prior_completeness=lambda x: 0,
        GUI_WIDGET_REFS=[],
    )
    factory = next(
        n
        for n in ast.parse(source).body
        if isinstance(n, ast.FunctionDef) and n.name == "_make_cosmology"
    )
    ns.update(COSMOLOGY_MODEL="PAge", COSMOLOGY_PARAM_NAMES=["t0", "H0", "q0"])
    exec(compile(ast.Module(body=[factory, fn], type_ignores=[]), "gui", "exec"), ns)
    base = tmp_path / "base.yaml"
    base.write_text(load_legacy_fit_config().to_yaml())
    ns.update(
        GUI_BASE_CONFIGURATION_PATH=base,
        GUI_INITIAL_PARAMETERS_PATH=tmp_path / "saved.yaml",
        GUI_NM_MAXITER=1,
        GUI_NM_MAXFEV=2,
        GUI_NM_ADAPTIVE=True,
        GUI_NM_XATOL=0.001,
        GUI_NM_FATOL=0.01,
        completeness_amplitude=lambda x: 1 + x,
        minimize=lambda objective, x0, **kw: SimpleNamespace(x=x0, success=True, message="test"),
    )
    monkeypatch.setattr(plt, "show", lambda **kw: None)
    monkeypatch.setattr(plt, "pause", lambda *a: None)
    ns["interactive_joint_prefit_gui"](np.r_[np.zeros(8), initial, -0.893])
    setting_up[0] = False
    fig = plt.gcf()
    ns["status_updates"] = status_updates
    yield fig, ns, tmp_path
    fig._ssc_prefit_widgets["preview"].close()
    fig._ssc_prefit_widgets["painter"].close()
    plt.close(fig)


@pytest.mark.parametrize(
    "width,height", [(1400, 820), (1024, 768), (800, 1100), (640, 720), (1920, 1080)]
)
def test_prefit_controls_fit_resized_canvas(gui, width, height):
    fig, _, _ = gui
    widgets = fig._ssc_prefit_widgets
    view = widgets["view"]
    fig.set_size_inches(width / fig.dpi, height / fig.dpi)
    from matplotlib.backend_bases import ResizeEvent

    fig.canvas.callbacks.process("resize_event", ResizeEvent("resize_event", fig.canvas))
    fig.canvas.draw()
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    boxes = []
    for slider in widgets["sliders"]:
        label = slider.label.get_window_extent(renderer)
        value = slider.valtext.get_window_extent(renderer)
        track = slider.ax.bbox
        assert label.x1 < track.x0 < track.x1 < value.x0
        assert label.x0 >= 0 and value.x1 <= width
        boxes.append(label)
    assert all(not a.overlaps(b) for a, b in pairwise(boxes))
    for button in widgets["buttons"]:
        label = button.label.get_window_extent(renderer)
        bounds = button.ax.bbox
        assert bounds.contains(label.x0, label.y0) and bounds.contains(label.x1, label.y1)
    legend = view.legend.get_window_extent(renderer)
    assert (
        legend.y0 > view.controls_heading.get_window_extent(renderer).y1 or width / height >= 1.35
    )
    assert legend.y1 < view.ax.xaxis.label.get_window_extent(renderer).y0
    assert r"\chi^2_{\rm red,SED}" in view.info.get_text()
    bounds = view.info.get_window_extent(renderer)
    assert view.ax.bbox.contains(bounds.x0, bounds.y0)
    assert view.ax.bbox.contains(bounds.x1, bounds.y1)
    assert r"$\n" not in view.info.get_text()
    before = [slider.val for slider in widgets["sliders"]]
    view.info.set_text("Save failed\n" + "/very-long-output-path" * 16)
    fig.canvas.draw()
    fig.canvas.draw()
    bounds = view.info.get_window_extent(renderer)
    assert bounds.width < view.ax.bbox.width
    assert bounds.height < view.ax.bbox.height / 2
    assert before == [slider.val for slider in widgets["sliders"]]


def test_prefit_slider_reset_fit_and_save_callbacks(gui):
    fig, namespace, tmp_path = gui
    widgets = fig._ssc_prefit_widgets
    sliders, buttons, view = widgets["sliders"], widgets["buttons"], widgets["view"]
    initial = sliders[0].val
    sliders[0].set_val(initial + 0.2)
    preview = widgets["preview"]
    preview._tick()
    preview._future.result(timeout=5)
    preview._tick()
    np.testing.assert_allclose(view.intrinsic_line.get_ydata(), view._intrinsic)
    assert view._intrinsic_key[namespace["JOINT_PARAM_NAMES"].index("log10_k")] == initial + 0.2
    # A completeness-only adjustment reuses the intrinsic curve.
    cached = view._intrinsic
    sliders[-1].set_val(-0.5)
    preview._tick()
    preview._future.result(timeout=5)
    preview._tick()
    assert view._intrinsic is cached
    buttons[1]._observers.process("clicked", None)
    assert sliders[0].val == initial
    sliders[0].set_val(initial + 0.1)
    buttons[0]._observers.process("clicked", None)
    buttons[2]._observers.process("clicked", None)
    saved = load_legacy_fit_config(tmp_path / "saved.yaml")
    assert saved.resolved_priors["log10_k"].initial == pytest.approx(initial + 0.1)
    assert len(saved.visualization_parameters) == 10
    buttons[3]._observers.process("clicked", None)
    assert not plt.fignum_exists(fig.number)
    # Inspect text at set_text(), before a draw callback can conceal bad input.
    updates = namespace["status_updates"]
    assert updates
    assert "Fast Nelder-Mead done" not in view.info.get_text()
    assert len(view.info.get_text().splitlines()) == 4
    for value in updates:
        assert r"$\n" not in value
        if r"\ln\mathcal" in value:
            assert len(value.splitlines()) == 4
            assert r"\chi^2_{\rm red,SED}" in value
            assert r"\mathrm{BIC}" in value
            assert r"\delta" not in value


def test_invalid_slider_start_recovers_before_optimization_and_keeps_metrics(gui):
    fig, namespace, _ = gui
    widgets = fig._ssc_prefit_widgets
    names = namespace["GUI_PARAMETER_NAMES"]
    index = names.index("log10_gamma_max")
    initial = widgets["sliders"][index].val
    namespace["log_likelihood_sed"] = lambda theta, *a, **kw: (
        (123.0, {"valid": True, "chi2_sed": 40.0})
        if theta[index] > 6
        else (-np.inf, {"valid": False})
    )
    evaluations = []

    def minimize(objective, x0, **kwargs):
        evaluations.append(objective(x0))
        return SimpleNamespace(x=x0, success=True, message="test convergence")

    namespace["minimize"] = minimize
    widgets["sliders"][index].set_val(4.8)
    widgets["buttons"][0]._observers.process("clicked", None)
    assert evaluations and evaluations[0] < 0
    assert widgets["sliders"][index].val == pytest.approx(initial)
    text = widgets["view"].info.get_text()
    assert len(text.splitlines()) == 4 and "123.00" in text and "invalid" not in text
    assert "Recovered valid start" in widgets["view"].footer.get_text()


def test_invalid_optimizer_result_is_not_accepted_as_success(gui):
    fig, namespace, _ = gui
    widgets = fig._ssc_prefit_widgets
    namespace["log_likelihood_sed"] = lambda theta, *a, **kw: (
        (123.0, {"valid": True, "chi2_sed": 40.0}) if theta[5] > 6 else (-np.inf, {"valid": False})
    )
    initial = [s.val for s in widgets["sliders"]]

    def minimize(objective, x0, **kwargs):
        bad = x0.copy()
        bad[5] = 0.1
        return SimpleNamespace(x=bad, success=True, message="penalty plateau")

    namespace["minimize"] = minimize
    widgets["buttons"][0]._observers.process("clicked", None)
    np.testing.assert_allclose([s.val for s in widgets["sliders"]], initial)
    assert "no valid improvement" in widgets["view"].footer.get_text()
    assert len(widgets["view"].info.get_text().splitlines()) == 4


def test_fit_refuses_an_entirely_invalid_start_without_running_optimizer(gui):
    fig, namespace, _ = gui
    widgets = fig._ssc_prefit_widgets
    namespace["log_likelihood_sed"] = lambda *a, **k: (-np.inf, {"valid": False})

    def must_not_optimize(*args, **kwargs):
        pytest.fail("invalid starting points must never reach Nelder-Mead")

    namespace["minimize"] = must_not_optimize
    widgets["buttons"][0]._observers.process("clicked", None)
    assert "Fit not started" in widgets["view"].footer.get_text()
    metrics = widgets["view"].info.get_text()
    assert len(metrics.splitlines()) == 4
    assert metrics.count("invalid") == 4


def test_one_list_fits_only_visible_parameters_and_freezes_yaml_initials(gui, monkeypatch):
    """A prior automatic fit, a stale second list and final repair cannot move hidden values."""
    _, ns, tmp_path = gui
    selected = ["s", "log10_B"]
    ns["GUI_PARAMETER_NAMES"] = selected
    # Even an old independent list must no longer influence the GUI optimizer.
    ns["GUI_NM_FIT_PARAMETER_NAMES"] = ["delta_comp"]
    original = ns["JOINT_INIT"].copy()
    names = ns["JOINT_PARAM_NAMES"]
    selected_indices = [names.index(name) for name in selected]
    hidden_indices = [i for i, name in enumerate(names) if name not in selected]
    incoming = original.copy()
    incoming[hidden_indices] += 0.01  # Simulate a preceding automatic prefit.
    evaluations = []
    returned_widgets = []

    def repair(theta):
        theta = theta.copy()
        theta[hidden_indices] += 0.02  # Also exercise the final repair boundary.
        return theta

    ns["repair_joint_theta"] = repair

    def likelihood(theta, page, data, delta_comp=0):
        current = np.r_[np.zeros(8), theta, delta_comp]
        np.testing.assert_array_equal(current[hidden_indices], original[hidden_indices])
        return 123.0, {"valid": True, "chi2_sed": 40.0}

    ns["log_likelihood_sed"] = likelihood

    def minimize(objective, x0, **kwargs):
        assert x0.shape == (2,)
        trial = x0 + 0.01
        evaluations.append(objective(trial))
        return SimpleNamespace(x=trial, success=True, message="test convergence")

    ns["minimize"] = minimize

    def interact(**kwargs):
        figure = plt.gcf()
        widgets = figure._ssc_prefit_widgets
        returned_widgets.append(widgets)
        assert len(widgets["sliders"]) == 2
        widgets["buttons"][0]._observers.process("clicked", None)
        widgets["buttons"][3]._observers.process("clicked", None)

    monkeypatch.setattr(plt, "show", interact)
    result = ns["interactive_joint_prefit_gui"](incoming)
    assert evaluations
    assert np.all(result[selected_indices] != original[selected_indices])
    np.testing.assert_array_equal(result[hidden_indices], original[hidden_indices])
    saved = load_legacy_fit_config(tmp_path / "saved.yaml")
    assert saved.visualization_parameters == tuple(selected)
    assert "nelder_mead_parameters" not in (tmp_path / "saved.yaml").read_text(encoding="utf-8")
    for i, name in enumerate(ns["SED_PARAM_NAMES"] + ["delta_comp"], start=8):
        assert saved.resolved_priors[name].initial == pytest.approx(result[i])
    assert len(returned_widgets[0]["view"].info.get_text().splitlines()) == 4


@pytest.mark.parametrize(
    "selected",
    [
        ("t0", "H0", "q0", "MB", "delta", "beta", "gamma", "alpha"),
        ("H0", "s"),
        None,
    ],
)
@pytest.mark.parametrize("model", ["PAge", "LCDM"])
def test_joint_gui_optimizes_selected_coordinates_and_saves_full_vector(
    gui, monkeypatch, selected, model
):
    """The real callbacks must pass all chosen coordinates into the joint objective."""
    _, ns, tmp_path = gui
    from cosmoebl.legacy_compat.config import LegacyFitConfig
    from cosmoebl.legacy_compat.parameters import parameter_names
    from cosmoebl.legacy_compat.visualization import _format_prefit_metrics

    config = LegacyFitConfig(model=model)
    ns["GUI_BASE_CONFIGURATION_PATH"].write_text(config.to_yaml())
    names = list(parameter_names(model))
    n_cosmology = 3 if model == "PAge" else 2
    n_background = len(names) - 10
    if model == "LCDM" and selected and "t0" in selected:
        selected = tuple(names[:n_background])
    selected = names if selected is None else list(selected)
    priors = config.resolved_priors
    initial = np.array([priors[name].initial for name in names])
    lower = np.array([priors[name].lower for name in names])
    upper = np.array([priors[name].upper for name in names])
    selected_indices = [names.index(name) for name in selected]
    hidden = [i for i in range(len(names)) if names[i] not in selected]
    target = initial.copy()
    target[selected_indices] += 0.002 * (upper - lower)[selected_indices]
    calls, pages, saved_figures = [], [], []

    class Catalogue:
        def __init__(self, size, attrs):
            self.size, self.attrs = size, attrs

        def __len__(self):
            return self.size

    def joint_components(theta):
        calls.append(theta.copy())
        np.testing.assert_array_equal(theta[hidden], initial[hidden])
        cost = float(np.sum(((theta - target) / (upper - lower)) ** 2))
        return dict(
            valid=True,
            lnL_total=200 - cost,
            log_posterior_total=198 - cost,
            chi2_total_residual_only=60 + cost,
            lnL_sed=123 - cost,
            chi2_sed=40 + cost,
            chi2_sed_gt10gev=7 + cost,
        )

    def optimize(objective, x0, **kwargs):
        assert len(x0) == len(selected)
        optimum = ((target - lower) / (upper - lower))[selected_indices]
        before = objective(x0)
        assert objective(optimum) == pytest.approx(-396)
        assert objective(optimum) < before
        return SimpleNamespace(x=optimum, success=True, message="test optimum")

    old_observed = ns["evaluate_observed_sed_with_ebl"]

    def observed(theta, page, energy, **kwargs):
        pages.append(page)
        return old_observed(theta, page, energy, **kwargs)

    ns.update(
        JOINT_PARAM_NAMES=names,
        JOINT_INIT=initial,
        JOINT_LOWER=lower,
        JOINT_UPPER=upper,
        GUI_PARAMETER_NAMES=selected,
        unpack_free_cosmo_theta=lambda x: dict(zip(names[:n_background], x, strict=True)),
        split_joint_theta=lambda x: (x[:n_background], x[n_background:-1]),
        COSMOLOGY_MODEL=model,
        COSMOLOGY_PARAM_NAMES=names[:n_cosmology],
        FlatLCDM=lambda *args: tuple(args),
        PAge=lambda *args: tuple(args),
        HZ_DATA=range(3),
        SN_DATA=Catalogue(5, {"sn_cache": {"n_sn": 6}}),
        QSO_DATA=Catalogue(7, {"qso_cache": {"n_qso": 8}}),
        COSMO_CONFIG={"uses_qso": True},
        log_likelihood_components_joint=joint_components,
        evaluate_observed_sed_with_ebl=observed,
        minimize=optimize,
    )

    def interact(**kwargs):
        figure = plt.gcf()
        saved_figures.append(figure)
        widgets = figure._ssc_prefit_widgets
        assert len(widgets["sliders"]) == len(selected)
        label = "ΛCDM" if model == "LCDM" else "PAge"
        assert widgets["view"].subtitle.get_text() == f"Current Cosmological Model: {label}"
        if model == "LCDM":
            assert "t0" not in selected and "q0" not in selected
        widgets["buttons"][0]._observers.process("clicked", None)
        sed_count = len(ns["SED_DATA"]["y_measure"])
        sed_names = set(ns["SED_PARAM_NAMES"]) | {"delta_comp", *names[:n_cosmology]}
        assert widgets["view"].info.get_text() == _format_prefit_metrics(
            40,
            123,
            sed_count,
            sum(name in sed_names for name in selected),
            chi2_high=7,
        )
        # Check dense (18-slider) labels at both landscape and portrait sizes.
        widgets = figure._ssc_prefit_widgets
        for width, height in [(1400, 820), (640, 720), (1024, 768)]:
            figure.set_size_inches(width / figure.dpi, height / figure.dpi)
            widgets["view"].layout()
            figure.canvas.draw()
            renderer = figure.canvas.get_renderer()
            boxes = []
            for slider in widgets["sliders"]:
                label = slider.label.get_window_extent(renderer)
                value = slider.valtext.get_window_extent(renderer)
                assert label.x0 >= 0 and value.x1 <= width
                assert label.x1 < slider.ax.bbox.x0 < slider.ax.bbox.x1 < value.x0
                boxes.append(label)
            assert all(not a.overlaps(b) for a, b in pairwise(boxes))
        widgets["buttons"][3]._observers.process("clicked", None)

    monkeypatch.setattr(plt, "show", interact)
    incoming = initial.copy()
    incoming[hidden] += 0.01  # Previous automatic prefit must not change frozen values.
    result = ns["interactive_joint_prefit_gui"](incoming)
    np.testing.assert_allclose(result, target, rtol=0, atol=1e-12)
    assert calls
    np.testing.assert_allclose(pages[-1], target[:n_cosmology], rtol=0, atol=1e-12)
    reused = load_legacy_fit_config(tmp_path / "saved.yaml")
    assert reused.visualization_parameters == tuple(selected)
    for index, name in enumerate(names):
        assert reused.resolved_priors[name].initial == pytest.approx(target[index])
