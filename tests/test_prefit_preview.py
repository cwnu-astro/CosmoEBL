"""Preview scheduling must never block slider callbacks or race the optimizer."""

from __future__ import annotations

import ast
import threading
from pathlib import Path

import pytest

from cosmoebl.legacy_compat.visualization import _LatestPreview


def test_prefit_metrics_use_full_likelihood_for_bic():
    from cosmoebl.legacy_compat.visualization import _format_prefit_metrics

    # 50 detections, ten SED parameters: dof=40, BIC=10*ln(50)-2*123.
    lines = _format_prefit_metrics(100, 123, 50, 10, chi2_high=6.25).splitlines()
    assert lines == [
        r"$\ln\mathcal{L}_{\rm SED}=123.00$",
        r"$\chi^2_{>10\,\mathrm{GeV}}=6.25$",
        r"$\chi^2_{\rm red,SED}=2.50$",
        r"$\mathrm{BIC}_{\rm SED}=-206.88$",
    ]


def test_prefit_metrics_do_not_invent_degrees_of_freedom():
    from cosmoebl.legacy_compat.visualization import _format_prefit_metrics

    lines = _format_prefit_metrics(100, 123, 10, 10).splitlines()
    assert "invalid" in lines[2]
    assert "invalid" not in lines[3]
    assert "invalid" in _format_prefit_metrics(100, 123, 0, 10).splitlines()[3]
    assert "N/A" in lines[1]


class Timer:
    def __init__(self):
        self.starts = 0

    def add_callback(self, callback):
        self.callback = callback

    def start(self):
        self.starts += 1

    def stop(self):
        pass


class Canvas:
    def new_timer(self, **kwargs):
        return Timer()


def test_slider_requests_return_while_calculation_is_busy_and_only_latest_is_painted():
    started, release = threading.Event(), threading.Event()
    calls, painted, paint_threads = [], [], []
    owner = threading.get_ident()

    def compute(state):
        assert threading.get_ident() != owner
        calls.append(state)
        if state == 1:
            started.set()
            assert release.wait(5)
        return state * 2

    def display(state, value, error):
        paint_threads.append(threading.get_ident())
        painted.append((state, value, error))

    preview = _LatestPreview(Canvas(), compute, display, lambda *a, **k: None)
    try:
        preview.request(1)
        preview._tick()
        assert started.wait(5)
        # The worker cannot finish before these requests have returned.
        for value in range(2, 101):
            preview.request(value)
        assert not release.is_set()
        assert calls == [1]
        assert preview._timer.starts == 1  # Continuous dragging must not restart the timer.
        release.set()
        preview._future.result(timeout=5)
        preview._tick()
        preview._future.result(timeout=5)
        preview._tick()
        assert calls == [1, 100]
        assert painted == [(100, 200, None)]
        assert paint_threads == [owner]
    finally:
        release.set()
        preview.close()


def test_optimizer_waits_for_running_preview_discards_pending_and_runs_exclusively():
    started, draining, release = threading.Event(), threading.Event(), threading.Event()
    active = [False]
    calls, painted = [], []
    owner = threading.get_ident()

    def compute(state):
        calls.append(state)
        active[0] = True
        if state == 1:
            started.set()
            assert release.wait(5)
        active[0] = False
        return state

    def status(*args, fitting=False):
        if fitting:
            draining.set()

    preview = _LatestPreview(Canvas(), compute, lambda *a: painted.append(a), status)
    try:
        preview.request(1)
        preview._tick()
        assert started.wait(5)
        preview.request(2)

        def finish_worker():
            assert draining.wait(5)
            release.set()

        helper = threading.Thread(target=finish_worker)
        helper.start()

        def optimizer(_event):
            assert threading.get_ident() == owner
            assert not active[0]
            preview.request(3)  # Nested GUI events during fit cannot start work.
            preview._tick()
            assert calls == [1]
            return 42

        assert preview.exclusive(optimizer, None) == 42
        helper.join(timeout=5)
        assert painted == []
        assert preview._pending[1] == 2
        preview.request(4)
        preview._tick()
        preview._future.result(timeout=5)
        preview._tick()
        assert calls == [1, 4]
        assert painted == [(4, 4, None)]
    finally:
        release.set()
        preview.close()


def test_failed_preview_can_recover_and_close_prevents_late_rendering():
    def compute(state):
        if state == 0:
            raise ValueError("invalid preview")
        return state

    painted = []
    preview = _LatestPreview(Canvas(), compute, lambda *a: painted.append(a), lambda *a, **k: None)
    preview.render_now(0)
    assert isinstance(painted[-1][2], ValueError)
    preview.request(1)
    preview._tick()
    preview._future.result(timeout=5)
    preview._tick()
    assert painted[-1] == (1, 1, None)
    preview.request(2)
    preview._tick()
    preview.close()
    count = len(painted)
    preview.request(3)
    preview._tick()
    preview.render_now(4)
    assert len(painted) == count


def test_sed_only_objective_and_likelihood_adapter_remain_unchanged():
    root = Path(__file__).resolve().parents[1]
    original = root / "legacy/PAge_SED_EBL_visualization_on.py"
    if not original.exists():
        pytest.skip("untouched research script not available")
    current = root / "src/cosmoebl/legacy_compat/reference/PAge_SED_EBL_visualization_on.py"

    def source_tree(path):
        # Normalize the established public parameter renames before comparing
        # expressions with the read-only research baseline.
        class CanonicalNames(ast.NodeTransformer):
            def visit_Constant(self, node):
                if isinstance(node.value, str):
                    node.value = {"p1": "s", "log10_gamma_b": "log10_gamma_0"}.get(
                        node.value, node.value
                    )
                return node

        return CanonicalNames().visit(ast.parse(path.read_text(encoding="utf-8")))

    def numerical_callbacks(path):
        tree = source_tree(path)
        gui = next(
            n
            for n in tree.body
            if isinstance(n, ast.FunctionDef) and n.name == "interactive_joint_prefit_gui"
        )
        # The explicit joint-fit branch is new; the SED-only numerical path
        # must still match the untouched research code exactly.
        for node in ast.walk(gui):
            if isinstance(node, ast.FunctionDef) and node.name == "objective":
                node.body = [
                    statement
                    for statement in node.body
                    if not (
                        isinstance(statement, ast.If)
                        and isinstance(statement.test, ast.Name)
                        and statement.test.id == "joint_fit"
                    )
                ]
        return {
            node.name: ast.dump(node, include_attributes=False)
            for node in ast.walk(gui)
            if isinstance(node, ast.FunctionDef) and node.name in {"objective", "sed_metrics"}
        }

    before, after = numerical_callbacks(original), numerical_callbacks(current)
    assert set(before) == {"objective", "sed_metrics"}
    assert before == after
    names = {"log_probability_joint", "log_likelihood_components_joint", "log_likelihood_sed"}

    def likelihoods(path):
        tree = source_tree(path)
        # Only the new reporting-only subset sum and its returned field may
        # differ. Keep checking every sampling expression against legacy/.
        # Its threshold and propagated variance are tested numerically in
        # test_prefit_sed_metrics.py.
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name == "log_likelihood_sed":
                node.body = [
                    statement
                    for statement in node.body
                    if not (
                        isinstance(statement, ast.Assign)
                        and isinstance(statement.targets[0], ast.Name)
                        and statement.targets[0].id in {"high_energy", "chi2_sed_gt10gev"}
                    )
                ]
                for child in ast.walk(node):
                    if isinstance(child, ast.Dict):
                        pairs = [
                            (k, v)
                            for k, v in zip(child.keys, child.values, strict=True)
                            if not (isinstance(k, ast.Constant) and k.value == "chi2_sed_gt10gev")
                        ]
                        child.keys = [k for k, _ in pairs]
                        child.values = [v for _, v in pairs]

        class DefaultPageFactory(ast.NodeTransformer):
            # Expand the new model factory to its unchanged default PAge call;
            # LCDM background/SED and opacity are checked against the supplied script.
            def visit_Call(self, node):
                node = self.generic_visit(node)
                if isinstance(node.func, ast.Name) and node.func.id == "_make_cosmology":
                    return ast.Call(
                        func=ast.Name(id="PAge", ctx=ast.Load()),
                        args=[
                            ast.Subscript(
                                value=node.args[0], slice=ast.Constant(name), ctx=ast.Load()
                            )
                            for name in ("t0", "H0", "q0")
                        ],
                        keywords=[],
                    )
                return node

        tree = DefaultPageFactory().visit(tree)
        return {
            node.name: ast.dump(node, include_attributes=False)
            for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name in names
        }

    assert likelihoods(original) == likelihoods(current)


def test_fit_start_recovery_respects_frozen_coordinates_and_does_not_mutate_inputs():
    from cosmoebl.legacy_compat.visualization import _choose_fit_start

    current = {"free": 0, "fixed": 7}
    backup = {"free": 2, "fixed": 99}
    start, recovered = _choose_fit_start(
        current, ["free"], [None, backup], lambda p: p["free"] > 1 and p["fixed"] == 7
    )
    assert recovered and start == {"free": 2, "fixed": 7}
    assert current == {"free": 0, "fixed": 7}
    assert _choose_fit_start(current, ["fixed"], [backup], lambda p: p["free"] > 1) == (None, False)
