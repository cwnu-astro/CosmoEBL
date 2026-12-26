"""Regression checks for the legacy CLI prefit control (no full MCMC required)."""

import ast
import contextlib
import importlib.util
import io
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from cosmoebl.io import provenance
from cosmoebl.legacy_compat import runner
from cosmoebl.pipeline.cli import main

# A `core + fit` install has neither agnpy nor matplotlib, and the runner
# refuses to start a run without them, so the test that expects one to start
# has nothing to say in that environment.
HAVE_EXTRAS = all(importlib.util.find_spec(name) is not None for name in runner.REQUIRED_MODULES)


class LegacyNmRunsTests(unittest.TestCase):
    @unittest.skipUnless(HAVE_EXTRAS, "legacy-fit needs the sed, fit and viz extras")
    def test_visualization_run_uses_window_backend_and_prepares_save_file(self):
        with (
            tempfile.TemporaryDirectory() as directory,
            tempfile.TemporaryDirectory() as raw,
        ):
            for name in runner._REQUIRED_RAW:
                (Path(raw) / name).touch()
            config_path = Path(directory) / "visual.yaml"
            config_path.write_text(
                """visualization:
  enabled: true
  parameters: [log10_k, delta_comp]
  nelder_mead_parameters: [delta_comp]
  save_file: selected-initial.yaml
""",
                encoding="utf-8",
            )
            configuration = runner.load_legacy_fit_config(config_path)

            def launch(command, **kwargs):
                env = kwargs["env"]
                self.assertEqual(env["SHOW_INTERACTIVE_PREFIT_GUI"], "1")
                self.assertNotEqual(env.get("MPLBACKEND", "").lower(), "agg")
                # Against the resolved directory: the runner resolves what it
                # is given, and on a Windows runner whose user name is over
                # eight characters TemporaryDirectory hands back the 8.3 form
                # (RUNNER~1), which is the same directory spelt differently.
                self.assertEqual(
                    Path(env["GUI_INITIAL_PARAMETERS_PATH"]),
                    Path(directory).resolve() / "selected-initial.yaml",
                )
                self.assertTrue(Path(env["GUI_BASE_CONFIGURATION_PATH"]).exists())
                for path in runner.legacy_output_manifest(directory).values():
                    path.touch()

                class Process:
                    def __init__(self):
                        self.stdout = []

                    @staticmethod
                    def wait():
                        return 0

                return Process()

            with (
                patch.object(runner.subprocess, "Popen", side_effect=launch),
                patch.object(provenance, "run_provenance", side_effect=dict),
                patch.object(runner, "_raw_directory", return_value=Path(raw)),
                patch.dict(os.environ, {"MPLBACKEND": "Agg"}, clear=False),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                artifacts = runner.run_fl16y_legacy_fit(
                    configuration=configuration,
                    output_directory=directory,
                )
            self.assertTrue(artifacts.complete)

    @unittest.skipUnless(HAVE_EXTRAS, "legacy-fit needs the sed, fit and viz extras")
    def test_cli_forwards_runs_to_reference_process(self):
        """What the CLI puts in the child's environment, without a real fit.

        The catalogues under data/raw are not in git, and this test is about
        argument plumbing rather than about them, so it points the runner at a
        directory of empty stand-ins. Their contents are never read: Popen is
        replaced too.
        """
        for value in (None, 0, 1, 3, 5):
            with (
                self.subTest(value=value),
                tempfile.TemporaryDirectory() as directory,
                tempfile.TemporaryDirectory() as raw,
            ):
                for name in runner._REQUIRED_RAW:
                    (Path(raw) / name).touch()
                expected = 3 if value is None else value

                def launch(command, *, expected=expected, directory=directory, **kwargs):
                    env = kwargs["env"]
                    self.assertEqual(env["AUTO_NM_N_RUNS"], str(expected))
                    self.assertEqual(
                        env["RUN_AUTOMATED_NELDERMEAD_PREFIT"], "0" if expected == 0 else "1"
                    )
                    for path in runner.legacy_output_manifest(directory).values():
                        path.touch()

                    class Process:
                        def __init__(self):
                            self.stdout = []

                        def wait(self):
                            return 0

                    return Process()

                argv = ["legacy-fit", "--out", directory]
                if value is not None:
                    argv += ["--nm-runs", str(value)]
                with (
                    patch.object(runner.subprocess, "Popen", side_effect=launch),
                    patch.object(provenance, "run_provenance", side_effect=dict),
                    patch.object(runner, "_raw_directory", return_value=Path(raw)),
                    contextlib.redirect_stdout(io.StringIO()),
                ):
                    self.assertEqual(main(argv), 0)

    def test_cli_rejects_invalid_runs(self):
        for value in ("-1", "1.5", "abc"):
            with self.subTest(value=value), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as error:
                    main(["legacy-fit", "--nm-runs", value])
                self.assertEqual(error.exception.code, 2)

    def test_python_api_rejects_invalid_runs_before_creating_output(self):
        for value in (-1, 1.5, True, "1"):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "nm_runs"):
                    runner.run_fl16y_legacy_fit(nm_runs=value)

    def test_reference_zero_runs_skips_optimizer(self):
        # Execute the real configuration and prefit function in isolation from
        # expensive catalogue loading and model construction at module import.
        path = runner._reference_directory() / "PAge_SED_EBL_visualization_on.py"
        tree = ast.parse(path.read_text(encoding="utf-8"))
        nodes = []
        for node in tree.body:
            if isinstance(node, ast.Assign) and any(
                isinstance(t, ast.Name) and t.id == "AUTO_NM_N_RUNS" for t in node.targets
            ):
                nodes.append(node)
            elif isinstance(node, ast.If) and any(
                isinstance(n, ast.Name) and n.id == "AUTO_NM_N_RUNS" for n in ast.walk(node.test)
            ):
                nodes.append(node)
            elif (
                isinstance(node, ast.FunctionDef) and node.name == "automated_sed_neldermead_prefit"
            ):
                nodes.append(node)
        namespace = {
            "os": os,
            "np": np,
            "RUN_AUTOMATED_NELDERMEAD_PREFIT": True,
            "repair_joint_theta": lambda theta: theta.copy(),
        }
        with patch.dict(os.environ, {"AUTO_NM_N_RUNS": "0"}):
            exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), namespace)
        initial = np.array([1.0, 2.0])
        with contextlib.redirect_stdout(io.StringIO()):
            result = namespace["automated_sed_neldermead_prefit"](initial, 0)
        np.testing.assert_array_equal(result, initial)


if __name__ == "__main__":
    unittest.main()
