"""Exercise the real reference functions without catalogue loading at import."""

import ast
import contextlib
import io
import time
import unittest
from multiprocessing import get_context
from multiprocessing.pool import ThreadPool

import emcee
import numpy as np


def objective(theta):
    return -0.5 * float(theta @ theta) if theta[0] > 0 else -np.inf


def load_functions():
    from cosmoebl.legacy_compat.runner import _reference_directory

    path = _reference_directory() / "PAge_SED_EBL_visualization_on.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    names = {
        "initialise_walkers_joint",
        "_sample_joint",
        "_run_emcee_with_progress",
        "_format_duration",
    }
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    env = dict(
        np=np,
        time=time,
        emcee=emcee,
        N_WALKERS=8,
        NDIM_JOINT=2,
        JOINT_LOWER=np.array([-1.0, -1.0]),
        JOINT_UPPER=np.array([1.0, 1.0]),
        COSMO_PARAM_NAMES=["a"],
        SED_PARAM_NAMES=[],
        COSMO_FREE_SCATTER=np.array([0.7]),
        COMPLETENESS_DELTA_SCATTER=0.7,
        repair_joint_theta=lambda x: x.copy(),
        log_probability_joint=objective,
        N_BURN=2,
        N_STEPS=4,
        _local_timestamp=lambda: "test",
    )
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), env)
    return env


def serial_baseline(center: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Initialise joint walkers; SSC widths match the standalone script exactly."""
    pos = np.empty((N_WALKERS, NDIM_JOINT), dtype=float)
    widths = JOINT_UPPER - JOINT_LOWER
    scales = np.maximum(1.0e-4 * widths, 1.0e-5)
    # Preserve the pre-existing scales for the sampled nuisance parameters.
    scales[: len(COSMO_PARAM_NAMES)] = np.maximum(
        COSMO_FREE_SCATTER,
        1.0e-5,
    )
    comp_index = len(COSMO_PARAM_NAMES) + len(SED_PARAM_NAMES)
    scales[comp_index] = float(COMPLETENESS_DELTA_SCATTER)

    for i in range(N_WALKERS):
        for _ in range(10000):
            trial = np.asarray(center, dtype=float) + rng.normal(0.0, scales, size=NDIM_JOINT)
            for j in range(NDIM_JOINT):
                if trial[j] <= JOINT_LOWER[j] or trial[j] >= JOINT_UPPER[j]:
                    width = JOINT_UPPER[j] - JOINT_LOWER[j]
                    trial[j] = rng.uniform(
                        JOINT_LOWER[j] + 1.0e-6 * width,
                        JOINT_UPPER[j] - 1.0e-6 * width,
                    )
            trial = repair_joint_theta(trial)
            if np.isfinite(log_probability_joint(trial)):
                pos[i] = trial
                break
        else:
            raise RuntimeError(
                "Failed to initialise joint walkers inside the prior and finite likelihood."
            )
    return pos


class InitializationSpeedTests(unittest.TestCase):
    def test_parallel_rejections_preserve_coordinates_and_rng(self):
        for batch_size in (1, 2, 4, 8):
            with self.subTest(batch_size=batch_size), get_context("spawn").Pool(2) as pool:
                env = load_functions()
                reference = type(serial_baseline)(serial_baseline.__code__, env)
                old_rng = np.random.default_rng(42)
                expected = reference(np.zeros(2), old_rng)
                new_rng = np.random.default_rng(42)
                output = io.StringIO()
                with contextlib.redirect_stdout(output):
                    actual, logp = env["initialise_walkers_joint"](
                        np.zeros(2), new_rng, pool=pool, batch_size=batch_size, return_log_prob=True
                    )
                np.testing.assert_array_equal(actual, expected)
                np.testing.assert_array_equal(logp, [objective(x) for x in expected])
                self.assertEqual(new_rng.bit_generator.state, old_rng.bit_generator.state)
                self.assertIn("8/8", output.getvalue())
                self.assertIn("rejected=", output.getvalue())

    def test_default_return_remains_coordinates(self):
        env = load_functions()
        with contextlib.redirect_stdout(io.StringIO()):
            actual = env["initialise_walkers_joint"](np.zeros(2), np.random.default_rng(42))
        self.assertEqual(actual.shape, (8, 2))

    def test_cached_initial_state_preserves_chain_and_saves_evaluations(self):
        env = load_functions()
        calls = []

        def counted(theta):
            calls.append(theta.copy())
            return objective(theta)

        env["log_probability_joint"] = counted
        reference = type(serial_baseline)(serial_baseline.__code__, env)
        coords = reference(np.zeros(2), np.random.default_rng(42))
        # emcee proposes from the global numpy RandomState, so seeding it is
        # what makes the two samplers step-for-step comparable.
        np.random.seed(17)  # noqa: NPY002
        old = emcee.EnsembleSampler(8, 2, counted)
        old_state = old.run_mcmc(coords, 2)
        old.reset()
        old.run_mcmc(old_state, 4)
        old_count = len(calls)
        for workers in (1, 4):
            with self.subTest(workers=workers), ThreadPool(workers) as pool:
                calls.clear()
                np.random.seed(17)  # noqa: NPY002
                with contextlib.redirect_stdout(io.StringIO()):
                    new = env["_sample_joint"](
                        np.zeros(2),
                        np.random.default_rng(42),
                        pool=pool if workers > 1 else None,
                        init_batch_size=workers,
                    )
                np.testing.assert_array_equal(new.get_chain(), old.get_chain())
                np.testing.assert_array_equal(new.get_log_prob(), old.get_log_prob())
                self.assertEqual(len(calls), old_count - 8)

    def test_retry_limit_is_preserved(self):
        env = load_functions()
        calls = []

        def invalid(theta):
            calls.append(1)
            return -np.inf

        env["log_probability_joint"] = invalid
        with contextlib.redirect_stdout(io.StringIO()), self.assertRaises(RuntimeError):
            env["initialise_walkers_joint"](np.zeros(2), np.random.default_rng(42))
        self.assertEqual(len(calls), 10000)


if __name__ == "__main__":
    unittest.main()
