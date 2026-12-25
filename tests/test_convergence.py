"""Convergence diagnostics, including the failure they exist to catch.

The estimators are checked against cases with known answers rather than
against a reference implementation, and the gate is checked by feeding it a
reconstruction of a chain that never left its starting ball.
"""

from __future__ import annotations

import numpy as np
import pytest

from cosmoebl.inference.convergence import (
    ConvergenceError,
    diagnose,
    integrated_autocorr_time,
    split_rhat,
)


def _ar1(phi: float, n_steps: int, n_walkers: int, rng: np.random.Generator):
    """An AR(1) process, whose integrated autocorrelation time is known.

    tau_int = (1 + phi) / (1 - phi).
    """
    noise = rng.normal(size=(n_steps, n_walkers))
    chain = np.empty_like(noise)
    chain[0] = noise[0]
    for step in range(1, n_steps):
        chain[step] = phi * chain[step - 1] + noise[step]
    return chain


# --------------------------------------------------------------------------
# estimators against known answers
# --------------------------------------------------------------------------


def test_autocorr_time_of_white_noise_is_one():
    rng = np.random.default_rng(0)
    chain = rng.normal(size=(20_000, 8))
    assert integrated_autocorr_time(chain) == pytest.approx(1.0, abs=0.2)


@pytest.mark.parametrize("phi", [0.5, 0.8])
def test_autocorr_time_matches_the_ar1_analytic_value(phi):
    rng = np.random.default_rng(1)
    chain = _ar1(phi, 40_000, 8, rng)
    expected = (1.0 + phi) / (1.0 - phi)
    assert integrated_autocorr_time(chain) == pytest.approx(expected, rel=0.15)


def test_autocorr_time_rejects_a_wrongly_shaped_chain():
    with pytest.raises(ValueError, match=r"\[step, walker\]"):
        integrated_autocorr_time(np.zeros((10, 4, 2)))


def test_split_rhat_of_independent_chains_is_one():
    rng = np.random.default_rng(2)
    chain = rng.normal(size=(4_000, 16))
    assert split_rhat(chain) == pytest.approx(1.0, abs=0.02)


def test_split_rhat_detects_walkers_at_different_locations():
    rng = np.random.default_rng(3)
    chain = rng.normal(size=(2_000, 8)) + np.arange(8) * 3.0
    assert split_rhat(chain) > 1.5


def test_split_rhat_of_frozen_walkers_is_infinite():
    """No within-chain variance means R-hat cannot distinguish converged from
    completely stuck, so it says so instead of returning 1."""
    assert not np.isfinite(split_rhat(np.full((100, 8), 3.0)))


# --------------------------------------------------------------------------
# the gate
# --------------------------------------------------------------------------


def test_a_long_well_mixed_chain_passes():
    rng = np.random.default_rng(4)
    chain = rng.normal(size=(4_000, 32, 3))
    report = diagnose(chain, ["a", "b", "c"])
    assert report.is_converged, report.summary()
    assert report.publication_safe
    report.raise_if_not_converged()


def test_a_short_chain_fails_on_autocorrelation_length():
    rng = np.random.default_rng(5)
    chain = rng.normal(size=(20, 32, 2))
    report = diagnose(chain, ["a", "b"])
    assert not report.is_converged
    assert any("autocorrelation times long" in message for message in report.failures)


def test_a_chain_too_short_to_assess_says_so():
    report = diagnose(np.zeros((3, 8, 1)), ["a"])
    assert not report.is_converged
    assert any("cannot be assessed" in message for message in report.failures)


# --------------------------------------------------------------------------
# the specific failure this module exists for
# --------------------------------------------------------------------------


def _stuck_chain(rng: np.random.Generator, scatter: np.ndarray):
    """Walkers scattered around a centre that then barely move.

    The shape of the research code's quick-test settings: 38 walkers,
    2 burn-in plus 4 production steps, initialised with a per-parameter
    Gaussian scatter. Six steps is nowhere near enough for an ensemble sampler
    to leave its starting ball.
    """
    n_steps, n_walkers = 4, 38
    start = rng.normal(0.0, scatter, size=(n_walkers, scatter.size))
    drift = rng.normal(0.0, scatter * 1e-3, size=(n_steps, n_walkers, scatter.size))
    return start[None, :, :] + drift


def test_the_stuck_chain_is_rejected():
    rng = np.random.default_rng(6)
    scatter = np.array([0.03, 0.08, 0.006])  # t0, H0, q0 from the legacy code
    report = diagnose(_stuck_chain(rng, scatter), ["t0", "H0", "q0"], init_scatter=scatter)

    assert not report.is_converged
    assert not report.publication_safe
    with pytest.raises(ConvergenceError, match="not fit to produce a parameter table"):
        report.raise_if_not_converged()


def test_the_stuck_chain_reports_a_width_ratio_near_one():
    """The tell: the quoted interval is the starting ball.

    The half-widths such a chain reports are the walker initialisation
    scatter. Their ratio is what this warning surfaces.
    """
    rng = np.random.default_rng(7)
    scatter = np.array([0.03, 0.08, 0.006])
    report = diagnose(_stuck_chain(rng, scatter), ["t0", "H0", "q0"], init_scatter=scatter)

    ratios = [parameter.width_ratio for parameter in report.parameters]
    assert all(ratio is not None and ratio < 1.5 for ratio in ratios), ratios
    assert len(report.warnings) == 3
    assert all("never have left their" in message for message in report.warnings)


def test_rhat_catches_the_stuck_chain_loudly():
    """R-hat is the loudest of the three here, in the direction that surprises.

    Walkers scattered at initialisation sit at different points, so a stuck
    ensemble has between-chain variance of order the scatter and within-chain
    variance of order nothing. R-hat lands in the hundreds, not near 1.
    """
    rng = np.random.default_rng(8)
    scatter = np.array([0.03, 0.08, 0.006])
    report = diagnose(_stuck_chain(rng, scatter), ["t0", "H0", "q0"], init_scatter=scatter)

    assert all(parameter.split_rhat > 100.0 for parameter in report.parameters)
    assert all(
        any(f"{name}: split R-hat" in message for message in report.failures)
        for name in ("t0", "H0", "q0")
    )


@pytest.mark.parametrize("drift_fraction", [1e-3, 0.1, 1.0])
def test_rhat_only_passes_once_walkers_outrun_their_own_scatter(drift_fraction):
    """Where the R-hat threshold actually sits.

    R-hat ~ sqrt(1 + B / (n W)), so with two split segments it stays above
    1.01 until each walker's own spread exceeds roughly five times the spread
    between walkers. A chain that has not moved never gets there; the test
    pins the boundary so the claim in the module docstring stays honest.
    """
    rng = np.random.default_rng(12)
    scatter = 0.08
    n_steps, n_walkers = 40, 38
    start = rng.normal(0.0, scatter, size=n_walkers)
    drift = rng.normal(0.0, scatter * drift_fraction, size=(n_steps, n_walkers))
    rhat = split_rhat(start[None, :] + drift)
    assert rhat > 1.01, f"drift {drift_fraction} gave R-hat {rhat}"


def test_width_ratio_is_absent_without_an_initialisation_scatter():
    rng = np.random.default_rng(9)
    report = diagnose(rng.normal(size=(4_000, 32, 2)), ["a", "b"])
    assert all(parameter.width_ratio is None for parameter in report.parameters)
    assert not report.warnings


def test_a_healthy_chain_wider_than_its_start_does_not_warn():
    """Initialising in a tight ball and expanding is the normal case."""
    rng = np.random.default_rng(10)
    chain = rng.normal(size=(4_000, 32, 1))
    report = diagnose(chain, ["a"], init_scatter=np.array([0.01]))
    assert report.is_converged
    assert not report.warnings


# --------------------------------------------------------------------------
# report plumbing
# --------------------------------------------------------------------------


def test_summary_is_readable_and_states_the_verdict():
    rng = np.random.default_rng(11)
    report = diagnose(rng.normal(size=(4_000, 32, 2)), ["t0", "H0"])
    text = report.summary()
    assert "t0" in text and "H0" in text
    assert "R-hat" in text
    assert "converged: yes" in text


def test_diagnose_validates_its_inputs():
    with pytest.raises(ValueError, match=r"\[step, walker, parameter\]"):
        diagnose(np.zeros((10, 4)), ["a"])
    with pytest.raises(ValueError, match="names for"):
        diagnose(np.zeros((10, 4, 3)), ["a"])
    with pytest.raises(ValueError, match="init_scatter"):
        diagnose(np.zeros((10, 4, 2)), ["a", "b"], init_scatter=np.array([1.0]))


def test_summary_columns_do_not_collide_on_extreme_values():
    """A stuck chain gives R-hat in the hundreds and tau can be infinite.

    A column that overflows into its neighbour makes the report unreadable
    exactly when it matters most, so every row must split into the same number
    of whitespace-separated fields as the header.
    """
    rng = np.random.default_rng(13)
    scatter = np.array([0.03, 0.08, 0.006])
    report = diagnose(_stuck_chain(rng, scatter), ["t0", "H0", "q0"], init_scatter=scatter)

    lines = report.summary().split("\n")
    n_columns = len(lines[0].split())
    for line in lines[2 : 2 + len(report.parameters)]:
        assert len(line.split()) == n_columns, line
