"""The two exact-EBL engines have to return the same numbers.

`legacy-fit` defaults to the packaged engine because the reference one
recomputes each of the 15 S21 error responses as its own line-of-sight
integral -- about 16 times the central curve, and the uncertainty is on the
likelihood's hot path, so it dominates a fit. The packaged engine stacks the
central field and all 15 responses and integrates once.

That is only a legitimate default if the numbers are the same, so this
compares them directly rather than trusting the argument. Measured on the
quick grid at 40 energies: 50.0 s against 1.00 s, agreeing to 8.4e-9 relative
on tau and 8.2e-9 on sigma_tau -- the size of a double-precision integral
accumulated in a different order, not a modelling difference.
"""

from __future__ import annotations

import sys
import types

import numpy as np
import pytest

from cosmoebl.legacy_compat.runner import _reference_directory

REFERENCE = _reference_directory()

# The driver's core imports sherpa's Data1D and never uses it; the same stub
# tests/test_sed.py installs avoids requiring the dependency.
_stub = types.ModuleType("sherpa.data")
_stub.Data1D = object
_package = types.ModuleType("sherpa")
_package.data = _stub
sys.modules.setdefault("sherpa", _package)
sys.modules.setdefault("sherpa.data", _stub)


@pytest.fixture(scope="module")
def legacy_core():
    if str(REFERENCE) not in sys.path:
        sys.path.insert(0, str(REFERENCE))
    return pytest.importorskip("s21_page_tau_exact_core")


# A grid coarse enough to run in seconds. Agreement is a property of the two
# implementations, not of how finely either is sampled.
GRID = {"redshift_step": 0.25, "ebl_integration": 60, "n_mu": 8}
PAGE = {"t0_gyr": 13.72, "h0_km_s_mpc": 69.1, "q0": -0.471}
REDSHIFT = 1.6772
ENERGY_TEV = np.geomspace(2.0e-3, 20.0, 12)


def _packaged(energy, *, with_uncertainty):
    from cosmoebl.cosmology import PageCosmology
    from cosmoebl.ebl import (
        optical_depth,
        optical_depth_with_uncertainty,
        rescale_to_cosmology,
    )

    density = rescale_to_cosmology(
        PageCosmology(
            t0_gyr=PAGE["t0_gyr"],
            h0=PAGE["h0_km_s_mpc"],
            q0=PAGE["q0"],
            z_max=max(10.0, REDSHIFT),
        )
    )
    common = dict(
        z_max=REDSHIFT,
        source_redshifts=[REDSHIFT],
        redshift_step=GRID["redshift_step"],
        n_mu=GRID["n_mu"],
        n_integration=GRID["ebl_integration"],
    )
    if not with_uncertainty:
        grid = optical_depth(density, energy, **common)
        return np.asarray(grid.at_source_redshift(REDSHIFT), dtype=float).reshape(-1), None
    answer = optical_depth_with_uncertainty(density, energy, **common)
    tau_rows, sigma_rows = answer.at_source_redshift(REDSHIFT)
    return (
        np.asarray(tau_rows, dtype=float).reshape(-1),
        np.asarray(sigma_rows, dtype=float).reshape(-1),
    )


def _relative(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    scale = np.maximum(np.abs(a), np.abs(b))
    ok = scale > 0.0
    return float(np.max(np.abs(a[ok] - b[ok]) / scale[ok])) if np.any(ok) else 0.0


@pytest.mark.slow
@pytest.mark.regression
def test_central_tau_agrees_with_the_reference_core(legacy_core):
    reference = legacy_core.compute_central_tau_for_page(
        **PAGE, source_redshift=REDSHIFT, energy_tev=ENERGY_TEV, **GRID
    )
    ours, _ = _packaged(ENERGY_TEV, with_uncertainty=False)
    legacy_tau = np.asarray(reference["tau"], dtype=float)

    assert ours.shape == legacy_tau.shape
    assert np.all(np.isfinite(ours)) and np.all(ours >= 0.0)
    # 1e-6 leaves room for a different summation order on a coarser grid than
    # the one the 8.4e-9 above was measured on.
    assert _relative(legacy_tau, ours) < 1.0e-6


@pytest.mark.slow
@pytest.mark.regression
def test_uncertainty_agrees_with_the_per_response_reference(legacy_core):
    """The 16-in-one-pass propagation against the 15 separate integrals."""
    reference = legacy_core.compute_tau_with_s21_uncertainty_for_page(
        **PAGE,
        source_redshift=REDSHIFT,
        energy_tev=ENERGY_TEV,
        **GRID,
        n_realizations=0,
    )
    tau, sigma = _packaged(ENERGY_TEV, with_uncertainty=True)

    assert _relative(np.asarray(reference["tau"], dtype=float), tau) < 1.0e-6
    assert _relative(np.asarray(reference["sigma_tau"], dtype=float), sigma) < 1.0e-6
    assert np.all(sigma >= 0.0)


def test_the_engine_switch_is_wired_through_the_configuration():
    from dataclasses import replace

    from cosmoebl.legacy_compat import LegacyFitConfig, load_legacy_fit_config
    from cosmoebl.legacy_compat.config import OPACITY_ENGINES

    base = load_legacy_fit_config(profile="quick")
    assert base.engine == "packaged", "the fast engine is the default"
    for engine in OPACITY_ENGINES:
        assert replace(base, engine=engine).environment()["EXACT_EBL_ENGINE"] == engine

    with pytest.raises(ValueError, match=r"opacity\.engine"):
        LegacyFitConfig(engine="numpy")


def test_the_driver_dispatches_on_the_engine():
    """Both branches exist in the driver, and the default is the fast one."""
    source = (REFERENCE / "PAge_SED_EBL_visualization_on.py").read_text(encoding="utf-8")
    assert 'os.environ.get("EXACT_EBL_ENGINE", "packaged")' in source
    assert source.count('if EXACT_EBL_ENGINE == "packaged":') == 2
    # The reference calls must still be reachable, or "legacy" would be a lie.
    assert "compute_central_tau_for_page(" in source
    assert "compute_tau_with_s21_uncertainty_for_page(" in source


def test_a_config_file_can_ask_for_the_reference_engine(tmp_path):
    from cosmoebl.legacy_compat import load_legacy_fit_config

    path = tmp_path / "slow.yaml"
    path.write_text("opacity:\n  engine: legacy\n", encoding="utf-8")
    configuration = load_legacy_fit_config(path)
    assert configuration.engine == "legacy"
    assert configuration.environment()["EXACT_EBL_ENGINE"] == "legacy"
