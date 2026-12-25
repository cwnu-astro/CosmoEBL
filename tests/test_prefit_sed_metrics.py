"""The displayed high-energy statistic uses the sampling SED error model."""

import ast

import numpy as np
import pytest

from cosmoebl.legacy_compat.runner import _reference_directory


@pytest.mark.parametrize(
    "energies",
    [
        [1e9, 1e10, 1.01e10, 1e11],
        [1e7, 1e8, 1e9, 1e10],
    ],
)
def test_high_energy_diagnostic_keeps_full_band_likelihood(energies):
    driver = _reference_directory() / "PAge_SED_EBL_visualization_on.py"
    fn = next(
        n
        for n in ast.parse(driver.read_text(encoding="utf-8")).body
        if isinstance(n, ast.FunctionDef) and n.name == "log_likelihood_sed"
    )
    model = np.array([2.0, 3.0, 4.0, 5.0])
    sigma_tau = np.array([0.1, 0.2, 0.3, 0.4])
    data = {
        "x_measure": np.array(energies),
        "y_measure": model + np.array([1.0, 2.0, 3.0, 4.0]),
        "total_err": np.array([1.0, 2.0, 3.0, 4.0]),
        # Upper limits are deliberately large; they must not enter either chi2.
        "x_upper": np.array([1e12]),
        "y_upper": np.array([1e9]),
    }
    ns = {
        "np": np,
        "PAge": object,
        "in_prior_sed": lambda _: True,
        "SED_PARAM_NAMES": list(range(9)),
        "sed_theta_to_values": lambda _: {"log10_R": 16.0},
        "completeness_amplitude": lambda x: 1 + x,
        "evaluate_observed_sed_with_ebl": lambda *a, **kw: (
            model,
            model * 2,
            model,
            model,
            np.ones(4),
            sigma_tau,
            np.ones(4) / 2,
        ),
    }
    exec(compile(ast.Module(body=[fn], type_ignores=[]), str(driver), "exec"), ns)
    lnl, comp = ns["log_likelihood_sed"](np.zeros(9), object(), data)
    variance = data["total_err"] ** 2 + (model * sigma_tau) ** 2
    terms = np.array([1.0, 4.0, 9.0, 16.0]) / variance
    expected = -0.5 * (terms.sum() + np.log(2 * np.pi * variance).sum())
    assert lnl == expected  # The original all-band objective is unchanged.
    assert comp["chi2_sed"] == terms.sum()
    assert comp["n_sed"] == 4
    if max(energies) > 1e10:
        assert comp["chi2_sed_gt10gev"] == pytest.approx(terms[2:].sum())
        assert comp["chi2_sed_gt10gev"] != pytest.approx(terms[1:].sum())
    else:
        assert np.isnan(comp["chi2_sed_gt10gev"])
