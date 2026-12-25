"""Build-time inputs for the home-page SED lab (``src/components/SscLab.astro``).

The lab is the initialisation window of ``cosmoebl legacy-fit --visualize`` in
a browser: the example blazar's SED, a one-zone synchrotron + SSC model
attenuated by ``exp(-(1 + delta_comp) tau)``, ten sliders and a Nelder-Mead
button. The browser computes the synchrotron and SSC itself
(``src/lib/ssc/engine.ts``, a port of agnpy's kernels); everything that does
not move with the sliders is computed here, once, by the package:

* the detections and upper limits, split by the rule of
  ``cosmoebl.likelihood.load_sed``;
* the source identity, redshift and prepared SED from ``site/ssc-source.yaml``;
* tau and its S21 uncertainty at every detection and on the display grid, from
  the exact chain, for the background the window holds fixed;
* the luminosity distance agnpy would take from that background;
* the slider ranges, start values and Nelder-Mead settings resolved from
  ``configs/legacy_fit.yaml``, so the page carries no
  copy of either.

``scripts/ssc-prefit.ts`` then runs the fit on this file, in Node with the
page's own code, and adds the point the sliders start from.

Only the engine and PyYAML are needed: no pandas, agnpy or astropy, which the
site's build environment does not install. ``tests/test_site.py`` checks the
split against ``load_sed`` and the browser model against agnpy.
"""

from __future__ import annotations

import csv
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import yaml

from cosmoebl.cosmology import Cosmology, FlatLambdaCDM, PageCosmology
from cosmoebl.ebl import optical_depth_with_uncertainty, rescale_to_cosmology
from cosmoebl.legacy_compat.config import LegacyFitConfig, load_legacy_fit_config

REPO = Path(__file__).resolve().parents[2]
SOURCE_FILE = REPO / "site" / "ssc-source.yaml"
SOURCE = yaml.safe_load(SOURCE_FILE.read_text(encoding="utf-8"))
SED_FILE = REPO / SOURCE["sed"]
RUN_FILE = REPO / "configs" / "legacy_fit.yaml"

#: The ten sliders, in the window's order: the nine SSC parameters, then delta_comp.
PARAMETERS = (
    "log10_k",
    "s",
    "r",
    "log10_gamma_0",
    "log10_gamma_min",
    "log10_gamma_max",
    "delta_D",
    "log10_B",
    "log10_R",
    "delta_comp",
)
#: ``cosmoebl.likelihood.sed._PLANCK_EV_S``, the frequency-to-energy factor load_sed uses.
PLANCK_EV_S = 4.135667696e-15
#: astropy's megaparsec in centimetres, the unit agnpy's Blob converts D_L with.
MPC_CM = 3.085677581491367e24
#: Points on the drawn curve, and how far it runs past the outermost data, in dex.
CURVE_POINTS = 160
CURVE_MARGIN_DEX = 0.6


def _number(text: str | None) -> float:
    try:
        return float(text) if text is not None else float("nan")
    except ValueError:
        return float("nan")


def read_sed(path: Path) -> dict[str, np.ndarray]:
    """``load_sed`` without pandas: the same columns, the same detection rule."""
    # utf-8-sig: the example file starts with a byte-order mark, which pandas drops.
    with path.open(newline="", encoding="utf-8-sig") as handle:
        rows = [
            {key.strip(): value for key, value in row.items() if key is not None}
            for row in csv.DictReader(handle, skipinitialspace=True)
        ]
    column = next(name for name in ("freq.", "freq", "frequency") if name in rows[0])
    frequency = np.array([_number(row[column]) for row in rows])
    flux = np.array([_number(row["flux"]) for row in rows])
    error = np.array([_number(row["err_flux"]) for row in rows])
    flagged = np.array(
        [str(row.get("is_upper", "")).strip().lower() in {"true", "1", "yes"} for row in rows]
    )

    usable = np.isfinite(frequency) & (frequency > 0.0) & np.isfinite(flux) & (flux > 0.0)
    detected = usable & np.isfinite(error) & (error > 0.0) & ~flagged
    limits = usable & ~detected
    energy = PLANCK_EV_S * frequency
    order = np.argsort(energy[detected])
    limit_order = np.argsort(energy[limits])
    return {
        "energy_ev": energy[detected][order],
        "flux": flux[detected][order],
        "flux_error": error[detected][order],
        "upper_limit_energy_ev": energy[limits][limit_order],
        "upper_limit_flux": flux[limits][limit_order],
    }


def opacity(cosmology: Cosmology, redshift: float, energy_ev: np.ndarray, config: LegacyFitConfig):
    """Tau and sigma_tau on the desktop grid, with its energy cut and scale."""
    energy_tev = energy_ev / 1.0e12
    tau = np.zeros_like(energy_tev)
    sigma = np.zeros_like(energy_tev)
    attenuated = energy_tev >= config.min_energy_tev
    if not config.attenuation or not np.any(attenuated):
        return tau, sigma
    result = optical_depth_with_uncertainty(
        rescale_to_cosmology(cosmology),
        energy_tev[attenuated],
        z_max=redshift,
        source_redshifts=[redshift],
        redshift_step=config.redshift_step,
        n_mu=config.mu_points,
        n_integration=config.integration_points,
    )
    source_tau, source_sigma = result.at_source_redshift(redshift)
    tau[attenuated] = source_tau[0] * config.tau_scale
    if config.propagate_uncertainty:
        sigma[attenuated] = source_sigma[0] * abs(config.tau_scale)
    return tau, sigma


def build(model: str | None = None) -> dict[str, object]:
    """One fixed background, using the desktop's resolved configuration."""
    run = yaml.safe_load(RUN_FILE.read_text(encoding="utf-8"))
    run["source"] = {"name": SOURCE["name"], "redshift": SOURCE["redshift"]}
    run.setdefault("data", {})["sed"] = str(SED_FILE)
    if model is not None:
        run["model"] = model
    # Reuse the public loader, including model-specific cosmology blocks and
    # parameter overrides, without changing the user's configuration file.
    with TemporaryDirectory(prefix="cosmoebl-site-") as directory:
        path = Path(directory) / "lab.yaml"
        path.write_text(yaml.safe_dump(run), encoding="utf-8")
        config = load_legacy_fit_config(path)
    entries = {p.name: p for p in config.resolved_priors}
    redshift = config.redshift
    background = {"h0": entries["H0"].initial}
    if config.model == "PAge":
        background.update(t0=entries["t0"].initial, q0=entries["q0"].initial)
        cosmology = PageCosmology(background["t0"], background["h0"], background["q0"])
    else:
        background["omega_m"] = entries["Om0"].initial
        cosmology = FlatLambdaCDM(background["h0"], background["omega_m"])
    background["luminosity_distance_cm"] = float(cosmology.luminosity_distance(redshift)) * MPC_CM
    data = read_sed(SED_FILE)

    every = np.concatenate([data["energy_ev"], data["upper_limit_energy_ev"]])
    curve = np.logspace(
        np.log10(every.min()) - CURVE_MARGIN_DEX,
        np.log10(every.max()) + CURVE_MARGIN_DEX,
        CURVE_POINTS,
    )
    started = time.perf_counter()
    tau, sigma = opacity(cosmology, redshift, np.concatenate([data["energy_ev"], curve]), config)
    seconds = time.perf_counter() - started
    n = data["energy_ev"].size

    return {
        "model": config.model,
        "source": {"name": config.source_name, "redshift": redshift},
        "background": background,
        "accuracy": config.accuracy,
        "synchrotron_self_absorption": config.synchrotron_self_absorption,
        "detections": {
            "energy_ev": data["energy_ev"].tolist(),
            "flux": data["flux"].tolist(),
            "flux_error": data["flux_error"].tolist(),
            "tau": tau[:n].tolist(),
            "sigma_tau": sigma[:n].tolist(),
        },
        "upper_limits": {
            "energy_ev": data["upper_limit_energy_ev"].tolist(),
            "flux": data["upper_limit_flux"].tolist(),
        },
        "curve": {"energy_ev": curve.tolist(), "tau": tau[n:].tolist()},
        "parameters": [
            {
                "name": name,
                "lower": entries[name].lower,
                "upper": entries[name].upper,
                "init": entries[name].initial,
            }
            for name in PARAMETERS
        ],
        "nelder_mead": {
            **{
                key: getattr(config, f"prefit_{key}")
                for key in ("maxiter", "maxfev", "adaptive", "xatol", "fatol")
            },
            "runs": config.prefit_runs if config.prefit_enabled else 0,
        },
        "seconds_opacity": seconds,
    }


def build_models() -> dict[str, object]:
    """Bundle both backgrounds; open on the model selected in legacy_fit.yaml."""
    primary = build()
    primary["alternatives"] = [build("LCDM" if primary["model"] == "PAge" else "PAge")]
    return primary
