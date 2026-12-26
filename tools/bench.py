"""Regenerate the timing tables quoted in the documentation.

Every performance figure in the two READMEs, CLAUDE.md and the architecture page
(site/src/content/docs/project/architecture.md) is a
measurement. This script is how those measurements are made, so that when
something changes the number can be re-made rather than re-typed.

    .venv/Scripts/python.exe tools/bench.py            # everything available
    .venv/Scripts/python.exe tools/bench.py --json out.json

It measures what it can and says what it skipped: the cosmology-only terms
need data/raw/, the SED terms need agnpy and the example SED, and the emulated
opacity lookup builds a deliberately tiny emulator first (lookup cost does not
depend on node count).
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
import warnings
from collections.abc import Callable
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))
warnings.simplefilter("ignore")

from cosmoebl import __version__  # noqa: E402
from cosmoebl.cosmology import PageCosmology  # noqa: E402

SED_CSV = REPO / "legacy" / "example_sed" / "FL16Y J0159.5+1046_fit_data.csv"
REDSHIFT = 1.6772
SSC_INIT = {
    "log10_k": -5.885,
    "s": 2.558,
    "r": 0.645,
    "log10_gamma_0": 4.253,
    "log10_gamma_min": 1.631,
    "log10_gamma_max": 7.295,
    "delta_D": 29.005,
    "log10_B": -0.584,
    "log10_R": 16.7,
}
NUISANCE = {"MB": -19.377, "delta": 0.2248, "beta": 7.68, "gamma": 0.579, "alpha": 0.672}
SCIENCE_CALLS = 64 * 2800


def timed(function: Callable[[], object], repeats: int) -> float:
    """Median wall time per call in seconds, after one warm-up call."""
    function()
    samples = []
    for _ in range(repeats):
        started = time.perf_counter()
        function()
        samples.append(time.perf_counter() - started)
    return float(np.median(samples))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--json", type=Path, help="also write the numbers here")
    args = parser.parse_args()

    rows: list[tuple[str, float | None, str]] = []
    cosmology = PageCosmology(13.72, 69.1, -0.471)

    rows.append(
        (
            "PageCosmology construction",
            timed(lambda: PageCosmology(13.72, 69.1, -0.471), 200),
            "",
        )
    )

    # -- cosmology-only likelihood terms ------------------------------------
    try:
        from cosmoebl.likelihood import (
            HubbleLikelihood,
            QuasarLikelihood,
            SupernovaLikelihood,
            load_hubble_data,
            load_quasar_data,
            load_supernova_data,
        )

        hz = HubbleLikelihood(load_hubble_data(search_from=REPO))
        sn = SupernovaLikelihood(load_supernova_data(search_from=REPO))
        qso = QuasarLikelihood(load_quasar_data(search_from=REPO))
        rows.append(("H(z) term (32 points)", timed(lambda: hz(cosmology, NUISANCE), 50), ""))
        rows.append(("SNe term (1701x1701 cov)", timed(lambda: sn(cosmology, NUISANCE), 50), ""))
        rows.append(("quasar term (2342 points)", timed(lambda: qso(cosmology, NUISANCE), 50), ""))
    except Exception as error:  # data/raw absent, most likely
        rows.append(("H(z) + SNe + quasar terms", None, f"skipped: {error}"))

    # -- opacity, emulated ---------------------------------------------------
    try:
        from cosmoebl.ebl.emulator import OpacityEmulator, PageBounds

        # 4 nodes per axis is the documented production configuration (cubic
        # interpolation kicks in at 4); 'quick' accuracy keeps the build to
        # seconds and does not change the lookup cost.
        box = PageBounds((13.5, 14.0), (68.0, 70.0), (-0.55, -0.40))
        emulator = OpacityEmulator.build(
            box, np.logspace(-2, 0.7, 60), z_max=2.0, n_nodes=4, accuracy="quick"
        )
        rows.append(
            (
                "opacity lookup, emulated (60 energies, 4^3 cubic)",
                timed(lambda: emulator.at_source_redshift(13.72, 69.1, -0.471, REDSHIFT), 500),
                "with source-redshift interpolation",
            )
        )
    except Exception as error:
        rows.append(("opacity lookup, emulated", None, f"skipped: {error}"))

    # -- opacity, exact: the two engines legacy-fit can choose between --------
    # This pair is the whole argument for `opacity.engine: packaged`. Both
    # integrate the same equations on the same grid; the reference recomputes
    # each of the 15 S21 error responses as its own line-of-sight integral,
    # the packaged one stacks all 16 fields and integrates once. Since the
    # uncertainty is on the likelihood's hot path, this ratio is most of a
    # fit's runtime.
    try:
        from cosmoebl.ebl import (
            optical_depth,
            optical_depth_with_uncertainty,
            rescale_to_cosmology,
        )
        from cosmoebl.legacy_compat.config import ACCURACY_PRESETS

        energies = np.geomspace(1.0e-3, 30.0, 40)
        for accuracy in ("quick", "science"):
            preset = ACCURACY_PRESETS[accuracy]
            grid = dict(
                z_max=REDSHIFT,
                source_redshifts=[REDSHIFT],
                redshift_step=float(preset["redshift_step"]),
                n_mu=int(preset["mu_points"]),
                n_integration=int(preset["integration_points"]),
            )

            # Rebuilt per call because the MCMC visits a new cosmology every
            # time; it is 1.8 ms against a 1 s integral either way.
            def packaged_central(grid=grid):
                density = rescale_to_cosmology(PageCosmology(13.72, 69.1, -0.471, z_max=10.0))
                return optical_depth(density, energies, **grid)

            def packaged_with_sigma(grid=grid):
                density = rescale_to_cosmology(PageCosmology(13.72, 69.1, -0.471, z_max=10.0))
                return optical_depth_with_uncertainty(density, energies, **grid)

            repeats = 3 if accuracy == "quick" else 1
            rows.append(
                (
                    f"exact tau, packaged engine, {accuracy} (40 energies)",
                    timed(packaged_central, repeats),
                    "",
                )
            )
            rows.append(
                (
                    f"exact tau and sigma_tau, packaged engine, {accuracy}",
                    timed(packaged_with_sigma, repeats),
                    "16 fields in one pass",
                )
            )
    except Exception as error:
        rows.append(("exact opacity, packaged engine", None, f"skipped: {error}"))

    try:
        import types

        from cosmoebl.legacy_compat.config import ACCURACY_PRESETS
        from cosmoebl.legacy_compat.runner import _reference_directory

        stub = types.ModuleType("sherpa.data")
        stub.Data1D = object
        package = types.ModuleType("sherpa")
        package.data = stub
        sys.modules.setdefault("sherpa", package)
        sys.modules.setdefault("sherpa.data", stub)
        sys.path.insert(0, str(_reference_directory()))
        import s21_page_tau_exact_core as reference_core

        energies = np.geomspace(1.0e-3, 30.0, 40)
        page = dict(t0_gyr=13.72, h0_km_s_mpc=69.1, q0=-0.471, source_redshift=REDSHIFT)
        for accuracy in ("quick", "science"):
            preset = ACCURACY_PRESETS[accuracy]
            call = dict(
                energy_tev=energies,
                redshift_step=float(preset["redshift_step"]),
                ebl_integration=int(preset["integration_points"]),
                n_mu=int(preset["mu_points"]),
            )
            rows.append(
                (
                    f"exact tau, legacy engine, {accuracy} (40 energies)",
                    timed(
                        lambda c=call: reference_core.compute_central_tau_for_page(**page, **c), 1
                    ),
                    "",
                )
            )
            rows.append(
                (
                    f"exact tau and sigma_tau, legacy engine, {accuracy}",
                    timed(
                        lambda c=call: reference_core.compute_tau_with_s21_uncertainty_for_page(
                            **page, **c, n_realizations=0
                        ),
                        1,
                    ),
                    "15 responses, one integral each",
                )
            )
    except Exception as error:
        rows.append(("exact opacity, legacy engine", None, f"skipped: {error}"))

    # -- the SED forward model and likelihood --------------------------------
    sed_seconds: float | None = None
    try:
        from cosmoebl.likelihood.sed import SedLikelihood, load_sed
        from cosmoebl.sed import SscParameters, intrinsic_sed
        from cosmoebl.sed.model import SSC_PARAMETER_NAMES

        data = load_sed(SED_CSV, source_name="FL16Y J0159.5+1046", redshift=REDSHIFT)
        ssc = SscParameters.from_vector([SSC_INIT[name] for name in SSC_PARAMETER_NAMES])
        energy = data.energy_ev
        rows.append(
            (
                f"agnpy Syn+SSC forward model ({energy.size} energies)",
                timed(lambda: intrinsic_sed(ssc, cosmology, REDSHIFT, energy), 10),
                "",
            )
        )

        def zero_opacity(c, z, e):
            return np.zeros_like(e), np.zeros_like(e)

        likelihood = SedLikelihood(data, zero_opacity)
        params = {**SSC_INIT, "delta_comp": 0.0}
        sed_seconds = timed(lambda: likelihood(cosmology, params), 10)
        rows.append(("SED likelihood, opacity at zero cost", sed_seconds, ""))
    except Exception as error:
        rows.append(("agnpy forward model / SED likelihood", None, f"skipped: {error}"))

    # -- report ------------------------------------------------------------
    print(
        f"cosmoebl {__version__} | {platform.python_implementation()} {platform.python_version()}"
        f" | {platform.system()} {platform.machine()} | numpy {np.__version__}"
    )
    print()
    print("| component | measured |")
    print("|---|---|")
    for label, seconds, note in rows:
        cell = "skipped" if seconds is None else _fmt(seconds)
        suffix = f" -- {note}" if note else ""  # ASCII: GBK consoles cannot print an em dash
        print(f"| {label} | {cell}{suffix} |")
    if sed_seconds is not None:
        hours = sed_seconds * SCIENCE_CALLS / 3600.0
        print()
        print(
            f"one science chain = 64 walkers x 2800 steps = {SCIENCE_CALLS:,} calls "
            f"-> {hours:.1f} h per source per core"
        )

    if args.json:
        args.json.write_text(
            json.dumps(
                {
                    "cosmoebl": __version__,
                    "python": platform.python_version(),
                    "platform": platform.platform(),
                    "numpy": np.__version__,
                    "seconds_per_call": {label: seconds for label, seconds, _ in rows},
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        print(f"wrote {args.json}")
    return 0


def _fmt(seconds: float) -> str:
    if seconds < 1e-3:
        # "us", not the micro sign: a GBK console (Windows, Chinese locale)
        # cannot encode it and the whole report dies on the first row.
        return f"{seconds * 1e6:.0f} us"
    if seconds < 1.0:
        return f"{seconds * 1e3:.2f} ms"
    return f"{seconds:.2f} s"


if __name__ == "__main__":
    raise SystemExit(main())
