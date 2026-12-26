"""The cosmoebl command: preparation, opacity, fitting and data subcommands.

One deliberate design choice is visible throughout: profiles have no defaults.
The original scripts defaulted to a smoke-test configuration (2 burn-in + 4
production steps) unless an environment variable said otherwise, so an ordinary
invocation silently produced a chain far too short to interpret. Requiring the
profile makes that impossible, and ``smoke`` refuses to write publication
tables.
"""

from __future__ import annotations

import argparse
import csv
import logging
import math
import sys
from collections.abc import Sequence
from pathlib import Path

from cosmoebl import __version__


# Sampling presets live in cosmoebl.inference, not here: the sampler enforces
# them, so a second copy in the CLI could only ever drift out of agreement.
def _sampling_profiles():
    from cosmoebl.inference import SAMPLING_PROFILES

    return SAMPLING_PROFILES


def _not_yet_ported(component: str) -> int:
    print(
        f"cosmoebl: {component} has not been ported from legacy/ yet.\n"
        f"          See docs/architecture.md for the porting order.",
        file=sys.stderr,
    )
    return 2


def _cmd_info() -> int:
    from cosmoebl.ebl import ACCURACY_PROFILES

    print(f"cosmoebl {__version__}\n")
    print("sampling profiles (--profile, for fit/batch):")
    for name, spec in _sampling_profiles().items():
        flag = "" if spec.publication_safe else "  [not publication safe]"
        print(
            f"  {name:<14} walkers={spec.n_walkers:<4} burn={spec.n_burn:<5} "
            f"steps={spec.n_steps:<5} thin={spec.thin:<3}  {spec.description}{flag}"
        )
    print("\nnumerical accuracy profiles (--accuracy, for tau):")
    for name, spec in ACCURACY_PROFILES.items():
        print(
            f"  {name:<9} dz={spec['redshift_step']:<6} n_mu={spec['n_mu']:<4} "
            f"n_integration={spec['n_integration']}"
        )
    return 0


def _check_energy_range(args: argparse.Namespace) -> None:
    if args.energy_min >= args.energy_max:
        raise ValueError(
            f"--energy-min ({args.energy_min:g} TeV) must be below "
            f"--energy-max ({args.energy_max:g} TeV)."
        )


def _cmd_tau(args: argparse.Namespace) -> int:
    import numpy as np

    from cosmoebl.cosmology import Cosmology, FlatLambdaCDM, PageCosmology
    from cosmoebl.ebl import (
        ACCURACY_PROFILES,
        optical_depth,
        optical_depth_with_uncertainty,
        rescale_to_cosmology,
    )
    from cosmoebl.io.provenance import write_provenance

    _check_energy_range(args)
    cosmology: Cosmology
    if args.lcdm is not None:
        h0, omega_m = args.lcdm
        cosmology = FlatLambdaCDM(h0, omega_m, z_max=max(10.0, args.z_max))
        description = {"model": "FlatLambdaCDM", "H0": h0, "omega_m": omega_m}
    else:
        cosmology = PageCosmology(args.t0, args.h0, args.q0, z_max=max(10.0, args.z_max))
        description = {"model": "PAge", "t0_gyr": args.t0, "H0": args.h0, "q0": args.q0}

    settings = ACCURACY_PROFILES[args.accuracy]
    energies = np.logspace(np.log10(args.energy_min), np.log10(args.energy_max), args.n_energy)
    # A redshift given twice is one column, not two with the same name.
    sources = (
        np.asarray(list(dict.fromkeys(args.source_redshift)), dtype=float)
        if args.source_redshift
        else None
    )
    if sources is not None and not np.all((sources > 0.0) & (sources <= args.z_max)):
        raise ValueError(
            f"--source-redshift must be above 0 and at most --z-max ({args.z_max:g}); "
            f"got {', '.join(f'{z:g}' for z in sources)}."
        )

    density = rescale_to_cosmology(cosmology)
    common = dict(
        z_max=args.z_max,
        source_redshifts=sources,
        redshift_step=float(settings["redshift_step"]),
        n_mu=int(settings["n_mu"]),
        n_integration=int(settings["n_integration"]),
    )
    report_at = sources if sources is not None else np.array([args.z_max])

    if args.with_uncertainty:
        result = optical_depth_with_uncertainty(density, energies, **common)
        grid = result.grid
        tau, sigma = result.at_source_redshift(report_at)
        repaired = result.repaired_sigma_count
    else:
        grid = optical_depth(density, energies, **common)
        tau = grid.at_source_redshift(report_at)
        sigma = None
        repaired = None

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # Ten digits, not the default six: two sources at 1.677201 and 1.677204
    # would otherwise share a column name.
    labels = [f"{z:.10g}" for z in report_at]
    tau_path = out / "tau.csv"
    with tau_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        header = ["energy_tev"]
        header += [f"tau_z{label}" for label in labels]
        if sigma is not None:
            header += [f"sigma_tau_z{label}" for label in labels]
        header += [f"attenuation_z{label}" for label in labels]
        writer.writerow(header)

        for i, energy in enumerate(energies):
            row = [f"{energy:.10g}"]
            row += [f"{tau[j, i]:.10g}" for j in range(report_at.size)]
            if sigma is not None:
                row += [f"{sigma[j, i]:.10g}" for j in range(report_at.size)]
            row += [f"{np.exp(-tau[j, i]):.10g}" for j in range(report_at.size)]
            writer.writerow(row)

    provenance_path = write_provenance(
        out / "provenance.json",
        command="tau",
        cosmology=description,
        accuracy_profile=args.accuracy,
        accuracy_settings=dict(settings),
        z_max=args.z_max,
        n_energy=args.n_energy,
        energy_range_tev=[args.energy_min, args.energy_max],
        source_redshifts=report_at.tolist(),
        rescaling_factors=density.scale_per_bin.tolist(),
        grid_nodes=int(grid.redshift.size),
        s21_uncertainty_propagated=bool(args.with_uncertainty),
        repaired_sigma_entries=repaired,
    )

    print(f"{grid!r}")
    print(
        f"  geometry rescaling S_b: {density.scale_per_bin.min():.4f} to "
        f"{density.scale_per_bin.max():.4f}"
    )
    if repaired is not None:
        print(f"  repaired published sigma entries: {repaired}")
    # The summary quotes 100 GeV when the grid reaches it and otherwise the end
    # of the grid nearest to it, named as such: np.interp clamps outside its
    # range, so asking for 0.1 TeV regardless would print another energy's tau.
    quoted = float(np.clip(0.1, energies.min(), energies.max()))
    at = "100 GeV" if np.isclose(quoted, 0.1) else f"{quoted:g} TeV"
    for j, label in enumerate(labels):
        value = float(np.interp(quoted, energies, tau[j]))
        line = f"  z={label:<7} tau({at})={value:8.3f}  transmission={np.exp(-value):.3e}"
        if sigma is not None:
            spread = float(np.interp(quoted, energies, sigma[j]))
            line += f"  +/- {spread:.3f} (S21)"
        print(line)
    print(f"\nwrote {tau_path}")
    print(f"wrote {provenance_path}")
    return 0


def _cmd_prepare_sed(args: argparse.Namespace) -> int:
    from cosmoebl.pipeline import prepare_sed

    try:
        result = prepare_sed(
            args.input_csv,
            source_name=args.source_name,
            output_directory=args.out,
            overwrite=args.overwrite,
            plots=not args.no_plots,
        )
    except (OSError, ValueError, ImportError) as exc:
        print(f"cosmoebl prepare-sed: {exc}", file=sys.stderr)
        return 1
    print(f"{result.source_name}: {result.raw_rows} input rows -> {result.fit_rows} fit rows")
    print(f"  detections: {result.detections}; upper limits: {result.upper_limits}")
    if result.raw_plot is not None:
        print(f"  raw plot: {result.raw_plot_points} points")
    for path in result.files:
        print(f"wrote {path}")
    return 0


def _cmd_fit(args: argparse.Namespace) -> int:
    from cosmoebl.pipeline import fit_source, load_configuration

    configuration = load_configuration(args.config)
    print(f"{configuration.name}: {configuration.description}")
    print(f"  likelihoods       {', '.join(configuration.likelihoods)}")
    print(f"  sampled           {len(configuration.sampled_parameters)} parameters")
    print(f"  opacity backend   {configuration.opacity_backend}")
    print(f"  profile           {args.profile}")

    result = fit_source(
        configuration,
        source_name=args.source,
        redshift=args.redshift,
        sed_path=args.sed,
        profile=args.profile,
        output_directory=args.out,
        seed=args.seed,
        emulator_path=args.emulator,
        progress=True,
    )

    print()
    print(result.samples.report())
    print()
    print(f"wrote {result.chain_path}")
    print(f"wrote {result.provenance_path}")
    if result.table_path is not None:
        print(f"wrote {result.table_path}")
        return 0
    print(file=sys.stderr)
    reason = (result.refusal or "no reason recorded").splitlines()[0]
    print(f"NO parameter table: {reason}", file=sys.stderr)
    return 1


def _cmd_legacy_fit(args: argparse.Namespace) -> int:
    from cosmoebl.legacy_compat import load_legacy_fit_config, run_fl16y_legacy_fit

    try:
        configuration = load_legacy_fit_config(args.config, profile=args.profile or "quick")
        configuration = configuration.with_command_line(
            sed=args.sed,
            profile=args.profile,
            nm_runs=args.nm_runs,
            seed=args.seed,
            processes=args.processes,
            visualize=args.visualize,
            output_directory=args.out,
        )
    except Exception as error:
        print(f"cosmoebl legacy-fit: {error}", file=sys.stderr)
        return 1

    # Printing the resolved configuration is how a user finds out what every
    # setting currently is, including the ones their file did not mention.
    if args.print_config:
        print(configuration.to_yaml(), end="")
        return 0

    selected_file = Path(args.config).expanduser().resolve() if args.config else "built-in defaults"
    print(f"Configuration: {selected_file}", flush=True)
    print(f"Cosmology model: {configuration.model}", flush=True)
    if configuration.background:
        print("Background mode: interactive window disabled", flush=True)
    else:
        print(f"Window parameters: {', '.join(configuration.visualization_parameters)}", flush=True)

    try:
        result = run_fl16y_legacy_fit(
            configuration=configuration,
            output_directory=args.out,
            echo=True,
        )
    except Exception as error:
        print(f"cosmoebl legacy-fit: {error}", file=sys.stderr)
        return 1

    if result.pid is not None and result.returncode is None:
        print("\nBackground fit started (not yet complete)")
        print(f"  PID               {result.pid}")
        print(f"  PID file          {result.output_directory / 'legacy_fit.pid'}")
        print(f"  console log       {result.log_path}")
        print(f"  output directory  {result.output_directory}")
        print(f"  configuration     {result.output_directory / 'legacy_fit_config.yaml'}")
        return 0

    print("\nlegacy-compatible FL16Y fit complete")
    print(f"  output directory  {result.output_directory}")
    print(f"  console log       {result.log_path}")
    print(f"  products          {len(result.products)} files")
    # Written for a --config run and for a --visualize one, which needs a
    # resolved document for the window's Save button to build on.
    resolved = result.output_directory / "legacy_fit_config.yaml"
    if resolved.exists():
        print(f"  configuration     {resolved}")
    if result.configuration is not None and result.configuration.visualization_enabled:
        saved = result.output_directory / result.configuration.visualization_save_file
        if saved.exists():
            print(f"  saved from window {saved}")
    return 0


def _cmd_fetch(args: argparse.Namespace) -> int:
    from cosmoebl.io.fetch import fetch_catalogues

    results = fetch_catalogues(args.dest, only=args.only or None, force=args.force)
    width = max(len(result.file.name) for result in results)
    for result in results:
        print(f"{result.file.name:<{width}}  {result.status:<13} {result.detail}".rstrip())

    manual = [result for result in results if result.status == "manual"]
    bad = [result for result in results if result.status in {"failed", "hash_mismatch"}]
    if manual:
        print()
        print(
            f"{len(manual)} file(s) have no canonical download; they ship with the "
            "package, in cosmoebl/data/catalogues.zip."
        )
    if bad:
        print()
        print(f"{len(bad)} file(s) could not be fetched or did not verify.", file=sys.stderr)
        return 1
    return 0


def _cmd_batch(args: argparse.Namespace) -> int:
    from cosmoebl.pipeline import fit_catalogue, load_catalogue, load_configuration

    configuration = load_configuration(args.config)
    entries = load_catalogue(args.catalogue, sed_root=args.sed_root)
    if not entries:
        print("No usable sources in the catalogue.", file=sys.stderr)
        return 2

    print(f"{configuration.name}: {len(entries)} sources, profile {args.profile}")
    summary = fit_catalogue(
        configuration,
        entries,
        profile=args.profile,
        output_root=args.out,
        emulator_path=args.emulator,
        seed=args.seed,
        skip_existing=not args.rerun_all,
        workers=args.workers,
    )
    summary_path = summary.to_csv(Path(args.out) / "batch_summary.csv")
    print()
    print(summary.report())
    print()
    print(f"wrote {summary_path}")
    return 0 if summary.n_tables else 1


def _cmd_emulator(args: argparse.Namespace) -> int:
    import json

    import numpy as np

    from cosmoebl.ebl import OpacityEmulator, PageBounds
    from cosmoebl.io.provenance import write_provenance

    _check_energy_range(args)
    bounds = PageBounds(
        t0_gyr=tuple(args.t0_range), h0=tuple(args.h0_range), q0=tuple(args.q0_range)
    )
    energies = np.logspace(np.log10(args.energy_min), np.log10(args.energy_max), args.n_energy)

    print(f"building {args.n_nodes}^3 = {args.n_nodes**3} exact chains ...", flush=True)
    emulator = OpacityEmulator.build(
        bounds,
        energies,
        z_max=args.z_max,
        n_nodes=args.n_nodes,
        accuracy=args.accuracy,
        progress=args.progress,
    )
    print(f"{emulator!r}")

    report = None
    if args.validate > 0:
        print(f"validating against {args.validate} exact chains ...", flush=True)
        report = emulator.validate(n_samples=args.validate, seed=args.seed)
        print(
            f"  tau    median {report['tau_median_relative_error']:.2e}  "
            f"max {report['tau_max_relative_error']:.2e}"
        )
        print(
            f"  sigma  median {report['sigma_tau_median_relative_error']:.2e}  "
            f"max {report['sigma_tau_max_relative_error']:.2e}"
        )
        print(f"  ({int(report['n_comparisons'])} comparisons where tau > 0.01)")

    out = Path(args.out)
    emulator.save(out)
    provenance_path = write_provenance(
        out.with_suffix(".provenance.json"),
        command="emulator",
        bounds=bounds.as_dict(),
        n_nodes=args.n_nodes,
        interpolation=emulator.method,
        accuracy_profile=args.accuracy,
        energy_range_tev=[args.energy_min, args.energy_max],
        n_energy=args.n_energy,
        z_max=args.z_max,
        validation=report,
    )
    print(f"\nwrote {out}")
    print(f"wrote {provenance_path}")
    if report is not None:
        print("\nvalidation summary:")
        print(json.dumps(report, indent=2))
    return 0


def _nonnegative_int(value: str) -> int:
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError("must be a non-negative integer")
    return number


def _positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def _positive_float(value: str) -> float:
    number = float(value)
    if not (math.isfinite(number) and number > 0.0):
        raise argparse.ArgumentTypeError("must be a finite positive number")
    return number


def build_parser() -> argparse.ArgumentParser:
    """Build the `cosmoebl` command-line parser with all of its subcommands."""
    from cosmoebl.ebl import ACCURACY_PROFILES

    parser = argparse.ArgumentParser(
        prog="cosmoebl",
        description=(
            "Cosmology-consistent extragalactic background light and gamma-gamma opacity."
        ),
    )
    parser.add_argument("--version", action="version", version=f"cosmoebl {__version__}")
    parser.add_argument(
        "--traceback",
        action="store_true",
        help="on an error, show the full Python traceback; goes before the command name",
    )
    sub = parser.add_subparsers(dest="command", metavar="COMMAND")

    sub.add_parser("info", help="show the version and the sampling and accuracy profiles")

    prepare = sub.add_parser(
        "prepare-sed",
        help="prepare one raw SED CSV: fit table and two PNG plots",
    )
    prepare.add_argument("input_csv", type=Path, help="one raw SED CSV file")
    prepare.add_argument("--source-name", help="object name (default: input folder name)")
    prepare.add_argument(
        "--out",
        "--output-dir",
        dest="out",
        type=Path,
        help="output directory (default: input directory)",
    )
    prepare.add_argument("--overwrite", action="store_true", help="replace existing outputs")
    prepare.add_argument("--no-plots", action="store_true", help="write only the fit CSV")

    tau = sub.add_parser("tau", help="compute gamma-gamma opacity")
    background = tau.add_argument_group("background cosmology")
    background.add_argument("--t0", type=float, default=13.72, help="cosmic age, Gyr")
    background.add_argument("--h0", type=float, default=69.1, help="H0, km/s/Mpc")
    background.add_argument("--q0", type=float, default=-0.471, help="deceleration parameter")
    background.add_argument(
        "--lcdm",
        nargs=2,
        type=float,
        metavar=("H0", "OMEGA_M"),
        help="use flat LCDM instead of PAge",
    )
    tau.add_argument(
        "--z-max", type=_positive_float, default=3.5, help="top of the line-of-sight grid"
    )
    tau.add_argument(
        "--source-redshift",
        type=_positive_float,
        action="append",
        metavar="Z",
        help="report tau at this redshift, at most z-max; repeatable (default: z-max)",
    )
    tau.add_argument("--energy-min", type=_positive_float, default=1e-3, help="TeV")
    tau.add_argument("--energy-max", type=_positive_float, default=10.0, help="TeV")
    tau.add_argument("--n-energy", type=_positive_int, default=60)
    tau.add_argument(
        "--accuracy",
        choices=sorted(ACCURACY_PROFILES),
        default="standard",
        help="numerical integration settings",
    )
    tau.add_argument(
        "--with-uncertainty",
        action="store_true",
        help="propagate the published S21 j_nu errors into sigma_tau",
    )
    tau.add_argument("--out", default="tau_output", help="output directory")

    emulator = sub.add_parser(
        "emulator", help="build a (t0, H0, q0) -> tau interpolator and measure its error"
    )
    emulator.add_argument(
        "--t0-range", nargs=2, type=float, default=[13.2, 14.2], metavar=("LOW", "HIGH")
    )
    emulator.add_argument(
        "--h0-range", nargs=2, type=float, default=[66.0, 72.0], metavar=("LOW", "HIGH")
    )
    emulator.add_argument(
        "--q0-range", nargs=2, type=float, default=[-0.6, -0.35], metavar=("LOW", "HIGH")
    )
    emulator.add_argument("--n-nodes", type=int, default=5, help="nodes per axis")
    emulator.add_argument("--z-max", type=_positive_float, default=3.5)
    emulator.add_argument("--energy-min", type=_positive_float, default=1e-3, help="TeV")
    emulator.add_argument("--energy-max", type=_positive_float, default=10.0, help="TeV")
    emulator.add_argument("--n-energy", type=_positive_int, default=60)
    emulator.add_argument("--accuracy", choices=sorted(ACCURACY_PROFILES), default="standard")
    emulator.add_argument(
        "--validate",
        type=int,
        default=8,
        help="exact chains to check against; 0 to skip (not recommended)",
    )
    emulator.add_argument("--seed", type=int, default=0)
    emulator.add_argument(
        "--progress", action="store_true", help="report each chain as it is computed"
    )
    emulator.add_argument("--out", default="opacity_emulator.npz")

    fit = sub.add_parser("fit", help="fit a single source")
    fit.add_argument("--config", required=True, help="scheme configuration (YAML)")
    fit.add_argument("--source", required=True, help="source name")
    fit.add_argument("--redshift", type=_positive_float, required=True)
    fit.add_argument("--sed", required=True, help="per-source SED CSV")
    fit.add_argument(
        "--profile",
        required=True,
        choices=sorted(_sampling_profiles()),
        help="sampling profile; no default, by design",
    )
    fit.add_argument("--emulator", help="opacity emulator .npz, for the emulated backend")
    fit.add_argument("--seed", type=int, default=0)
    fit.add_argument("--out", default="fit_output", help="output directory")

    batch = sub.add_parser("batch", help="fit every source in a catalogue")
    batch.add_argument("--config", required=True, help="run configuration (YAML)")
    batch.add_argument("--catalogue", required=True, help="source list (XLSX or CSV)")
    batch.add_argument(
        "--sed-root",
        required=True,
        help="directory holding one folder per source, each with its _fit_data.csv",
    )
    batch.add_argument(
        "--profile",
        required=True,
        choices=sorted(_sampling_profiles()),
        help="sampling profile; no default, by design",
    )
    batch.add_argument("--emulator", help="opacity emulator .npz, for the emulated backend")
    batch.add_argument("--seed", type=int, default=0)
    batch.add_argument(
        "--workers",
        type=int,
        default=1,
        help=(
            "sources fitted concurrently, one process each. The SSC forward model "
            "is the cost and it is per source, so this scales close to linearly."
        ),
    )
    batch.add_argument(
        "--rerun-all",
        action="store_true",
        help="refit sources that already have a parameter table",
    )
    batch.add_argument("--out", default="batch_output", help="output directory")

    legacy = sub.add_parser(
        "legacy-fit",
        help="run the PAge or LCDM reference fit and its CSV/PNG/PDF/TXT outputs",
    )
    legacy.add_argument(
        "--config",
        metavar="FILE",
        help="YAML holding the 18 priors, the prefit, the emcee shape and the "
        "integration grid; see configs/legacy_fit.yaml. Anything it omits keeps "
        "its default, and the flags below outrank it",
    )
    legacy.add_argument(
        "--print-config",
        action="store_true",
        help="print every setting this run would use, as YAML, and exit",
    )
    legacy.add_argument(
        "--sed",
        help="FL16Y SED CSV (default: examples/FL16Y_J0159/FL16Y J0159.5+1046_fit_data.csv)",
    )
    legacy.add_argument(
        "--profile",
        choices=("quick", "science"),
        default=None,
        help="quick reproduces QUICK_TEST=1 (the default); science reproduces "
        "the full reference MCMC",
    )
    legacy.add_argument(
        "--nm-runs",
        type=_nonnegative_int,
        default=None,
        metavar="N",
        help="Nelder-Mead initialization passes (default: 3; 0 skips prefit)",
    )
    legacy.add_argument(
        "--visualize",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="open the interactive window on the prefit result, where the SSC "
        "sliders set the MCMC initial centre and can be saved as a reusable "
        "configuration. Needs a display; outranks visualization.enabled",
    )
    legacy.add_argument("--seed", type=int, default=None, help="default: 42")
    legacy.add_argument(
        "--processes",
        type=int,
        default=None,
        help="worker processes for initialization and MCMC (default: 1)",
    )
    legacy.add_argument(
        "--out",
        default=None,
        help="override output.directory in YAML (default: legacy_fit_output)",
    )

    fetch = sub.add_parser(
        "fetch-data",
        help="download the observational catalogues from their published locations and "
        "verify them against the recorded checksums",
    )
    fetch.add_argument("--dest", default="data/raw", help="target directory (default data/raw)")
    fetch.add_argument("--only", nargs="*", metavar="NAME", help="a subset of file names")
    fetch.add_argument(
        "--force", action="store_true", help="re-download files that are present and correct"
    )

    return parser


class _CliHandler(logging.StreamHandler):
    """Marks the handler this CLI installs, so it can be replaced rather than stacked."""


def _attach_progress_handler() -> None:
    """Route the library's progress messages to stdout for this invocation.

    Library modules log and never print; only the caller decides where that
    goes. The handler is bound to *the current* ``sys.stdout`` and replaces any
    earlier one, so repeated ``main()`` calls in one process (tests) neither
    duplicate lines nor write to a stream that has since been swapped out.
    """
    logger = logging.getLogger("cosmoebl")
    for existing in list(logger.handlers):
        if isinstance(existing, _CliHandler):
            logger.removeHandler(existing)
    handler = _CliHandler(sys.stdout)
    handler.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)


def main(argv: Sequence[str] | None = None) -> int:
    """Command-line entry point: dispatch the chosen subcommand and return its exit code.

    Prints the help and returns 0 when no subcommand is given. An error in the
    input is reported on one line and returns 1; ``--traceback`` raises it.
    """
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command is None:
        parser.print_help()
        return 0
    _attach_progress_handler()
    try:
        return _dispatch(args)
    except (OSError, ValueError, ImportError, RuntimeError) as exc:
        if args.traceback:
            raise
        print(f"cosmoebl {args.command}: {exc}", file=sys.stderr)
        return 1


def _dispatch(args: argparse.Namespace) -> int:
    if args.command == "info":
        return _cmd_info()
    if args.command == "prepare-sed":
        return _cmd_prepare_sed(args)
    if args.command == "tau":
        return _cmd_tau(args)
    if args.command == "emulator":
        return _cmd_emulator(args)
    if args.command == "fit":
        return _cmd_fit(args)
    if args.command == "legacy-fit":
        return _cmd_legacy_fit(args)
    if args.command == "fetch-data":
        return _cmd_fetch(args)
    if args.command == "batch":
        return _cmd_batch(args)
    return _not_yet_ported(args.command)


if __name__ == "__main__":
    raise SystemExit(main())
