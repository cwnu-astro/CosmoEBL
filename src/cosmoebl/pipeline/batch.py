"""Fitting a catalogue of sources in one process, in parallel over sources, resumable.

The original scheduler launched one Python subprocess per source, passing the
source identity through environment variables because the module read them at
import time. That cost a full interpreter start, an agnpy import and a rebuild
of every lookup table per source, and it existed only to work around global
state that no longer exists.

Here a source is a function call. Sharing one process also shares the
catalogues, the reference tables and the opacity emulator, which is the
expensive part and is identical for every source.

Parallelism
-----------
With the opacity emulated, a likelihood call is dominated by the agnpy Syn+SSC
forward model -- 197 ms of a 200 ms call, per tools/bench.py -- and that cost is per
source and independent of every other source. So the useful axis to
parallelise is *sources*, not walkers: ``workers=N`` runs N sources at a time,
one process each, and each process loads its own copy of the catalogues and
the emulator once (a few seconds against hours of sampling). This also
sidesteps the emcee-pool trap on Windows, where a ``Pool.map`` re-pickles the
whole likelihood -- including a 1701x1701 inverse covariance -- every step.

What the summary counts
-----------------------
Not "did it run" but "did it produce a table". A source whose chain did not
converge is recorded as ``refused``, distinctly from one that crashed. A batch
that reports 332 successes and 0 tables is a different situation from 332
tables, and the summary has to be able to say which.
"""

from __future__ import annotations

import csv
import logging
import time
import traceback
from collections.abc import Iterable, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

from cosmoebl.inference import SAMPLING_PROFILES, SamplingProfile
from cosmoebl.pipeline.single import FitConfiguration, fit_source

__all__ = ["BatchEntry", "BatchOutcome", "BatchSummary", "fit_catalogue", "load_catalogue"]

#: Progress goes through logging, not print: this module is library code and
#: only the caller (the CLI, a notebook) decides where messages should land.
_log = logging.getLogger(__name__)


@dataclass(frozen=True)
class BatchEntry:
    """One row of a source catalogue."""

    source_name: str
    redshift: float
    sed_path: Path

    @property
    def safe_name(self) -> str:
        return self.source_name.replace("/", "_").replace(" ", "_")


@dataclass(frozen=True)
class BatchOutcome:
    """What happened to one source."""

    entry: BatchEntry
    status: str  # "table" | "refused" | "skipped" | "failed"
    directory: Path | None = None
    detail: str = ""
    elapsed_seconds: float = 0.0

    @property
    def produced_a_table(self) -> bool:
        return self.status == "table"


@dataclass(frozen=True)
class BatchSummary:
    """The `BatchOutcome` of every source in a batch run, with counts by status and a CSV export."""

    outcomes: tuple[BatchOutcome, ...]

    def count(self, status: str) -> int:
        return sum(1 for outcome in self.outcomes if outcome.status == status)

    @property
    def n_tables(self) -> int:
        return self.count("table")

    def to_csv(self, path: Path | str) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(
                ["source_name", "redshift", "status", "directory", "elapsed_s", "detail"]
            )
            for outcome in self.outcomes:
                writer.writerow(
                    [
                        outcome.entry.source_name,
                        f"{outcome.entry.redshift:.6g}",
                        outcome.status,
                        "" if outcome.directory is None else str(outcome.directory),
                        f"{outcome.elapsed_seconds:.1f}",
                        outcome.detail.replace("\n", " ")[:400],
                    ]
                )
        return path

    def report(self) -> str:
        total = len(self.outcomes)
        lines = [
            f"{total} sources",
            f"  {self.count('table'):>5}  parameter table written",
            f"  {self.count('refused'):>5}  chain ran but was refused (see its convergence report)",
            f"  {self.count('skipped'):>5}  already complete",
            f"  {self.count('failed'):>5}  failed",
        ]
        if total and self.n_tables == 0:
            lines.append("")
            lines.append(
                "  No source produced a table. That is a result about the run, not a "
                "crash: check the convergence reports before changing anything else."
            )
        return "\n".join(lines)


def load_catalogue(
    path: str | Path,
    *,
    sed_root: str | Path,
    name_column: str | None = None,
    redshift_column: str | None = None,
) -> list[BatchEntry]:
    """Read a source list and locate each source's SED file.

    A row with no usable redshift or no SED file is dropped here rather than
    failing mid-batch, but the count of what was dropped is reported by the
    caller rather than swallowed.
    """
    import pandas as pd

    path = Path(path)
    sed_root = Path(sed_root)
    table = pd.read_excel(path) if path.suffix.lower() in {".xlsx", ".xls"} else pd.read_csv(path)
    table.columns = table.columns.astype(str).str.strip()

    name_column = name_column or _pick(table.columns, ("Source_Name", "source_name", "Name"))
    redshift_column = redshift_column or _pick(
        table.columns, ("Best_Redshift", "Redshift", "redshift", "z", "Z")
    )
    if name_column is None or redshift_column is None:
        raise ValueError(
            f"{path.name}: cannot find a source-name and redshift column; "
            f"has {list(table.columns)}."
        )

    entries: list[BatchEntry] = []
    for _, row in table.iterrows():
        name = str(row[name_column]).strip()
        if not name or name.lower() == "nan":
            continue
        redshift = pd.to_numeric(row[redshift_column], errors="coerce")
        if not (redshift == redshift) or float(redshift) <= 0.0:  # NaN-safe
            continue
        sed_path = sed_root / name / f"{name}_fit_data.csv"
        if not sed_path.exists():
            continue
        entries.append(BatchEntry(name, float(redshift), sed_path))
    return entries


def _pick(columns: Iterable[str], candidates: Sequence[str]) -> str | None:
    available = list(columns)
    for candidate in candidates:
        if candidate in available:
            return candidate
    return None


def fit_catalogue(
    configuration: FitConfiguration,
    entries: Sequence[BatchEntry],
    *,
    profile: SamplingProfile | str,
    output_root: str | Path,
    emulator_path: str | Path | None = None,
    seed: int = 0,
    skip_existing: bool = True,
    progress: bool = True,
    workers: int = 1,
) -> BatchSummary:
    """Fit every source, one directory each, and summarise what came out.

    ``workers`` sources run concurrently, each in its own process. Outcomes
    are returned in catalogue order whatever order they finished in, so the
    summary CSV is stable across runs.
    """
    if isinstance(profile, str):
        profile = SAMPLING_PROFILES[profile]
    if workers < 1:
        raise ValueError(f"workers must be at least 1, got {workers}.")
    output_root = Path(output_root)
    emulator_path = None if emulator_path is None else str(emulator_path)

    outcomes: list[BatchOutcome | None] = [None] * len(entries)
    pending: list[int] = []
    for index, entry in enumerate(entries):
        directory = output_root / entry.safe_name
        if skip_existing and (directory / f"{entry.safe_name}_parameters.json").exists():
            outcomes[index] = BatchOutcome(entry, "skipped", directory)
            if progress:
                _log.info("[%d/%d] %s: skipped", index + 1, len(entries), entry.source_name)
        else:
            pending.append(index)

    def report(index: int, outcome: BatchOutcome) -> None:
        if not progress:
            return
        if outcome.status == "table":
            status = "table written"
        elif outcome.status == "refused":
            status = f"refused ({outcome.detail[:60]})"
        else:
            status = "FAILED"
        _log.info(
            "[%d/%d] %s: %s  [%.0fs]",
            index + 1,
            len(entries),
            outcome.entry.source_name,
            status,
            outcome.elapsed_seconds,
        )

    if workers == 1 or len(pending) <= 1:
        for index in pending:
            outcome = _fit_one(
                configuration, entries[index], profile, output_root, seed, emulator_path
            )
            outcomes[index] = outcome
            report(index, outcome)
    else:
        with ProcessPoolExecutor(max_workers=min(workers, len(pending))) as pool:
            futures = {
                pool.submit(
                    _fit_one,
                    configuration,
                    entries[index],
                    profile,
                    output_root,
                    seed,
                    emulator_path,
                ): index
                for index in pending
            }
            for future in as_completed(futures):
                index = futures[future]
                outcome = future.result()
                outcomes[index] = outcome
                report(index, outcome)

    return BatchSummary(tuple(outcome for outcome in outcomes if outcome is not None))


def _fit_one(
    configuration: FitConfiguration,
    entry: BatchEntry,
    profile: SamplingProfile,
    output_root: Path,
    seed: int,
    emulator_path: str | None,
) -> BatchOutcome:
    """One source, start to finish, with every failure turned into an outcome.

    Module-level and built from plain data so it can be shipped to a worker
    process; everything heavy (catalogues, emulator, agnpy) is constructed
    inside ``fit_source`` on the worker's side.
    """
    directory = Path(output_root) / entry.safe_name
    started = time.perf_counter()
    try:
        result = fit_source(
            configuration,
            source_name=entry.source_name,
            redshift=entry.redshift,
            sed_path=entry.sed_path,
            profile=profile,
            output_directory=directory,
            seed=seed,
            emulator_path=emulator_path,
        )
    except Exception:  # one bad source must not end the batch
        return BatchOutcome(
            entry,
            "failed",
            directory,
            traceback.format_exc(limit=3),
            time.perf_counter() - started,
        )

    elapsed = time.perf_counter() - started
    if result.publication_safe:
        return BatchOutcome(entry, "table", directory, "", elapsed)
    detail = (result.refusal or "").splitlines()[0] if result.refusal else ""
    return BatchOutcome(entry, "refused", directory, detail, elapsed)
