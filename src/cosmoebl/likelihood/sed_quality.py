"""What an SED file says about itself, reported without judgement.

The per-source CSVs carry more than flux and error: which catalogue each row
came from, the publication year, MJD bounds, an upper-limit flag, and how many
observations were averaged. None of that enters the likelihood, and none of it
should -- what to fit is the analyst's decision. But a tool that fits the data
without reporting what it was given hides exactly the facts a referee asks for
first: how many catalogues contribute at high energy, how significant the
highest-energy detections are, whether the epochs overlap.

So every load produces a `SedQuality` and every run writes it into the
provenance record. It counts; it does not grade.

Two flag inconsistencies are counted separately because they matter for
reproducing the original analysis. The original loader classified a row as a
detection whenever ``err_flux > 0`` and never read ``is_upper``; this package
honours the flag. A row flagged as an upper limit *with* a positive error is
therefore a row the two implementations treat differently, and a row with no
positive error that is *not* flagged is a non-detection nobody labelled.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

__all__ = ["SedQuality", "describe_sed_table"]

#: Detections at or above this energy are what the EBL attenuation acts on;
#: they are also the points whose catalogue of origin decides the delta_comp
#: result, so they are reported as a group.
GAMMA_RAY_ENERGY_EV = 1.0e9


@dataclass(frozen=True)
class SedQuality:
    """Facts about one SED file, as loaded."""

    n_rows: int
    n_detections: int
    n_upper_limits: int
    n_dropped_invalid: int
    detections_per_catalogue: dict[str, int]
    upper_limits_per_catalogue: dict[str, int]
    #: flux / error for each detection, in the likelihood's energy order.
    significance: tuple[float, ...]
    n_detections_below_3_sigma: int
    n_detections_below_2_sigma: int
    #: ``(energy_eV, significance)`` of the least significant detection.
    least_significant_detection: tuple[float, float] | None
    #: Catalogues contributing detections at E >= 1 GeV, sorted.
    gamma_ray_catalogues: tuple[str, ...]
    #: ``(energy_eV, catalogue, significance)`` for each E >= 1 GeV detection.
    gamma_ray_detections: tuple[tuple[float, str, float], ...]
    n_flagged_upper_with_positive_error: int
    n_unflagged_without_positive_error: int
    #: Publication years present, ignoring 0 and NaN placeholders.
    year_range: tuple[int, int] | None
    n_distinct_years: int
    #: Distinct MJD_start values and the share of rows carrying the commonest.
    mjd_distinct: int | None
    mjd_modal_value: float | None
    mjd_modal_fraction: float | None
    #: Rows whose ``n_averaged`` exceeds one.
    n_rows_averaged: int

    def to_dict(self) -> dict[str, Any]:
        record = asdict(self)
        record["significance"] = [round(value, 4) for value in self.significance]
        record["gamma_ray_detections"] = [
            {"energy_ev": energy, "catalogue": catalogue, "significance": round(sig, 3)}
            for energy, catalogue, sig in self.gamma_ray_detections
        ]
        return record

    def summary(self) -> str:
        lines = [
            f"{self.n_rows} rows: {self.n_detections} detections, "
            f"{self.n_upper_limits} upper limits, {self.n_dropped_invalid} unusable",
        ]
        if self.detections_per_catalogue:
            parts = ", ".join(
                f"{name} {count}"
                for name, count in sorted(
                    self.detections_per_catalogue.items(), key=lambda item: -item[1]
                )
            )
            lines.append(f"detections by catalogue: {parts}")
        lines.append(
            f"detections below 3 sigma: {self.n_detections_below_3_sigma}; "
            f"below 2 sigma: {self.n_detections_below_2_sigma}"
        )
        if self.least_significant_detection is not None:
            energy, sig = self.least_significant_detection
            lines.append(f"least significant detection: {sig:.2f} sigma at {_energy(energy)}")
        if self.gamma_ray_detections:
            lines.append(
                f"E >= 1 GeV detections: {len(self.gamma_ray_detections)} from "
                f"{len(self.gamma_ray_catalogues)} catalogue(s): "
                + ", ".join(self.gamma_ray_catalogues)
            )
            for energy, catalogue, sig in self.gamma_ray_detections:
                lines.append(f"    {_energy(energy):>10}  {catalogue:<12} {sig:6.2f} sigma")
        if self.n_flagged_upper_with_positive_error:
            lines.append(
                f"{self.n_flagged_upper_with_positive_error} row(s) flagged is_upper with a "
                "positive error (the original loader would have fitted these)"
            )
        if self.n_unflagged_without_positive_error:
            lines.append(
                f"{self.n_unflagged_without_positive_error} row(s) with no positive error "
                "and no is_upper flag"
            )
        if self.year_range is not None:
            low, high = self.year_range
            lines.append(f"publication years: {low}-{high} ({self.n_distinct_years} distinct)")
        if self.mjd_distinct is not None and self.mjd_modal_fraction is not None:
            lines.append(
                f"MJD_start: {self.mjd_distinct} distinct value(s); "
                f"{self.mjd_modal_fraction:.0%} of rows carry {self.mjd_modal_value:g}"
            )
        if self.n_rows_averaged:
            lines.append(f"{self.n_rows_averaged} row(s) are averages of repeated observations")
        return "\n".join(lines)


def describe_sed_table(
    table: Any,
    *,
    energy_ev: NDArray[np.float64],
    detected: NDArray[np.bool_],
    limits: NDArray[np.bool_],
    usable: NDArray[np.bool_],
    flux: NDArray[np.float64],
    error: NDArray[np.float64],
    flagged: NDArray[np.bool_],
) -> SedQuality:
    """Build the report from the parsed table and the loader's masks.

    ``table`` is the pandas frame the loader read; the optional columns are
    looked up by name and skipped when absent, so a minimal
    ``freq,flux,err_flux`` file still gets a report.
    """
    n_rows = len(table)
    catalogue = _text_column(table, "catalog", n_rows)

    detection_index = np.flatnonzero(detected)
    order = np.argsort(energy_ev[detection_index])
    detection_index = detection_index[order]

    with np.errstate(divide="ignore", invalid="ignore"):
        significance = flux[detection_index] / error[detection_index]
    significance = np.where(np.isfinite(significance), significance, np.inf)

    least: tuple[float, float] | None = None
    if significance.size:
        position = int(np.argmin(significance))
        least = (float(energy_ev[detection_index[position]]), float(significance[position]))

    gamma_mask = energy_ev[detection_index] >= GAMMA_RAY_ENERGY_EV
    gamma_rows = detection_index[gamma_mask]
    gamma_detections = tuple(
        (float(energy_ev[row]), catalogue[row], float(flux[row] / error[row])) for row in gamma_rows
    )
    gamma_catalogues = tuple(sorted({name for _, name, _ in gamma_detections}))

    positive_error = np.isfinite(error) & (error > 0.0)
    flagged_with_error = int(np.count_nonzero(usable & flagged & positive_error))
    unflagged_without_error = int(np.count_nonzero(usable & ~flagged & ~positive_error))

    years = _numeric_column(table, "year")
    year_range: tuple[int, int] | None = None
    n_years = 0
    if years is not None:
        valid_years = years[np.isfinite(years) & (years > 0.0)]
        if valid_years.size:
            year_range = (int(valid_years.min()), int(valid_years.max()))
            n_years = int(np.unique(valid_years).size)

    mjd = _numeric_column(table, "MJD_start")
    mjd_distinct: int | None = None
    mjd_modal: float | None = None
    mjd_fraction: float | None = None
    if mjd is not None:
        finite = mjd[np.isfinite(mjd)]
        if finite.size:
            values, counts = np.unique(finite, return_counts=True)
            mjd_distinct = int(values.size)
            top = int(np.argmax(counts))
            mjd_modal = float(values[top])
            mjd_fraction = float(counts[top] / finite.size)

    averaged = _numeric_column(table, "n_averaged")
    n_averaged = 0
    if averaged is not None:
        n_averaged = int(np.count_nonzero(np.isfinite(averaged) & (averaged > 1.0)))

    return SedQuality(
        n_rows=n_rows,
        n_detections=int(detection_index.size),
        n_upper_limits=int(np.count_nonzero(limits)),
        n_dropped_invalid=int(np.count_nonzero(~usable)),
        detections_per_catalogue=dict(Counter(catalogue[row] for row in detection_index)),
        upper_limits_per_catalogue=dict(Counter(catalogue[row] for row in np.flatnonzero(limits))),
        significance=tuple(float(value) for value in significance),
        n_detections_below_3_sigma=int(np.count_nonzero(significance < 3.0)),
        n_detections_below_2_sigma=int(np.count_nonzero(significance < 2.0)),
        least_significant_detection=least,
        gamma_ray_catalogues=gamma_catalogues,
        gamma_ray_detections=gamma_detections,
        n_flagged_upper_with_positive_error=flagged_with_error,
        n_unflagged_without_positive_error=unflagged_without_error,
        year_range=year_range,
        n_distinct_years=n_years,
        mjd_distinct=mjd_distinct,
        mjd_modal_value=mjd_modal,
        mjd_modal_fraction=mjd_fraction,
        n_rows_averaged=n_averaged,
    )


def _text_column(table: Any, name: str, n_rows: int) -> list[str]:
    if name not in table.columns:
        return ["(unlabelled)"] * n_rows
    values = table[name].astype(str).str.strip()
    return [value if value and value.lower() != "nan" else "(unlabelled)" for value in values]


def _numeric_column(table: Any, name: str) -> NDArray[np.float64] | None:
    if name not in table.columns:
        return None
    import pandas as pd

    return pd.to_numeric(table[name], errors="coerce").to_numpy(dtype=float)


def _energy(energy_ev: float) -> str:
    if energy_ev >= 1e12:
        return f"{energy_ev / 1e12:.3g} TeV"
    if energy_ev >= 1e9:
        return f"{energy_ev / 1e9:.3g} GeV"
    if energy_ev >= 1e6:
        return f"{energy_ev / 1e6:.3g} MeV"
    if energy_ev >= 1e3:
        return f"{energy_ev / 1e3:.3g} keV"
    return f"{energy_ev:.3g} eV"
