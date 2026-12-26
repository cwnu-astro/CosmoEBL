"""Load and select one source's SED using the author's single_source_sed rules.

Frequencies are in Hz; flux and errors are nu F_nu in erg cm^-2 s^-1.
This optional data loader requires pandas. Nothing is downloaded or fitted.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

# Keep the standalone script's conversion and selection thresholds exactly.
H_EV_S = 4.135667696e-15
E_GAMMA_THRESHOLD = 100e6
MIN_ABS_ERR = 1e-30
REL_ERR_FLOOR = 0.05


def extract_year(ref_str):
    if pd.isna(ref_str) or str(ref_str).strip() == "":
        return 2000
    years = re.findall("(19[0-9]{2}|20[0-9]{2})", str(ref_str))
    if not years:
        return 2000
    return int(years[-1])


def to_bool_upper(series):
    return series.astype(str).str.strip().str.lower().isin(["true", "1", "yes", "y", "ul"])


def standardize_column_names(df):
    df.columns = df.columns.str.strip()
    rename_map = {
        "freq": "freq.",
        "Freq": "freq.",
        "frequency": "freq.",
        "Frequency": "freq.",
        "nu": "freq.",
        "nu_Hz": "freq.",
        "Flux": "flux",
        "nuFnu": "flux",
        "nufnu": "flux",
        "nu_f_nu": "flux",
        "e2dnde": "flux",
        "E2dNdE": "flux",
        "flux_err": "err_flux",
        "Flux_err": "err_flux",
        "e_flux": "err_flux",
        "err": "err_flux",
        "error": "err_flux",
        "dflux": "err_flux",
        "errFlux": "err_flux",
        "Catalog": "catalog",
        "Reference": "reference",
        "Flag": "flag",
    }
    df = df.rename(columns={col: rename_map.get(col, col) for col in df.columns})
    return df


def clean_measurement_errors(flux, err):
    flux = np.asarray(flux, dtype=float)
    err = np.asarray(err, dtype=float)
    err_floor = np.maximum(MIN_ABS_ERR, REL_ERR_FLOOR * np.abs(flux))
    err_clean = np.where(np.isfinite(err) & (err > 0), err, err_floor)
    err_clean = np.maximum(err_clean, err_floor)
    return err_clean


def weighted_mean_with_scatter(flux, err):
    """Inverse-variance mean with scatter/sqrt(N), followed by the error floor."""
    flux = np.asarray(flux, dtype=float)
    err = clean_measurement_errors(flux, err)
    mask = np.isfinite(flux) & np.isfinite(err) & (flux > 0) & (err > 0)
    flux = flux[mask]
    err = err[mask]
    if len(flux) == 0:
        return (np.nan, np.nan)
    weights = 1.0 / err**2
    avg_flux = np.sum(weights * flux) / np.sum(weights)
    formal_err = 1.0 / np.sqrt(np.sum(weights))
    if len(flux) > 1:
        weighted_var = np.sum(weights * (flux - avg_flux) ** 2) / np.sum(weights)
        scatter_err = np.sqrt(weighted_var) / np.sqrt(len(flux))
    else:
        scatter_err = 0.0
    avg_err = np.sqrt(formal_err**2 + scatter_err**2)
    avg_err = max(avg_err, REL_ERR_FLOOR * abs(avg_flux), MIN_ABS_ERR)
    return (avg_flux, avg_err)


def make_output_row(
    template_row, freq, flux, err_flux, catalog, reference, year, is_upper, n_averaged=1
):
    row = dict(template_row)
    row["freq."] = freq
    row["energy_eV"] = H_EV_S * freq
    row["flux"] = flux
    row["err_flux"] = 0.0 if is_upper else err_flux
    row["catalog"] = catalog
    row["reference"] = reference
    row["year"] = year
    row["is_upper"] = bool(is_upper)
    row["flag"] = "UL" if is_upper else ""
    row["n_averaged"] = n_averaged
    return row


def is_upper_from_columns(df):
    flag_upper = df["flag"].astype(str).str.strip().str.upper().eq("UL")
    if "is_upper" in df.columns:
        col_upper = to_bool_upper(df["is_upper"])
    else:
        col_upper = pd.Series(False, index=df.index)
    err_upper = df["err_flux"].le(0)
    return flag_upper | col_upper | err_upper


def read_input(input_path: str | Path) -> pd.DataFrame:
    """Read UTF-8 (or GBK) CSV, normalize column aliases and validate required columns.

    Requires frequency, nu F_nu and its error; canonical names are ``freq.``,
    ``flux`` and ``err_flux``. Invalid numeric cells become NaN; malformed
    CSV records raise an error rather than being silently skipped.
    """
    try:
        frame = pd.read_csv(input_path, skipinitialspace=True, encoding="utf-8-sig")
    except UnicodeDecodeError:
        frame = pd.read_csv(input_path, skipinitialspace=True, encoding="gbk")
    frame = standardize_column_names(frame)
    if frame.columns.duplicated().any():
        raise ValueError("Duplicate columns after SED column-name normalization.")
    missing = [c for c in ("freq.", "flux", "err_flux") if c not in frame]
    if missing:
        raise ValueError(f"Missing required CSV columns: {missing}")
    for column in ("freq.", "flux", "err_flux"):
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    return frame


def select_fit_data(raw: pd.DataFrame, source_name: str) -> pd.DataFrame:
    """Select and merge a frame returned by :func:`read_input`, without mutating it.

    At E >= 100 MeV keep only the latest reference year at each exact frequency;
    below that threshold use all years. A missing reference year becomes 2000.
    Combine detections by inverse-variance weighting with scatter and a 5%
    error floor. Keep the largest upper limit separately at each frequency.
    Upper limits have flag UL, a truthy is_upper marker, or nonpositive error.
    Missing detection errors receive the error floor, not an upper-limit flag.

    Extra columns are retained from the representative row, not averaged.
    ``n_averaged`` counts contributing detections or candidate upper limits.
    """
    df = raw.copy()
    # Integer CSV errors must accept a fractional floor. All-empty flag columns
    # are inferred as numeric by pandas, so convert them before assigning UL.
    df["err_flux"] = df["err_flux"].astype(float)
    for column, default in (("reference", ""), ("catalog", "Unknown"), ("flag", "")):
        if column not in df:
            df[column] = default
    df["flag"] = df["flag"].astype(object).fillna("").astype(str)
    valid = (
        np.isfinite(df["freq."]) & np.isfinite(df["flux"]) & (df["freq."] > 0) & (df["flux"] > 0)
    )
    df = df.loc[valid].copy()
    if df.empty:
        raise ValueError("No valid rows with finite positive frequency and flux.")
    df["year"] = df["reference"].apply(extract_year)
    df["is_upper"] = is_upper_from_columns(df)
    measured = ~df["is_upper"]
    df.loc[measured, "err_flux"] = clean_measurement_errors(
        df.loc[measured, "flux"].to_numpy(), df.loc[measured, "err_flux"].to_numpy()
    )
    df.loc[df["is_upper"], "err_flux"] = 0.0
    df.loc[df["is_upper"], "flag"] = "UL"
    df["energy_eV"] = H_EV_S * df["freq."]
    gamma = df["energy_eV"] >= E_GAMMA_THRESHOLD
    rows = []

    def add_measurement(group, freq, high_energy):
        template = group.iloc[0].to_dict()
        flux, error = weighted_mean_with_scatter(
            group["flux"].to_numpy(), group["err_flux"].to_numpy()
        )
        if not (np.isfinite(flux) and np.isfinite(error)):
            return
        multiple = len(group) > 1
        catalog = template.get("catalog", "Gamma" if high_energy else "Single")
        reference = template.get("reference", "")
        year = template["year"]
        if multiple:
            catalog = "Gamma_latest_avg" if high_energy else "LowE_Avg"
            reference = f"Gamma_latest_{source_name}" if high_energy else f"Avg_{source_name}"
            if not high_energy:
                year = 0.0
        rows.append(
            make_output_row(
                template, freq, flux, error, catalog, reference, year, False, len(group)
            )
        )

    def add_upper(group, freq):
        largest = group.sort_values("flux", ascending=False).iloc[0].to_dict()
        rows.append(
            make_output_row(
                largest,
                freq,
                largest["flux"],
                0.0,
                largest["catalog"],
                largest["reference"],
                largest["year"],
                True,
                len(group),
            )
        )

    # Preserve the standalone assembly/sort order, including equal-frequency rows.
    for freq, group in df.loc[gamma].groupby("freq."):
        latest = group.loc[group["year"] == group["year"].max()]
        detections = latest.loc[~latest["is_upper"]]
        limits = latest.loc[latest["is_upper"]]
        if not detections.empty:
            add_measurement(detections, freq, True)
        if not limits.empty:
            add_upper(limits, freq)
    low = df.loc[~gamma]
    for freq, group in low.loc[~low["is_upper"]].groupby("freq."):
        add_measurement(group, freq, False)
    for freq, group in low.loc[low["is_upper"]].groupby("freq."):
        add_upper(group, freq)
    if not rows:
        raise ValueError("No valid data points remain after selection.")
    result = pd.DataFrame(rows)
    front = [
        "freq.",
        "energy_eV",
        "flux",
        "err_flux",
        "catalog",
        "reference",
        "year",
        "flag",
        "is_upper",
        "n_averaged",
    ]
    return (
        result[front + [c for c in result if c not in front]]
        .sort_values("freq.")
        .reset_index(drop=True)
    )


def plot_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Keep the standalone raw-plot convention: finite, positive flux/frequency, error >= 0."""
    valid = (
        np.isfinite(frame["freq."])
        & np.isfinite(frame["flux"])
        & np.isfinite(frame["err_flux"])
        & (frame["freq."] > 0)
        & (frame["flux"] > 0)
        & (frame["err_flux"] >= 0)
    )
    return frame.loc[valid].rename(columns={"freq.": "freq"}).copy()
