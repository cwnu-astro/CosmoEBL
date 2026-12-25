#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Fixed-PAge + H(z) + Pantheon+SH0ES + Quasar + SSC SED + direct exact S21 EBL MCMC pipeline with S21 physical-uncertainty propagation.

Single-source configuration: FL16Y J0159.5+1046 at z=1.6772, with three automated SSC+delta_comp Nelder-Mead prefit passes and the interactive prefit GUI disabled by default.

All valid measured rows in FL16Y J0159.5+1046_fit_data.csv are used in the SED likelihood. No observed-frequency or observed-energy fitting cut is applied.

The synchrotron component includes homogeneous one-zone synchrotron self-absorption
(SSA) through agnpy's Synchrotron(blob, ssa=True).  The custom LPPL electron
distribution supplies its matching analytic SSA derivative integrand.

At the MAP point the program also writes joint and SED-only fit-statistics tables,
including N, k, degrees of freedom, residual chi-square, reduced chi-square,
full log-likelihood, AIC/AICc/BIC, and chi-square-only diagnostic criteria.

The complete posterior is additionally propagated to the SSC derived physical
quantities U_B, U_e, U_e/U_B, n_e,total, U_p, P_B, P_e, P_p, and P_jet. Their
p16/median/p84 intervals and MAP values are written to *fit_parameter_summary.csv.

All PAge expansion-history parameters, cosmology/quasar nuisance parameters,
all nine SSC parameters (including the independently fitted emission-region
radius log10_R), and delta_comp are sampled by emcee.  The automated Nelder-Mead
initialization remains SED-only and optimizes the same nine SSC parameters plus
delta_comp.

This version does not use a PAge optical-depth interpolation grid or NPZ emulator.  Each sampled PAge model directly evaluates the complete central S21 chain:
    S21 j_nu -> equation-(9) PAge rescaling -> evolving EBL -> tau_gamma_gamma.

A single residual completeness nuisance parameter is fitted:
    A_comp = 1 + delta_comp,    delta_comp ~ Uniform(-0.9, 0.9).
Because j_nu -> EBL -> tau is linear, A_comp is applied exactly as a multiplicative
scaling of the central optical depth and its propagated S21 uncertainty.

Optimized version with a split H(z) likelihood:

1. Non-Moresco 17 H(z) points:
   use only the point-by-point statistical uncertainty,
       chi2_other = sum_i [(H_obs_i - H_th_i) / sigma_i]^2

2. Moresco 15 H(z) points:
   use a full covariance matrix built from data_MM20.dat,
       chi2_moresco = residual^T C_Moresco^{-1} residual

3. Pantheon+SH0ES SNe Ia:
   use the full statistical+systematic covariance matrix,
       chi2_sn = Delta_mu^T C_SN^{-1} Delta_mu
   as described in the reference text.  The theoretical luminosity distance
   follows the Pantheon+/SH0ES redshift convention:
       d_L = (1 + zHEL) * c * int_0^zHD dz' / H(z')

4. Quasar:
   run only the Type I three-dimensional luminosity relation from Eq. (10):
       Type I three-dimensional: a_bar = 5, alpha free.
   Eq. (11) is used for the quasar D'Agostini likelihood.

Input files searched in current directory, ./data, and ../data by default:
    Hz_data_32points.xlsx
    data_MM20.dat
    Pantheon+SH0ES.dat
    Pantheon+SH0ES_STAT+SYS.cov
    quasar_lusso2020_real.csv
"""

from __future__ import annotations

import json
import os
import sys
import subprocess
import warnings
import time
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from functools import lru_cache
from multiprocessing import Pool, cpu_count
from typing import Dict, Iterable, Tuple

# Batch jobs use one independent Python process per source.  Prevent BLAS and
# NumPy backends from opening additional hidden threads inside every worker.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import numpy as np
import pandas as pd

import matplotlib
# The interactive prefit GUI is enabled by default for single-source runs.
# Set SHOW_INTERACTIVE_PREFIT_GUI=0 before launching Python to disable it explicitly.
# When the GUI is disabled, use the non-interactive Agg backend so batch/headless
# runs do not open or wait for any visualization window.
_GUI_REQUESTED_AT_IMPORT = os.environ.get(
    "SHOW_INTERACTIVE_PREFIT_GUI", "1"
).strip().lower() in {"1", "true", "yes"}
if not _GUI_REQUESTED_AT_IMPORT:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator

from scipy.optimize import minimize
from scipy.interpolate import interp1d
from scipy.integrate import cumulative_trapezoid

from s21_page_tau_exact_core import (
    compute_central_tau_for_page,
    compute_tau_with_s21_uncertainty_for_page,
)
from scipy.ndimage import gaussian_filter, gaussian_filter1d
from scipy.stats import gaussian_kde
import emcee

warnings.filterwarnings("ignore")

# Keep Matplotlib widgets and callback objects alive for the entire GUI lifetime.
# Some backends return from plt.show() while the window still exists; without
# persistent references sliders can move visually while callbacks stop running.
GUI_WIDGET_REFS = []

# Fast reference-fractional S21 uncertainty templates.  Each value stores
# (tau_reference, sigma_tau_reference) as tuples so it is multiprocessing-safe.
_S21_UNCERTAINTY_REFERENCE_CACHE = {}


def _local_timestamp() -> str:
    """Return a timezone-aware timestamp suitable for per-source log files."""
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _format_duration(seconds: float) -> str:
    """Format elapsed/remaining wall time compactly."""
    seconds = max(0, int(round(float(seconds))))
    hours, remainder = divmod(seconds, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours:
        return f"{hours:d}h {minutes:02d}m {secs:02d}s"
    if minutes:
        return f"{minutes:d}m {secs:02d}s"
    return f"{secs:d}s"


def _run_emcee_with_progress(
    sampler,
    initial_state,
    nsteps: int,
    stage_name: str,
    report_fraction: float = 0.05,
):
    """Run one emcee stage and emit readable line-oriented progress messages."""
    total = int(nsteps)
    if total < 0:
        raise ValueError(f"{stage_name}: nsteps must be non-negative, got {total}.")
    if total == 0:
        print(f"[{_local_timestamp()}] {stage_name}: skipped (0 steps)", flush=True)
        return initial_state

    fraction = float(report_fraction)
    if not np.isfinite(fraction) or fraction <= 0.0:
        fraction = 0.05
    report_every = max(1, int(np.ceil(total * min(fraction, 1.0))))

    started = time.perf_counter()
    print(
        f"[{_local_timestamp()}] {stage_name}: started, total_steps={total}",
        flush=True,
    )

    state = initial_state
    for step, state in enumerate(
        sampler.sample(initial_state, iterations=total, progress=False),
        start=1,
    ):
        if step == 1 or step % report_every == 0 or step == total:
            elapsed = time.perf_counter() - started
            rate = step / elapsed if elapsed > 0.0 else 0.0
            eta = (total - step) / rate if rate > 0.0 else float("nan")
            eta_text = _format_duration(eta) if np.isfinite(eta) else "unknown"
            print(
                f"[{_local_timestamp()}] {stage_name}: "
                f"{step}/{total} ({100.0 * step / total:.1f}%), "
                f"elapsed={_format_duration(elapsed)}, ETA={eta_text}",
                flush=True,
            )

    elapsed = time.perf_counter() - started
    print(
        f"[{_local_timestamp()}] {stage_name}: completed in "
        f"{_format_duration(elapsed)}",
        flush=True,
    )
    return state


# ============================================================
# 0. 全局设置
# ============================================================

SHOW_PLOTS = True          # True: 运行时弹出图片窗口；False: 只保存图片
RANDOM_SEED = 1234

# MCMC 并行进程数；1 表示不并行。批处理器会把每个对象内部的该值设为 1，
# 以避免“对象级并行 + MCMC 进程并行”的嵌套超额占用。
NPROCESSES = int(os.environ.get("JOINT_NPROCESSES", "8"))

# 输入文件。环境变量允许批处理子进程在对象目录中运行时继续访问共享数据。
HZ_EXCEL_FILE = os.environ.get("HZ_EXCEL_FILE", "Hz_data_32points.xlsx")
SYSTEMATICS_FILE = os.environ.get("SYSTEMATICS_FILE", "data_MM20.dat")
SN_FILE = os.environ.get("SN_FILE", "Pantheon+SH0ES.dat")
SN_COV_FILE = os.environ.get("SN_COV_FILE", "Pantheon+SH0ES_STAT+SYS.cov")
QUASAR_FILE = os.environ.get("QUASAR_FILE", "quasar_lusso2020_real.csv")
REQUIRE_SN_FULL_COVARIANCE = True
EXPECTED_N_SN_AFTER_Z_CUT = 1590

# 对 Moresco 数据默认采用和 cc_fit.py / CC covariance 脚本一致的推荐组合：
# C_Moresco = C_diag + C_imf + C_spsooo
MORESCO_SYSTEMATIC_COMPONENTS = ("diag", "imf", "spsooo")

# 按 Reference 是否以 "Moresco" 开头分组。
# 这样 "Borghi, Moresco & Cimatti (2022)" 不计入 Moresco 15 点。
EXPECTED_N_MORESCO = 15
EXPECTED_N_NON_MORESCO = 17

# PAge 数值表精度。数值越大越准，但 likelihood 越慢。
PAGE_NGRID = 1200
DL_NGRID = 700

# For quasar data up to z~7.5, d_L must be integrated beyond the SNe range.
# Keep dense low-z grid for Pantheon+ and add a high-z branch for quasars.
DL_ZMAX_CAP = 8.5


# ============================================================
# 1. 常数
# ============================================================

C_KMS = 299792.458          # speed of light, km/s
MPC_TO_CM = 3.0856775814913673e24  # Mpc to cm
Gyr_per_H0 = 977.792        # convert H0 from km/s/Mpc to Gyr^-1


# ============================================================
# 2. PAge 模型
# ============================================================

class PAge:
    """
    PAge approximation.

    Input:
        t0 : cosmic age, Gyr
        H0 : Hubble constant, km/s/Mpc
        q0 : deceleration parameter
    """

    def __init__(self, t0: float, H0: float, q0: float):
        self.t0 = float(t0)
        self.H0 = float(H0)
        self.q0 = float(q0)

        if self.t0 <= 0 or self.H0 <= 0 or not np.isfinite([self.t0, self.H0, self.q0]).all():
            raise ValueError("Invalid PAge parameters.")

        # H0 in Gyr^-1
        self.H0g = self.H0 / Gyr_per_H0

        # p_age = H0 * t0
        self.p_age = self.H0g * self.t0
        if self.p_age <= 0 or not np.isfinite(self.p_age):
            raise ValueError("Invalid p_age.")

        # eta
        self.eta = 1.0 - 1.5 * self.p_age**2 * (1.0 + self.q0)

        self._build_interpolators()

    def H_of_t(self, t: float) -> float:
        """PAge H(t), unit: Gyr^-1."""
        if t <= 1e-4:
            return 2.0 / (3.0 * max(t, 1e-6))

        H0t = self.H0g * t

        if H0t < 1e-3:
            return 2.0 / (3.0 * t)

        ratio = 1.0 + (2.0 / 3.0) * (
            1.0 - self.eta * H0t / self.p_age
        ) * (
            1.0 / H0t - 1.0 / self.p_age
        )

        if ratio <= 0 or not np.isfinite(ratio):
            return 2.0 / (3.0 * t)

        return self.H0g * ratio

    def _build_interpolators(self) -> None:
        """
        Construct H(z) and d_L(z) from the same analytic PAge relations used
        by ``s21_page_tau_exact_core.py``.

        This replaces the former explicit-Euler t -> z integration, which
        paired the updated redshift with H evaluated at the previous time
        step.  No likelihood, prior, data, SSC, EBL, uncertainty, MCMC, or
        plotting logic is changed.
        """

        # The exact S21 engine uses x = t/t0 and
        #
        #   a(x) = x^(2/3) exp[(x-1)(eta*x + 3*p_age - eta - 2)/3],
        #   H(x)/H0 = 1 + 2/(3*p_age) (1-eta*x) (1/x-1).
        #
        # Use the same analytic relations here and invert a(x)=1/(1+z)
        # through a dense monotonic lookup.  The lookup is local to this PAge
        # object, so it remains safe when the exact S21 engine reconfigures its
        # own process-local global PAge parameters.
        x_lookup = np.geomspace(1.0e-5, 1.0, 20000)
        exponent = (
            (x_lookup - 1.0)
            * (self.eta * x_lookup + 3.0 * self.p_age - self.eta - 2.0)
            / 3.0
        )
        a_lookup = np.power(x_lookup, 2.0 / 3.0) * np.exp(exponent)

        if (
            np.any(~np.isfinite(a_lookup))
            or np.any(a_lookup <= 0.0)
            or np.any(np.diff(a_lookup) <= 0.0)
        ):
            raise ValueError("The PAge parameters do not give a monotonic scale factor.")

        z_lookup = 1.0 / a_lookup[::-1] - 1.0
        x_at_z_lookup = x_lookup[::-1]

        # The H(z), SNe, quasar, and SSC-distance branches need z up to about
        # 8.5.  Keep the same external redshift cap used by the original main
        # script while evaluating the expansion history with the exact PAge
        # analytic formula.
        z_required = float(DL_ZMAX_CAP)
        if z_lookup[-1] < z_required:
            raise ValueError(
                f"PAge lookup reaches only z={z_lookup[-1]:.6g}, "
                f"below required z={z_required:.6g}."
            )

        self.zmax = z_required / 0.995

        # Preserve the original dense low-z / high-z distance-grid layout.
        z_dL_max = min(self.zmax * 0.995, DL_ZMAX_CAP)
        grid_parts = [np.linspace(0.0, min(0.1, z_dL_max), 1000)]
        if z_dL_max > 0.1:
            grid_parts.append(np.linspace(0.1, min(3.0, z_dL_max), 4000))
        if z_dL_max > 3.0:
            grid_parts.append(np.linspace(3.0, z_dL_max, 3000))
        zc = np.unique(np.concatenate(grid_parts))

        x_zc = np.interp(zc, z_lookup, x_at_z_lookup)
        hubble_ratio = 1.0 + (
            2.0
            / (3.0 * self.p_age)
            * (1.0 - self.eta * x_zc)
            * (1.0 / x_zc - 1.0)
        )
        Hz_vals = self.H0 * hubble_ratio

        if (
            np.any(~np.isfinite(Hz_vals))
            or np.any(Hz_vals <= 0.0)
        ):
            raise ValueError("Invalid PAge H(z) values from analytic relation.")

        # Retain z_grid/H_grid attributes and the public interpolation interface
        # used elsewhere in the script.
        self.z_grid = zc
        self.H_grid = Hz_vals
        self.Hz_interp = interp1d(
            self.z_grid,
            self.H_grid,
            kind="linear",
            bounds_error=False,
            fill_value="extrapolate",
            assume_sorted=True,
        )

        integral = cumulative_trapezoid(
            C_KMS / Hz_vals,
            zc,
            initial=0.0,
        )
        dL_vals = (1.0 + zc) * integral

        self.dL_interp = interp1d(
            zc,
            dL_vals,
            kind="linear",
            bounds_error=False,
            fill_value="extrapolate",
            assume_sorted=True,
        )

    def Hz(self, z):
        z = np.clip(np.atleast_1d(z), 0.0, self.zmax)
        return self.Hz_interp(z)

    def dL(self, z):
        z = np.clip(np.atleast_1d(z), 0.0, self.zmax * 0.995)
        return self.dL_interp(z)

    def mu(self, z):
        dL = self.dL(z)
        # dL 单位是 Mpc。这里默认 z 同时用于积分和 (1+z) 前因子。
        return 5.0 * np.log10(np.maximum(dL, 1.0)) + 25.0

    def mu_pantheon(self, zHD, zHEL):
        """
        Pantheon+/SH0ES convention for the theoretical distance modulus.

        zHD  : Hubble-diagram / cosmological redshift used in the integral.
        zHEL : heliocentric redshift used in the luminosity-distance prefactor.

        The model is
            d_L = (1 + zHEL) * c * integral_0^zHD dz' / H(z')

        Since self.mu(zHD) uses
            d_L = (1 + zHD) * c * integral_0^zHD dz' / H(z'),
        we apply the correction
            5 log10[(1 + zHEL) / (1 + zHD)].
        """
        zHD = np.asarray(zHD, dtype=float)
        zHEL = np.asarray(zHEL, dtype=float)
        mu_hd = self.mu(zHD)
        correction = 5.0 * np.log10((1.0 + zHEL) / (1.0 + zHD))
        return mu_hd + correction


# ============================================================
# 3. 文件与协方差工具
# ============================================================

def _extended_search_dirs(search_dirs=(".", "data", "../data")) -> list[str]:
    """Return shared-data search directories usable in both single and batch modes."""
    candidates = list(search_dirs)
    joint_data_root = os.environ.get("JOINT_DATA_ROOT", "").strip()
    if joint_data_root:
        candidates.extend([joint_data_root, os.path.join(joint_data_root, "data")])

    try:
        script_dir = os.path.dirname(os.path.abspath(__file__))
        candidates.extend([
            script_dir,
            os.path.join(script_dir, "data"),
            os.path.dirname(script_dir),
        ])
    except Exception:
        pass

    sed_root = os.environ.get("SED_DATA_ROOT", "").strip()
    if sed_root:
        parent = os.path.dirname(os.path.abspath(os.path.expanduser(sed_root)))
        candidates.extend([parent, os.path.join(parent, "data")])

    unique: list[str] = []
    for directory in candidates:
        if directory is None or str(directory).strip() == "":
            continue
        expanded = os.path.expanduser(str(directory))
        if expanded not in unique:
            unique.append(expanded)
    return unique


def find_existing_file(filename: str, search_dirs=(".", "data", "../data")) -> str:
    """Locate an input file in the current, shared-data, and script directories."""
    if filename is None:
        raise ValueError("filename must not be None")

    filename = os.path.expanduser(str(filename))
    if os.path.exists(filename):
        return os.path.abspath(filename)

    searched = _extended_search_dirs(search_dirs)
    for directory in searched:
        path = os.path.join(directory, filename)
        if os.path.exists(path):
            return os.path.abspath(path)

    raise FileNotFoundError(
        f"Cannot find file: {filename}\n"
        f"Searched in: {', '.join(searched)}"
    )


def find_optional_existing_file(filename: str | None, search_dirs=(".", "data", "../data")) -> str | None:
    """Return an existing input path if found; otherwise return ``None``."""
    if filename is None or str(filename).strip() == "":
        return None
    try:
        return find_existing_file(filename, search_dirs=search_dirs)
    except FileNotFoundError:
        return None



def load_covariance_matrix_file(filename: str, expected_n: int | None = None) -> np.ndarray:
    """
    Load a covariance matrix from common Pantheon/Pantheon+ formats.

    Supported formats:
      1. .npy file containing an N x N matrix;
      2. text file containing an N x N table;
      3. text file containing N*N values in one column;
      4. Pantheon-style text file containing first value N followed by N*N covariance entries.

    Notes
    -----
    Some released covariance files can contain tiny numerical asymmetries after text parsing.
    For tiny asymmetries we symmetrize by 0.5*(C+C.T).  If the asymmetry is large, the file
    is probably read with a wrong format or is not the expected covariance file, and an error
    is raised with diagnostics.
    """
    path = find_existing_file(filename)

    if path.lower().endswith(".npy"):
        cov = np.load(path)
    else:
        arr = np.loadtxt(path)
        if arr.ndim == 2 and arr.shape[0] == arr.shape[1]:
            cov = arr
        else:
            flat = np.asarray(arr, dtype=float).ravel()
            if flat.size == 0:
                raise ValueError(f"Empty covariance file: {path}")

            candidates = []

            # Pantheon-style covariance often stores N as the first value.
            n0 = int(round(float(flat[0])))
            if n0 > 0 and flat.size == n0 * n0 + 1:
                values = flat[1:]
                candidates.append(("header_N_row_major", values.reshape((n0, n0), order="C")))
                candidates.append(("header_N_col_major", values.reshape((n0, n0), order="F")))

            # Some files contain only N*N entries without the first dimension.
            n = int(round(np.sqrt(flat.size)))
            if n * n == flat.size:
                candidates.append(("plain_row_major", flat.reshape((n, n), order="C")))
                candidates.append(("plain_col_major", flat.reshape((n, n), order="F")))

            if not candidates:
                raise ValueError(
                    f"Cannot infer square covariance matrix from {path}: "
                    f"number of values={flat.size}. If this is a compressed .gz covariance, "
                    "decompress it first or provide the full STAT+SYS covariance file."
                )

            # Choose the candidate with the smallest asymmetry.
            scored = []
            for label, mat in candidates:
                asym = float(np.nanmax(np.abs(mat - mat.T)))
                scale = float(max(np.nanmax(np.abs(mat)), 1.0))
                rel_asym = asym / scale
                scored.append((rel_asym, asym, label, mat))
            scored.sort(key=lambda x: (x[0], x[1]))
            rel_asym, max_asym, read_label, cov = scored[0]
            print(
                f"SNe covariance read mode: {read_label}, shape={cov.shape}, "
                f"max_asym={max_asym:.3e}, rel_asym={rel_asym:.3e}",
                flush=True,
            )

    cov = np.asarray(cov, dtype=float)
    if cov.ndim != 2 or cov.shape[0] != cov.shape[1]:
        raise ValueError(f"Covariance matrix must be square. Got shape={cov.shape} from {path}.")
    if expected_n is not None and cov.shape[0] != expected_n:
        # Do not raise here because the full covariance may correspond to the pre-cut sample.
        print(
            f"Warning: covariance dimension is {cov.shape[0]}, expected_n={expected_n}. "
            "This is acceptable only if the full covariance is later cut by the same SNe mask.",
            flush=True,
        )
    if not np.isfinite(cov).all():
        raise ValueError(f"Non-finite values found in covariance matrix: {path}")

    max_asym = float(np.max(np.abs(cov - cov.T)))
    max_abs = float(max(np.max(np.abs(cov)), 1.0))
    rel_asym = max_asym / max_abs

    # Strict enough to catch wrong files, but not so strict that tiny text-format noise aborts.
    if max_asym > 1e-8 and rel_asym > 1e-6:
        raise ValueError(
            f"SNe covariance matrix is not symmetric: {path}. "
            f"max|C-C.T|={max_asym:.3e}, relative={rel_asym:.3e}. "
            "This usually means the covariance file was read with the wrong format, "
            "or the file is not the full Pantheon+SH0ES STAT+SYS covariance matrix."
        )
    if max_asym > 0:
        print(
            f"Warning: symmetrizing SNe covariance matrix; "
            f"max|C-C.T|={max_asym:.3e}, relative={rel_asym:.3e}",
            flush=True,
        )
        cov = 0.5 * (cov + cov.T)

    return cov

def invert_symmetric_covariance(cov: np.ndarray, label: str = "covariance") -> tuple[np.ndarray, str, float, float]:
    """Invert a covariance matrix and report method, identity error, and condition number."""
    eigvals = np.linalg.eigvalsh(cov)
    if eigvals.min() <= 0:
        print(f"Warning: {label} has non-positive minimum eigenvalue {eigvals.min():.3e}.")
    cond = float(np.linalg.cond(cov))
    try:
        inv_cov = np.linalg.inv(cov)
        method = "inverse"
    except np.linalg.LinAlgError:
        inv_cov = np.linalg.pinv(cov)
        method = "pseudo_inverse"
        print(f"Warning: {label} is singular/ill-conditioned; using pseudo-inverse.")
    identity_error = float(np.max(np.abs(inv_cov @ cov - np.eye(len(cov)))))
    return inv_cov, method, identity_error, cond

def load_systematics_table(filename: str = SYSTEMATICS_FILE) -> Dict[str, np.ndarray]:
    """
    读取 data_MM20.dat 系统误差表。

    需要列：
        z_model, IMF, SLIB, SPS, SPS-old/other

    表中的 IMF/SLIB/SPS/spsooo 是百分比误差，例如 2 表示 2%。
    """
    filename = find_existing_file(filename)
    zmod, imf, slib, sps, spsooo = np.genfromtxt(
        filename,
        comments="#",
        usecols=(0, 1, 2, 3, 4),
        unpack=True,
    )

    arrays = {
        "zmod": np.asarray(zmod, dtype=float),
        "imf": np.asarray(imf, dtype=float),
        "slib": np.asarray(slib, dtype=float),
        "sps": np.asarray(sps, dtype=float),
        "spsooo": np.asarray(spsooo, dtype=float),
    }

    for name, arr in arrays.items():
        if arr.size == 0 or not np.isfinite(arr).all():
            raise ValueError(f"Invalid values found in systematics column: {name}")

    order = np.argsort(arrays["zmod"])
    out = {name: arr[order] for name, arr in arrays.items()}

    if np.any(np.diff(out["zmod"]) <= 0):
        raise ValueError("zmod in systematics table must be strictly increasing after sorting.")

    return out


def outer_covariance(h_obs: np.ndarray, frac: np.ndarray) -> np.ndarray:
    """系统误差协方差：C_sys = s s^T，其中 s_i = H_i * fractional_error_i."""
    vec = np.asarray(h_obs, dtype=float) * np.asarray(frac, dtype=float)
    return np.outer(vec, vec)


def build_moresco_covariance(
    moresco_hz: pd.DataFrame,
    systematics_file: str = SYSTEMATICS_FILE,
    components: Iterable[str] = MORESCO_SYSTEMATIC_COMPONENTS,
) -> Dict[str, object]:
    """为 Reference 以 Moresco 开头的 H(z) 子样本构造协方差矩阵。"""
    if len(moresco_hz) == 0:
        raise ValueError("No Moresco H(z) points were provided for covariance construction.")

    sys = load_systematics_table(systematics_file)
    z = moresco_hz["z"].to_numpy(float)
    h = moresco_hz["H_obs"].to_numpy(float)
    sigma = moresco_hz["sigma_H"].to_numpy(float)

    if not np.isfinite(z).all() or not np.isfinite(h).all() or not np.isfinite(sigma).all():
        raise ValueError("Non-finite values found in Moresco H(z) subset.")
    if np.any(sigma <= 0):
        raise ValueError("Moresco sigma_H must be positive.")

    frac_imf = np.interp(z, sys["zmod"], sys["imf"]) / 100.0
    frac_slib = np.interp(z, sys["zmod"], sys["slib"]) / 100.0
    frac_sps = np.interp(z, sys["zmod"], sys["sps"]) / 100.0
    frac_spsooo = np.interp(z, sys["zmod"], sys["spsooo"]) / 100.0

    cov_components = {
        "diag": np.diag(sigma ** 2),
        "imf": outer_covariance(h, frac_imf),
        "slib": outer_covariance(h, frac_slib),
        "sps": outer_covariance(h, frac_sps),
        "spsooo": outer_covariance(h, frac_spsooo),
    }

    components = tuple(components)
    valid = set(cov_components)
    bad = [c for c in components if c not in valid]
    if bad:
        raise ValueError(f"Unknown covariance components for Moresco sample: {bad}. Valid={sorted(valid)}")

    cov = np.zeros_like(cov_components["diag"], dtype=float)
    for c in components:
        cov += cov_components[c]

    if not np.allclose(cov, cov.T, rtol=0, atol=1e-10):
        raise ValueError("Moresco covariance is not symmetric.")

    eigvals = np.linalg.eigvalsh(cov)
    cond_number = float(np.linalg.cond(cov))

    try:
        inv_cov = np.linalg.inv(cov)
        inverse_method = "inverse"
    except np.linalg.LinAlgError:
        inv_cov = np.linalg.pinv(cov)
        inverse_method = "pseudo_inverse"
        print("Warning: Moresco covariance is singular/ill-conditioned; using pseudo-inverse.")

    identity_error = float(np.max(np.abs(inv_cov @ cov - np.eye(len(cov)))))

    return {
        "cov": cov,
        "inv_cov": inv_cov,
        "cov_components": cov_components,
        "components_used": components,
        "inverse_method": inverse_method,
        "identity_error": identity_error,
        "condition_number": cond_number,
        "min_eigenvalue": float(eigvals.min()),
        "max_eigenvalue": float(eigvals.max()),
        "systematics_file": find_existing_file(systematics_file),
    }


# ============================================================
# 4. 读取 H(z) 数据
# ============================================================

def load_hz(excel_file: str = HZ_EXCEL_FILE, systematics_file: str = SYSTEMATICS_FILE) -> pd.DataFrame:
    """
    从 Excel 文件读取 H(z) 数据，并按 Reference 分成两类：

    1. Moresco 15 点：Reference 以 "Moresco" 开头。
       这部分数据调用 data_MM20.dat 构造系统误差协方差矩阵。

    2. 非 Moresco 17 点：Reference 不以 "Moresco" 开头。
       这部分数据只使用逐点统计误差。
    """
    filename = find_existing_file(excel_file)
    raw = pd.read_excel(filename)

    raw.columns = [str(c).strip() for c in raw.columns]

    rename_map = {
        "z": "z",
        "redshift": "z",
        "Redshift": "z",
        "Hz": "H_obs",
        "H(z)": "H_obs",
        "H_obs": "H_obs",
        "Hobs": "H_obs",
        "errHz": "sigma_H",
        "sigma_H": "sigma_H",
        "errH": "sigma_H",
        "sigma": "sigma_H",
        "Reference": "Reference",
        "reference": "Reference",
    }

    keep_cols = {c: rename_map[c] for c in raw.columns if c in rename_map}
    hz = raw.rename(columns=keep_cols)

    required = ["z", "H_obs", "sigma_H", "Reference"]
    missing = [c for c in required if c not in hz.columns]
    if missing:
        raise ValueError(
            f"Missing required columns in {filename}: {missing}.\n"
            f"Available columns: {list(raw.columns)}\n"
            "Expected columns like: z, Hz, errHz, Reference."
        )

    hz = hz[required].copy()

    for c in ["z", "H_obs", "sigma_H"]:
        hz[c] = pd.to_numeric(hz[c], errors="coerce")

    hz["Reference"] = hz["Reference"].astype(str).str.strip()

    before = len(hz)
    hz = hz.dropna(subset=["z", "H_obs", "sigma_H", "Reference"]).reset_index(drop=True)
    dropped = before - len(hz)

    if len(hz) == 0:
        raise ValueError(f"No valid H(z) rows found in {filename}.")

    if (hz["sigma_H"] <= 0).any():
        bad = hz[hz["sigma_H"] <= 0]
        raise ValueError(f"sigma_H must be positive. Bad rows:\n{bad}")

    # 关键分组：只把 Reference 以 Moresco 开头的点归入 Moresco 系统误差子样本。
    hz["is_moresco"] = hz["Reference"].str.startswith("Moresco", na=False)

    hz = hz.sort_values("z").reset_index(drop=True)

    n_moresco = int(hz["is_moresco"].sum())
    n_non_moresco = int((~hz["is_moresco"]).sum())

    print(f"H(z) data loaded from: {filename}")
    print(f"H(z) data: {len(hz)} points")
    print(f"  Moresco covariance subset: {n_moresco} points")
    print(f"  Non-Moresco statistical-only subset: {n_non_moresco} points")

    if dropped > 0:
        print(f"Warning: dropped {dropped} invalid/empty rows from H(z) Excel file.")

    # 正式分析直接报错，不再只 warning，避免 17+15 分组错了还继续跑。
    if n_moresco != EXPECTED_N_MORESCO or n_non_moresco != EXPECTED_N_NON_MORESCO:
        raise ValueError(
            "Unexpected H(z) split counts. "
            f"Expected Moresco={EXPECTED_N_MORESCO}, non-Moresco={EXPECTED_N_NON_MORESCO}; "
            f"got Moresco={n_moresco}, non-Moresco={n_non_moresco}.\n"
            "Check the Reference column and the Moresco selection rule."
        )

    moresco_hz = hz[hz["is_moresco"]].reset_index(drop=True)
    cov_info = build_moresco_covariance(
        moresco_hz,
        systematics_file=systematics_file,
        components=MORESCO_SYSTEMATIC_COMPONENTS,
    )

    print(
        "Moresco covariance: "
        f"components={','.join(cov_info['components_used'])}, "
        f"inverse_method={cov_info['inverse_method']}, "
        f"cond={cov_info['condition_number']:.3e}, "
        f"max|C^-1 C - I|={cov_info['identity_error']:.3e}"
    )

    hz_other = hz[~hz["is_moresco"]].reset_index(drop=True)
    hz_moresco = hz[hz["is_moresco"]].reset_index(drop=True)

    # 预先缓存 likelihood 所需数组，避免 MCMC 每一步都做 DataFrame 过滤/转换。
    hz.attrs["hz_cache"] = {
        "z_all": hz["z"].to_numpy(float),
        "z_other": hz_other["z"].to_numpy(float),
        "H_obs_other": hz_other["H_obs"].to_numpy(float),
        "sigma_other": hz_other["sigma_H"].to_numpy(float),
        "z_moresco": hz_moresco["z"].to_numpy(float),
        "H_obs_moresco": hz_moresco["H_obs"].to_numpy(float),
        "n_other": int(len(hz_other)),
        "n_moresco": int(len(hz_moresco)),
    }

    hz.attrs["moresco_cov"] = cov_info["cov"]
    hz.attrs["moresco_inv_cov"] = cov_info["inv_cov"]
    hz.attrs["moresco_cov_components"] = cov_info["cov_components"]
    hz.attrs["moresco_components_used"] = cov_info["components_used"]
    hz.attrs["moresco_inverse_method"] = cov_info["inverse_method"]
    hz.attrs["moresco_identity_error"] = cov_info["identity_error"]
    hz.attrs["moresco_condition_number"] = cov_info["condition_number"]
    hz.attrs["moresco_systematics_file"] = cov_info["systematics_file"]

    return hz


# ============================================================
# 5. 读取 Pantheon+SH0ES 超新星数据
# ============================================================

def load_sn(
    filename: str = SN_FILE,
    data_dir: str = "data",
    covariance_file: str | None = SN_COV_FILE,
    require_full_covariance: bool = REQUIRE_SN_FULL_COVARIANCE,
) -> pd.DataFrame:
    """
    读取 Pantheon+SH0ES 超新星数据，并按原文 Eq. (15) 准备完整协方差矩阵。

    关键修改：不再用硬编码列号 p[2]/p[8]/p[9] 作为唯一依据，而是按表头列名读取：
        zHD                  : 用于宇宙学积分 int_0^zHD dz/H(z)
        zHEL                 : 用于 luminosity-distance 前因子 (1+zHEL)
        m_b_corr             : 校正后的观测视星等 m
        m_b_corr_err_DIAG    : 对角误差，仅用于绘图/diagnostic；正式 likelihood 使用完整 C_SN

    原文使用：
        mu_SN = m - M_B
        chi2_SN = Delta_mu^T C_SN^{-1} Delta_mu

    Pantheon+/SH0ES 常用理论距离：
        d_L = (1 + zHEL) * c * integral_0^zHD dz'/H(z')
    """
    try:
        filepath = find_existing_file(filename, search_dirs=(".", data_dir, "../data"))
    except FileNotFoundError:
        filepath = os.path.join(data_dir, filename)
        if not os.path.exists(filepath):
            raise FileNotFoundError(
                f"Cannot find file: {filename}\n"
                f"Please put {filename} in the current directory, ./{data_dir}/, or ../data/."
            )

    # Pantheon+SH0ES.dat 是空白分隔并带有表头的文本表。
    # 使用列名读取比固定列号更安全。
    sn_all = pd.read_csv(filepath, sep=r"\s+", comment="#")
    if sn_all.empty:
        raise ValueError(f"No valid SNe Ia rows found in {filepath}.")

    required_cols = ["zHD", "zHEL", "m_b_corr", "m_b_corr_err_DIAG"]
    missing = [c for c in required_cols if c not in sn_all.columns]
    if missing:
        raise ValueError(
            f"Missing required Pantheon+SH0ES columns: {missing}.\n"
            f"Available columns: {list(sn_all.columns)}\n"
            "Expected at least: zHD, zHEL, m_b_corr, m_b_corr_err_DIAG."
        )

    # original_index 用于从完整 1701 x 1701 covariance 中同步裁剪 zHD >= 0.01 的子矩阵。
    sn_all = sn_all.reset_index().rename(columns={"index": "original_index"})

    for c in required_cols:
        sn_all[c] = pd.to_numeric(sn_all[c], errors="coerce")
    sn_all["original_index"] = pd.to_numeric(sn_all["original_index"], errors="coerce").astype("Int64")

    sn_all = sn_all.dropna(subset=required_cols + ["original_index"]).copy()
    sn_all["original_index"] = sn_all["original_index"].astype(int)
    sn_all = sn_all.reset_index(drop=True)

    # 原文说 z < 0.01 的超新星不使用。这里按 Hubble-diagram redshift zHD 做 cut。
    mask = sn_all["zHD"].to_numpy(float) >= 0.01
    sn = sn_all.loc[mask].copy().reset_index(drop=True)

    if sn.empty:
        raise ValueError("No SNe Ia data remain after zHD >= 0.01 cut.")
    if np.any(sn["m_b_corr_err_DIAG"].to_numpy(float) <= 0):
        raise ValueError("SNe m_b_corr_err_DIAG must be positive.")

    if EXPECTED_N_SN_AFTER_Z_CUT is not None and len(sn) != EXPECTED_N_SN_AFTER_Z_CUT:
        print(
            "Warning: unexpected SNe count after zHD >= 0.01 cut. "
            f"Expected {EXPECTED_N_SN_AFTER_Z_CUT}, got {len(sn)}. "
            "Check whether the Pantheon+SH0ES data file matches the paper."
        )

    cov_path = find_optional_existing_file(covariance_file, search_dirs=(".", data_dir, "../data"))
    if cov_path is None:
        if require_full_covariance:
            raise FileNotFoundError(
                "The reference text uses chi2_SN = Delta_mu^T C_SN^{-1} Delta_mu, "
                "so the full SNe covariance file is required.\n"
                f"Cannot find covariance file: {covariance_file}\n"
                "Please put Pantheon+SH0ES_STAT+SYS.cov in the current directory, ./data/, or ../data/."
            )
        print("Warning: SNe full covariance not found; falling back to diagonal m_b_corr_err_DIAG only.")
        sn_cov = np.diag(sn["m_b_corr_err_DIAG"].to_numpy(float) ** 2)
        cov_method_note = "diagonal_m_b_corr_err_fallback"
    else:
        cov_all = load_covariance_matrix_file(cov_path)
        n_all = len(sn_all)
        n_cut = len(sn)

        if cov_all.shape[0] == n_all:
            keep_idx = sn["original_index"].to_numpy(int)
            sn_cov = cov_all[np.ix_(keep_idx, keep_idx)]
        elif cov_all.shape[0] == n_cut:
            # Some users may provide a covariance matrix already cut to zHD >= 0.01.
            sn_cov = cov_all
        else:
            raise ValueError(
                f"SNe covariance dimension does not match data: cov={cov_all.shape}, "
                f"all_rows={n_all}, after_zHD_cut={n_cut}."
            )
        cov_method_note = f"full_covariance_from_{cov_path}"

    sn_inv_cov, inverse_method, identity_error, cond = invert_symmetric_covariance(sn_cov, label="SNe covariance")

    # 为了兼容旧绘图代码，同时保留 z=zHD, m_b_err=m_b_corr_err_DIAG。
    sn["z"] = sn["zHD"].to_numpy(float)
    sn["m_b_err"] = sn["m_b_corr_err_DIAG"].to_numpy(float)

    sn.attrs["sn_cache"] = {
        "zHD": sn["zHD"].to_numpy(float),
        "zHEL": sn["zHEL"].to_numpy(float),
        "z": sn["zHD"].to_numpy(float),
        "m_b_corr": sn["m_b_corr"].to_numpy(float),
        "m_b_err": sn["m_b_corr_err_DIAG"].to_numpy(float),
        "cov": sn_cov,
        "inv_cov": sn_inv_cov,
        "covariance_method": cov_method_note,
        "inverse_method": inverse_method,
        "identity_error": identity_error,
        "condition_number": cond,
        "n_sn": int(len(sn)),
    }

    print(f"SNe Ia data loaded from: {filepath}")
    print(f"SNe Ia data: {len(sn)} points after zHD >= 0.01 cut")
    print(
        "SNe redshift convention: using zHD for the integral and zHEL for the (1+z) luminosity-distance prefactor."
    )
    print(
        "SNe covariance: "
        f"method={cov_method_note}, inverse_method={inverse_method}, "
        f"cond={cond:.3e}, max|C^-1 C - I|={identity_error:.3e}"
    )
    print(f"Pantheon columns include: {list(sn_all.columns)[:12]} ...")
    return sn




# ============================================================
# 6. 读取 quasar 数据
# ============================================================

def load_quasar(filename: str = QUASAR_FILE, data_dir: str = "data") -> pd.DataFrame:
    """
    读取 Lusso et al. (2020) quasar 流量数据。

    需要列：
        z
        logF_UV
        sigma_logF_UV
        logF_X
        sigma_logF_X

    这里的 logF_UV 和 logF_X 应与论文 Eq. (10) 和 Eq. (11) 中使用的
    log(F_UV), log(F_X) 一致。通常 log 为 log10，而 Eq. (10) 中的
    ln(a_bar + z) 是自然对数。
    """
    filepath = find_existing_file(filename, search_dirs=(".", data_dir, "../data"))

    qso = pd.read_csv(filepath)
    qso.columns = [str(c).strip() for c in qso.columns]

    required = ["z", "logF_UV", "sigma_logF_UV", "logF_X", "sigma_logF_X"]
    missing = [c for c in required if c not in qso.columns]
    if missing:
        raise ValueError(
            f"Missing required quasar columns in {filepath}: {missing}.\n"
            f"Available columns: {list(qso.columns)}"
        )

    qso = qso[required].copy()
    for c in required:
        qso[c] = pd.to_numeric(qso[c], errors="coerce")

    before = len(qso)
    qso = qso.dropna(subset=required).reset_index(drop=True)
    dropped = before - len(qso)

    if qso.empty:
        raise ValueError(f"No valid quasar rows found in {filepath}.")

    if np.any(qso["sigma_logF_UV"].to_numpy(float) <= 0) or np.any(qso["sigma_logF_X"].to_numpy(float) <= 0):
        raise ValueError("Quasar flux uncertainties must be positive.")

    # 缓存数组，避免 MCMC 每一步反复做 DataFrame 转换。
    qso.attrs["qso_cache"] = {
        "z": qso["z"].to_numpy(float),
        "logF_UV": qso["logF_UV"].to_numpy(float),
        "sigma_logF_UV": qso["sigma_logF_UV"].to_numpy(float),
        "logF_X": qso["logF_X"].to_numpy(float),
        "sigma_logF_X": qso["sigma_logF_X"].to_numpy(float),
        "n_qso": int(len(qso)),
        "file": filepath,
    }

    print(f"Quasar data loaded from: {filepath}")
    print(f"Quasar data: {len(qso)} points, z=[{qso['z'].min():.4f}, {qso['z'].max():.4f}]")
    if dropped > 0:
        print(f"Warning: dropped {dropped} invalid/empty rows from quasar file.")

    return qso




# ============================================================
# 7. likelihood: Type I a_bar=5 case only
# ============================================================

QSO_PARAM_NAMES = [
    "t0",      # cosmic age [Gyr]
    "H0",      # Hubble constant [km s^-1 Mpc^-1]
    "q0",      # present-day deceleration parameter
    "MB",      # SNe Ia absolute magnitude nuisance parameter
    "delta",   # intrinsic dispersion of the quasar relation
    "beta",    # intercept of the quasar relation
    "gamma",   # slope of the L_X-L_UV relation
    "alpha",   # redshift-evolution coefficient
]


# ----------------------- CosmoEBL configuration overrides -----------------------
# `cosmoebl legacy-fit --config run.yaml` resolves that YAML into a JSON
# document and points COSMOEBL_LEGACY_OVERRIDES at it.  The two
# _apply_cosmoebl_overrides() calls below copy its values over the constants
# defined in this file, each placed before anything derived from them is built.
#
# With the variable unset the document is empty and every constant keeps the
# value written here, so a run started any other way -- a batch worker, or this
# script executed directly -- behaves exactly as it did before.
_COSMOEBL_OVERRIDES = {}
_cosmoebl_override_path = os.environ.get("COSMOEBL_LEGACY_OVERRIDES", "").strip()
if _cosmoebl_override_path:
    with open(_cosmoebl_override_path, encoding="utf-8") as _cosmoebl_handle:
        _COSMOEBL_OVERRIDES = json.load(_cosmoebl_handle)
    print(f"CosmoEBL configuration: {_cosmoebl_override_path}", flush=True)


def _cosmoebl_match_shape(current, value):
    """Give an override the type the constant it replaces already had."""
    if isinstance(current, np.ndarray):
        return np.asarray(value, dtype=current.dtype).reshape(current.shape)
    if isinstance(current, tuple):
        return tuple(value)
    if isinstance(current, dict) and isinstance(value, dict):
        return {key: _cosmoebl_match_shape(current.get(key), item) for key, item in value.items()}
    return value


def _apply_cosmoebl_overrides(section, namespace):
    """Copy one section of the override document over module constants.

    Only names this script already defines are accepted, so a key that does not
    correspond to a constant raises here instead of being silently dropped --
    the point of putting the configuration in one file is that editing it has a
    visible effect. Returns the names it changed.
    """
    block = _COSMOEBL_OVERRIDES.get(section) or {}
    for name, value in block.items():
        if name not in namespace:
            raise KeyError(
                f"COSMOEBL_LEGACY_OVERRIDES section {section!r} names {name!r}, "
                "which is not a constant of this script."
            )
        namespace[name] = _cosmoebl_match_shape(namespace[name], value)
    return sorted(block)


COSMO_QSO_INIT = {
    # Initial/reference values matched exactly to the supplied prior table.
    # t0, H0 and q0 are fixed in the joint MCMC; the remaining entries are sampled.
    "t0": 13.72,
    "H0": 69.1,
    "q0": -0.471,
    "MB": -19.377,
    "delta": 0.2248,
    "beta": 7.68,
    "gamma": 0.579,
    "alpha": 0.672,
}

COSMO_QSO_PRIOR_RANGES = {
    "t0": (11.5, 15.5),
    "H0": (50.0, 90.0),
    "q0": (-1.2, 0.5),
    "MB": (-20.2, -18.6),
    "delta": (0.01, 0.50),
    "beta": (4.0, 15.0),
    "gamma": (0.40, 0.80),
    "alpha": (-1.0, 3.0),
}

COSMO_QSO_SCATTER = {
    "t0": 0.03,
    "H0": 0.08,
    "q0": 0.006,
    "MB": 0.006,
    "delta": 0.002,
    "beta": 0.03,
    "gamma": 0.003,
    "alpha": 0.01,
}

# Select the sampled expansion history before building any parameter arrays.
COSMOLOGY_MODEL = os.environ.get("COSMOEBL_MODEL", "PAge")
if COSMOLOGY_MODEL not in {"PAge", "LCDM"}:
    raise ValueError("COSMOEBL_MODEL must be PAge or LCDM.")
COSMOLOGY_PARAM_NAMES = ["t0", "H0", "q0"] if COSMOLOGY_MODEL == "PAge" else ["H0", "Om0"]
if COSMOLOGY_MODEL == "LCDM":
    from cosmoebl.legacy_compat.lcdm import FlatLCDM, LcdmOpacity
    from cosmoebl.legacy_compat.parameters import load_legacy_priors
    _model_priors = load_legacy_priors(model="LCDM")
    QSO_PARAM_NAMES = list(_model_priors.names[:-10])
    COSMO_QSO_INIT = {name: _model_priors[name].initial for name in QSO_PARAM_NAMES}
    COSMO_QSO_PRIOR_RANGES = {
        name: (_model_priors[name].lower, _model_priors[name].upper) for name in QSO_PARAM_NAMES
    }
    COSMO_QSO_SCATTER = {name: _model_priors[name].walker_scatter for name in QSO_PARAM_NAMES}


def _make_cosmology(parameters):
    if COSMOLOGY_MODEL == "LCDM":
        return FlatLCDM(parameters["H0"], parameters["Om0"])
    return PAge(parameters["t0"], parameters["H0"], parameters["q0"])


_apply_cosmoebl_overrides("background", globals())

RELATION_CONFIGS = {
    "typeI": {
        "label": "Type I Three-Dimensional (a_bar=5)",
        "short": "typeI_a5",
        "uses_qso": True,
        "a_bar": 5.0,
        "alpha_free": True,
        "param_names": QSO_PARAM_NAMES,
        "k": len(QSO_PARAM_NAMES),

        # Arrays are built from dictionaries using QSO_PARAM_NAMES.
        # This avoids mistakes caused by manually counting parameter positions.
        "init": np.array(
            [COSMO_QSO_INIT[name] for name in QSO_PARAM_NAMES],
            dtype=float,
        ),

        "lower": np.array(
            [COSMO_QSO_PRIOR_RANGES[name][0] for name in QSO_PARAM_NAMES],
            dtype=float,
        ),

        "upper": np.array(
            [COSMO_QSO_PRIOR_RANGES[name][1] for name in QSO_PARAM_NAMES],
            dtype=float,
        ),

        # Walker initialization scale around the optimized/best-fit point.
        # This is not the prior width.
        "scatter": np.array(
            [COSMO_QSO_SCATTER[name] for name in QSO_PARAM_NAMES],
            dtype=float,
        ),
    },
}

RUN_ORDER = ["typeI"]
TABLE_COLUMNS = ["Type I Three-Dimensional (a_bar=5)"]


def in_prior_relation(theta: np.ndarray, config: Dict[str, object]) -> bool:
    theta = np.asarray(theta, dtype=float)
    lower = np.asarray(config["lower"], dtype=float)
    upper = np.asarray(config["upper"], dtype=float)
    if theta.shape != lower.shape:
        return False
    if not np.all(np.isfinite(theta)):
        return False
    return bool(np.all(theta > lower) and np.all(theta < upper))


def unpack_theta(theta: np.ndarray, config: Dict[str, object]) -> Dict[str, float]:
    """Return a unified parameter dictionary for 4-, 7-, or 8-parameter models."""
    names = list(config["param_names"])
    out = {name: float(value) for name, value in zip(names, np.asarray(theta, dtype=float))}
    if "delta" not in out:
        out.update({"delta": np.nan, "beta": np.nan, "gamma": np.nan, "alpha": np.nan})
    if "alpha" not in out:
        out["alpha"] = 0.0
    return out


def quasar_model_logfx(
    qso_cache: Dict[str, np.ndarray],
    page: PAge,
    beta: float,
    gamma: float,
    alpha: float,
    config: Dict[str, object],
) -> np.ndarray:
    """
    Eq. (10) in flux form:

        log(F_X) = beta + gamma log(F_UV)
                 + alpha ln(a_bar + z)
                 + (gamma - 1) log(4*pi*d_L^2)

    This Type-I-only script uses a_bar = 5 and treats alpha as a free parameter.

    The flux logs are log10.  The redshift-evolution term uses natural log.
    The luminosity distance is converted from Mpc to cm before building 4*pi*d_L^2.
    """
    z = qso_cache["z"]
    fuv = qso_cache["logF_UV"]

    if np.any(z > page.zmax * 0.995):
        raise ValueError("PAge model does not cover all quasar redshifts.")

    dL_mpc = page.dL(z)
    if np.any(dL_mpc <= 0) or np.any(~np.isfinite(dL_mpc)):
        raise ValueError("Invalid quasar luminosity distance.")

    dL_cm = dL_mpc * MPC_TO_CM
    log_4pi_dL2 = np.log10(4.0 * np.pi * dL_cm**2)

    if bool(config.get("alpha_free", False)):
        a_bar = float(config["a_bar"])
        redshift_term = alpha * np.log(a_bar + z)
    else:
        redshift_term = 0.0

    return beta + gamma * fuv + redshift_term + (gamma - 1.0) * log_4pi_dL2


def log_likelihood_quasar(theta, qso, page: PAge, config: Dict[str, object]) -> tuple[float, Dict[str, float]]:
    """Eq. (11): D'Agostini likelihood for quasar flux relation."""
    p = unpack_theta(theta, config)
    delta, beta, gamma, alpha = p["delta"], p["beta"], p["gamma"], p["alpha"]

    if not np.isfinite([delta, beta, gamma, alpha]).all() or delta <= 0.0 or gamma <= 0.0:
        return -np.inf, {"valid": False}

    qso_cache = qso.attrs.get("qso_cache")
    if qso_cache is None:
        raise RuntimeError("Quasar cache missing. Use load_quasar() first.")

    z = qso_cache["z"]
    fx_obs = qso_cache["logF_X"]
    sigma_fx = qso_cache["sigma_logF_X"]
    sigma_fuv = qso_cache["sigma_logF_UV"]

    if np.any(z > page.zmax * 0.995):
        return -np.inf, {"valid": False}

    try:
        fx_th = quasar_model_logfx(qso_cache, page, beta=beta, gamma=gamma, alpha=alpha, config=config)
    except Exception:
        return -np.inf, {"valid": False}

    residual = fx_obs - fx_th
    var = delta**2 + sigma_fx**2 + gamma**2 * sigma_fuv**2

    if np.any(var <= 0) or np.any(~np.isfinite(var)):
        return -np.inf, {"valid": False}

    chi2_qso = float(np.sum(residual**2 / var))
    lognorm_qso = float(np.sum(np.log(2.0 * np.pi * var)))
    lnL_qso = -0.5 * (chi2_qso + lognorm_qso)

    if not np.isfinite(lnL_qso):
        return -np.inf, {"valid": False}

    return float(lnL_qso), {
        "valid": True,
        "chi2_qso": chi2_qso,
        "lognorm_qso": lognorm_qso,
        "lnL_qso": float(lnL_qso),
        "n_qso": int(len(z)),
        "rms_qso_residual": float(np.sqrt(np.mean(residual**2))),
    }


def log_likelihood_hz_sn(params4, hz, sn) -> tuple[float, Dict[str, float]]:
    """
    H(z)+SNe Ia part:
        lnL_HSN = -0.5 * (chi2_H_other17 + chi2_H_Moresco15 + chi2_SN)
    """
    values = dict(zip([*COSMOLOGY_PARAM_NAMES, "MB"], np.asarray(params4, dtype=float)))
    MB = values["MB"]

    try:
        page = _make_cosmology(values)
    except Exception:
        return -np.inf, {"valid": False}

    if not np.isfinite(page.zmax) or page.zmax <= 0:
        return -np.inf, {"valid": False}

    cache = hz.attrs.get("hz_cache")
    inv_cov = hz.attrs.get("moresco_inv_cov")
    if cache is None or inv_cov is None:
        raise RuntimeError("H(z) cache/covariance missing. Use load_hz() to prepare the H(z) data.")

    if cache["n_other"] != EXPECTED_N_NON_MORESCO or cache["n_moresco"] != EXPECTED_N_MORESCO:
        raise RuntimeError(
            f"H(z) split is wrong: non-Moresco={cache['n_other']}, "
            f"Moresco={cache['n_moresco']}. Expected {EXPECTED_N_NON_MORESCO} and {EXPECTED_N_MORESCO}."
        )

    if np.any(cache["z_all"] > page.zmax * 0.995):
        return -np.inf, {"valid": False}

    H_th_other = page.Hz(cache["z_other"])
    if np.any(H_th_other <= 0) or np.any(~np.isfinite(H_th_other)):
        return -np.inf, {"valid": False}
    residual_other = cache["H_obs_other"] - H_th_other
    chi2_other = float(np.sum((residual_other / cache["sigma_other"]) ** 2))

    H_th_moresco = page.Hz(cache["z_moresco"])
    if np.any(H_th_moresco <= 0) or np.any(~np.isfinite(H_th_moresco)):
        return -np.inf, {"valid": False}
    residual_moresco = cache["H_obs_moresco"] - H_th_moresco
    inv_cov = np.asarray(inv_cov, dtype=float)
    if inv_cov.shape != (EXPECTED_N_MORESCO, EXPECTED_N_MORESCO):
        raise RuntimeError(f"Moresco inverse covariance shape mismatch: {inv_cov.shape}")
    chi2_moresco = float(residual_moresco @ inv_cov @ residual_moresco)

    sn_cache = sn.attrs.get("sn_cache")
    if sn_cache is None or "inv_cov" not in sn_cache:
        raise RuntimeError("SNe cache/covariance missing. Use load_sn() to prepare the SNe data.")

    zHD_sn = sn_cache["zHD"]
    zHEL_sn = sn_cache["zHEL"]
    mb_corr = sn_cache["m_b_corr"]
    inv_cov_sn = np.asarray(sn_cache["inv_cov"], dtype=float)

    if np.any(zHD_sn > page.zmax * 0.995):
        return -np.inf, {"valid": False}

    mu_th = page.mu_pantheon(zHD_sn, zHEL_sn)
    if np.any(~np.isfinite(mu_th)):
        return -np.inf, {"valid": False}

    residual_mu = (mb_corr - MB) - mu_th
    if inv_cov_sn.shape != (len(residual_mu), len(residual_mu)):
        raise RuntimeError(
            f"SNe inverse covariance shape mismatch: {inv_cov_sn.shape}, "
            f"expected {(len(residual_mu), len(residual_mu))}."
        )
    chi2_sn = float(residual_mu @ inv_cov_sn @ residual_mu)

    if not np.isfinite([chi2_other, chi2_moresco, chi2_sn]).all():
        return -np.inf, {"valid": False}

    chi2_h = chi2_other + chi2_moresco
    chi2_hsn = chi2_h + chi2_sn
    lnL_hsn = -0.5 * chi2_hsn

    return float(lnL_hsn), {
        "valid": True,
        "chi2_other17": chi2_other,
        "chi2_moresco15": chi2_moresco,
        "chi2_hz_total32": chi2_h,
        "chi2_sn": chi2_sn,
        "chi2_hz_sn_total": chi2_hsn,
        "lnL_hz_sn": float(lnL_hsn),
        "page_zmax": float(page.zmax),
    }


def log_likelihood_model(theta, hz, sn, qso, config: Dict[str, object]) -> float:
    theta = np.asarray(theta, dtype=float)
    if not in_prior_relation(theta, config):
        return -np.inf

    p = unpack_theta(theta, config)

    lnL_hsn, comp_hsn = log_likelihood_hz_sn([p[name] for name in [*COSMOLOGY_PARAM_NAMES, "MB"]], hz, sn)
    if not np.isfinite(lnL_hsn):
        return -np.inf

    if not bool(config["uses_qso"]):
        return float(lnL_hsn)

    try:
        page = _make_cosmology(p)
    except Exception:
        return -np.inf

    lnL_qso, comp_qso = log_likelihood_quasar(theta, qso, page, config)
    if not np.isfinite(lnL_qso):
        return -np.inf

    lnL_total = lnL_hsn + lnL_qso
    return float(lnL_total) if np.isfinite(lnL_total) else -np.inf


def log_likelihood_components_model(theta, hz, sn, qso, config: Dict[str, object]) -> Dict[str, float]:
    theta = np.asarray(theta, dtype=float)
    if not in_prior_relation(theta, config):
        return {"valid": False}
    p = unpack_theta(theta, config)

    lnL_hsn, comp_hsn = log_likelihood_hz_sn([p[name] for name in [*COSMOLOGY_PARAM_NAMES, "MB"]], hz, sn)
    if not np.isfinite(lnL_hsn):
        return {"valid": False}

    out = dict(comp_hsn)
    out["valid"] = True
    out["lnL_total"] = float(lnL_hsn)
    out["minus2lnL_total"] = float(-2.0 * lnL_hsn)

    if bool(config["uses_qso"]):
        try:
            page = _make_cosmology(p)
        except Exception:
            return {"valid": False}
        lnL_qso, comp_qso = log_likelihood_quasar(theta, qso, page, config)
        if not np.isfinite(lnL_qso):
            return {"valid": False}
        out.update(comp_qso)
        out["lnL_total"] = float(lnL_hsn + lnL_qso)
        out["minus2lnL_total"] = float(-2.0 * (lnL_hsn + lnL_qso))
        out["chi2_hz_sn_plus_qso_residual_only"] = float(comp_hsn["chi2_hz_sn_total"] + comp_qso["chi2_qso"])
    else:
        out.update({"chi2_qso": np.nan, "lognorm_qso": np.nan, "lnL_qso": np.nan, "n_qso": 0, "rms_qso_residual": np.nan})
        out["chi2_hz_sn_plus_qso_residual_only"] = float(comp_hsn["chi2_hz_sn_total"])

    return out


def neg_log_likelihood_model(theta, hz, sn, qso, config):
    lnL = log_likelihood_model(theta, hz, sn, qso, config)
    return -lnL if np.isfinite(lnL) else 1e30


# ============================================================
# 8. MCMC
# ============================================================

_HZ_WORKER = None
_SN_WORKER = None
_QSO_WORKER = None
_RELATION_WORKER = None


def _init_mcmc_worker(hz, sn, qso, relation_key):
    global _HZ_WORKER, _SN_WORKER, _QSO_WORKER, _RELATION_WORKER
    _HZ_WORKER = hz
    _SN_WORKER = sn
    _QSO_WORKER = qso
    _RELATION_WORKER = relation_key


def _log_likelihood_worker(theta):
    return log_likelihood_model(theta, _HZ_WORKER, _SN_WORKER, _QSO_WORKER, RELATION_CONFIGS[_RELATION_WORKER])


def make_initial_positions(best, nwalkers, ndim, rng, config: Dict[str, object]):
    """用拒绝采样生成位于先验内部的初始 walker。"""
    scatter = np.asarray(config["scatter"], dtype=float)
    pos = np.empty((nwalkers, ndim), dtype=float)
    for i in range(nwalkers):
        for _ in range(10000):
            p = np.asarray(best, dtype=float) + scatter * rng.normal(size=ndim)
            if in_prior_relation(p, config):
                pos[i] = p
                break
        else:
            raise RuntimeError("Failed to initialize MCMC walkers inside prior bounds.")
    return pos


def run_mcmc_for_relation(relation_key: str, hz, sn, qso, nsteps=1000, burn=300, nwalkers=48, nprocesses=1):
    config = RELATION_CONFIGS[relation_key]
    names = list(config["param_names"])
    ndim = len(names)
    if nwalkers < 2 * ndim:
        raise ValueError(f"nwalkers must be at least {2 * ndim} for ndim={ndim}.")
    if burn >= nsteps:
        raise ValueError("burn must be smaller than nsteps.")

    init = np.asarray(config["init"], dtype=float)
    label = str(config["label"])

    print("\n" + "=" * 72)
    print(f"Running fit: {label}")
    print("=" * 72)
    print("Finding best-fit point...")

    result = minimize(
        neg_log_likelihood_model,
        init,
        args=(hz, sn, qso, config),
        bounds=list(zip(np.asarray(config["lower"], dtype=float), np.asarray(config["upper"], dtype=float))),
        method="L-BFGS-B",
        options={"maxiter": 900, "ftol": 1e-8},
    )
    if not result.success:
        print(f"Warning: optimizer did not fully converge: {result.message}")

    best = np.asarray(result.x, dtype=float)
    lnL_optimizer = float(-result.fun)
    best_components = log_likelihood_components_model(best, hz, sn, qso, config)

    print("\nBest-fit from optimizer:")
    for name, value in zip(names, best):
        print(f"{name:>5s} = {value:.6f}")
    if not bool(config["alpha_free"]) and bool(config["uses_qso"]):
        print("alpha = 0.000000 (fixed)")
    print(f"lnL_optimizer = {lnL_optimizer:.6f}")
    if best_components.get("valid"):
        print(
            "Best-fit likelihood components: "
            f"Hz32={best_components['chi2_hz_total32']:.3f}, "
            f"SN={best_components['chi2_sn']:.3f}, "
            f"QSO_chi2_residual={best_components.get('chi2_qso', np.nan):.3f}, "
            f"lnL_Q={best_components.get('lnL_qso', np.nan):.3f}, "
            f"lnL_total={best_components['lnL_total']:.3f}"
        )

    print("\nRunning MCMC...")
    rng = np.random.default_rng(RANDOM_SEED + 37 * RUN_ORDER.index(relation_key))
    pos = make_initial_positions(best, nwalkers, ndim, rng, config)

    nprocesses = int(nprocesses)
    if nprocesses > 1:
        available = cpu_count() or 1
        nprocesses = min(nprocesses, available, nwalkers)
        print(f"Using multiprocessing for MCMC: nprocesses={nprocesses}")
        with Pool(processes=nprocesses, initializer=_init_mcmc_worker, initargs=(hz, sn, qso, relation_key)) as pool:
            sampler = emcee.EnsembleSampler(nwalkers, ndim, _log_likelihood_worker, pool=pool)
            _run_emcee_with_progress(sampler, pos, nsteps, "Cosmology MCMC")
    else:
        print("Using serial MCMC: nprocesses=1")
        sampler = emcee.EnsembleSampler(nwalkers, ndim, log_likelihood_model, args=(hz, sn, qso, config))
        _run_emcee_with_progress(sampler, pos, nsteps, "Cosmology MCMC")

    chain = sampler.get_chain()
    samples = sampler.get_chain(discard=burn, flat=True)
    log_prob_samples = sampler.get_log_prob(discard=burn, flat=True)

    med = np.median(samples, axis=0)
    p16 = np.percentile(samples, 16, axis=0)
    p84 = np.percentile(samples, 84, axis=0)
    err_low = med - p16
    err_high = p84 - med

    lnL_chain = float(np.max(log_prob_samples))
    if lnL_optimizer >= lnL_chain:
        lnL_max = lnL_optimizer
        theta_at_lnLmax = best
        lnL_source = "optimizer"
    else:
        imax = int(np.argmax(log_prob_samples))
        lnL_max = lnL_chain
        theta_at_lnLmax = samples[imax]
        lnL_source = "chain"

    n_data = int(len(hz) + len(sn) + (len(qso) if bool(config["uses_qso"]) else 0))
    k = int(config["k"])
    aic = float(2.0 * k - 2.0 * lnL_max)
    bic = float(k * np.log(n_data) - 2.0 * lnL_max)

    try:
        tau = sampler.get_autocorr_time(tol=0)
        print("Autocorrelation time:", tau)
    except Exception as exc:
        tau = None
        print(f"Autocorrelation time unavailable: {type(exc).__name__}")

    print("\nFinal MCMC results:")
    for i, name in enumerate(names):
        print(f"{name:>5s} = {med[i]:.6f} +{err_high[i]:.6f} -{err_low[i]:.6f}")
    if not bool(config["alpha_free"]) and bool(config["uses_qso"]):
        print("alpha = 0.000000 (fixed)")
    print(f"lnL_max = {lnL_max:.6f} ({lnL_source})")
    print(f"-2 ln Lmax = {-2.0 * lnL_max:.6f}")
    print(f"AIC = {aic:.6f}")
    print(f"BIC = {bic:.6f}")
    print(f"Mean acceptance fraction: {np.mean(sampler.acceptance_fraction):.3f}")

    return {
        "relation_key": relation_key,
        "config": config,
        "samples": samples,
        "chain": chain,
        "best_optimizer": best,
        "theta_at_lnLmax": theta_at_lnLmax,
        "log_prob_samples": log_prob_samples,
        "acceptance_fraction": sampler.acceptance_fraction,
        "autocorr_time": tau,
        "median": med,
        "err_low": err_low,
        "err_high": err_high,
        "p16": p16,
        "p84": p84,
        "lnL_optimizer": lnL_optimizer,
        "lnL_chain_max": lnL_chain,
        "lnL_max": lnL_max,
        "lnL_source": lnL_source,
        "minus2lnLmax": float(-2.0 * lnL_max),
        "AIC": aic,
        "BIC": bic,
        "k": k,
        "n_data": n_data,
        "components_at_lnLmax": log_likelihood_components_model(theta_at_lnLmax, hz, sn, qso, config),
    }


# ============================================================
# 9. Output helpers and plots
# ============================================================

def save_or_show(filename: str):
    os.makedirs(os.path.dirname(filename) or ".", exist_ok=True)
    plt.savefig(filename, dpi=300, bbox_inches="tight")
    if SHOW_PLOTS:
        plt.show()
    else:
        plt.close()
    print(f"Saved: {filename}")


def format_param(med: float, em: float, ep: float, ndigits: int = 3) -> str:
    if not np.isfinite(med):
        return "..."
    return f"{med:.{ndigits}f} +{ep:.{ndigits}f} -{em:.{ndigits}f}"


def relation_param_value(result: Dict[str, object], param: str):
    names = list(result["config"]["param_names"])
    if param not in names:
        return np.nan, np.nan, np.nan
    i = names.index(param)
    return float(result["median"][i]), float(result["err_low"][i]), float(result["err_high"][i])


def make_table2_excel(results: Dict[str, Dict[str, object]], outdir="figures_typeI_a5_only") -> str:
    """Create a Type-I-only XLSX summary with formatted and numerical sheets."""
    os.makedirs(outdir, exist_ok=True)
    res = results["typeI"]
    config = res["config"]

    row_labels = [*QSO_PARAM_NAMES, "-2 ln Lmax", "AIC", "BIC"]
    table = pd.DataFrame(index=row_labels, columns=TABLE_COLUMNS, dtype=object)
    col = TABLE_COLUMNS[0]
    digits = {"Om0": 4, "t0": 3, "H0": 3, "q0": 4, "MB": 4, "delta": 4, "beta": 3, "gamma": 4, "alpha": 4}

    for p in QSO_PARAM_NAMES:
        med, em, ep = relation_param_value(res, p)
        table.loc[p, col] = format_param(med, em, ep, digits[p]) if np.isfinite(med) else "..."
    table.loc["-2 ln Lmax", col] = f"{res['minus2lnLmax']:.3f}"
    table.loc["AIC", col] = f"{res['AIC']:.3f}"
    table.loc["BIC", col] = f"{res['BIC']:.3f}"

    numeric_rows = []
    for p in QSO_PARAM_NAMES:
        med, em, ep = relation_param_value(res, p)
        numeric_rows.append({
            "relation_key": "typeI",
            "relation_label": config["label"],
            "parameter": p,
            "median": med,
            "err_minus": em,
            "err_plus": ep,
            "fixed_or_missing": not np.isfinite(med),
        })
    numeric = pd.DataFrame(numeric_rows)

    model_df = pd.DataFrame([{
        "relation_key": "typeI",
        "relation_label": config["label"],
        "uses_quasar": bool(config["uses_qso"]),
        "a_bar": config["a_bar"],
        "alpha_free": bool(config["alpha_free"]),
        "k": int(res["k"]),
        "N_data": int(res["n_data"]),
        "lnL_max": float(res["lnL_max"]),
        "minus2_lnLmax": float(res["minus2lnLmax"]),
        "AIC": float(res["AIC"]),
        "BIC": float(res["BIC"]),
        "lnL_source": res["lnL_source"],
    }])

    comp = res.get("components_at_lnLmax", {})
    comp_row = {"relation_key": "typeI", "relation_label": config["label"]}
    for k, v in comp.items():
        if isinstance(v, (int, float, np.floating, np.integer, bool)):
            comp_row[k] = v
    components_df = pd.DataFrame([comp_row])

    xlsx_path = os.path.join(outdir, "TypeI_a5_summary.xlsx")
    with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
        table.reset_index(names="Parameter").to_excel(writer, sheet_name="TypeI_a5", index=False)
        model_df.to_excel(writer, sheet_name="Model_summary", index=False)
        numeric.to_excel(writer, sheet_name="Parameter_numeric", index=False)
        components_df.to_excel(writer, sheet_name="Likelihood_components", index=False)
        pd.DataFrame({
            "item": ["Type I", "Note"],
            "definition": [
                "Eq. (10), a_bar=5, alpha free",
                "This Type-I-only version runs and reports only the typeI_a5 model.",
            ],
        }).to_excel(writer, sheet_name="Notes", index=False)

    try:
        from openpyxl import load_workbook
        from openpyxl.styles import Font, Alignment, PatternFill
        wb = load_workbook(xlsx_path)
        for ws in wb.worksheets:
            for cell in ws[1]:
                cell.font = Font(bold=True)
                cell.fill = PatternFill("solid", fgColor="D9EAF7")
                cell.alignment = Alignment(horizontal="center")
            for col_cells in ws.columns:
                max_len = max(len(str(c.value)) if c.value is not None else 0 for c in col_cells)
                ws.column_dimensions[col_cells[0].column_letter].width = min(max(max_len + 2, 12), 42)
        wb.save(xlsx_path)
    except Exception:
        pass

    print(f"Saved Type-I-only XLSX: {xlsx_path}")
    return xlsx_path

def plot_corner_basic(samples: np.ndarray, names: list[str], filename: str, title: str, max_points: int = 6000):
    rng = np.random.default_rng(2468)
    samples = np.asarray(samples, dtype=float)
    if len(samples) > max_points:
        idx = rng.choice(len(samples), size=max_points, replace=False)
        samples_plot = samples[idx]
    else:
        samples_plot = samples

    n = len(names)
    fig, axes = plt.subplots(n, n, figsize=(1.65 * n + 2.0, 1.65 * n + 2.0))
    if n == 1:
        axes = np.array([[axes]])

    for i in range(n):
        for j in range(n):
            ax = axes[i, j]
            if i < j:
                ax.axis("off")
                continue
            x = samples_plot[:, j]
            if i == j:
                ax.hist(x, bins=35, density=True, alpha=0.75)
                ax.axvline(np.median(samples[:, j]), linestyle="--", linewidth=1.0)
            else:
                y = samples_plot[:, i]
                ax.scatter(x, y, s=1.5, alpha=0.12, rasterized=True)
            if i == n - 1:
                ax.set_xlabel(names[j], fontsize=9)
            else:
                ax.set_xticklabels([])
            if j == 0 and i > 0:
                ax.set_ylabel(names[i], fontsize=9)
            else:
                ax.set_yticklabels([])
            ax.tick_params(axis="both", labelsize=7)
    fig.suptitle(title, fontsize=13)
    fig.tight_layout()
    fig.savefig(filename, dpi=300, bbox_inches="tight")
    if SHOW_PLOTS:
        plt.show()
    else:
        plt.close()
    print(f"Saved: {filename}")


def plot_relation_outputs(result: Dict[str, object], hz, sn, qso, outdir: str, n_band=160):
    os.makedirs(outdir, exist_ok=True)
    config = result["config"]
    names = list(config["param_names"])
    samples = result["samples"]
    chain = result["chain"]
    med = np.asarray(result["median"], dtype=float)
    p = unpack_theta(med, config)
    page_med = _make_cosmology(p)

    pd.DataFrame(samples, columns=names).to_csv(os.path.join(outdir, "mcmc_samples.csv"), index=False)
    np.save(os.path.join(outdir, "mcmc_chain.npy"), chain)
    np.save(os.path.join(outdir, "mcmc_samples.npy"), samples)
    np.save(os.path.join(outdir, "mcmc_log_prob.npy"), result["log_prob_samples"])

    summary = {
        "relation_key": result["relation_key"],
        "relation_label": config["label"],
        "uses_quasar": bool(config["uses_qso"]),
        "a_bar": config["a_bar"],
        "alpha_free": bool(config["alpha_free"]),
        "param_names": names,
        "median_params": {name: float(value) for name, value in zip(names, med)},
        "err_low": {name: float(value) for name, value in zip(names, result["err_low"])},
        "err_high": {name: float(value) for name, value in zip(names, result["err_high"])},
        "lnL_max": float(result["lnL_max"]),
        "minus2lnLmax": float(result["minus2lnLmax"]),
        "AIC": float(result["AIC"]),
        "BIC": float(result["BIC"]),
        "k": int(result["k"]),
        "n_data": int(result["n_data"]),
        "components_at_lnLmax": result.get("components_at_lnLmax", {}),
        "random_seed": int(RANDOM_SEED),
        "nprocesses": int(NPROCESSES),
    }
    with open(os.path.join(outdir, "run_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    rng = np.random.default_rng(5678)
    band_samples = samples[rng.choice(len(samples), size=min(n_band, len(samples)), replace=False)]

    # H(z) fit
    #z_h_max = min(hz["z"].max() * 1.1, page_med.zmax * 0.995)
    #z_h_grid = np.linspace(0.0, z_h_max, 300)
    z_h_grid = np.linspace(0.0, 7.5, 300)
    H_med = page_med.Hz(z_h_grid)
    H_curves = []
    for s in band_samples:
        sp = unpack_theta(s, config)
        try:
            page = _make_cosmology(sp)
            H_curves.append(page.Hz(z_h_grid))
        except Exception:
            continue
    H_curves = np.asarray(H_curves)
    hz_m = hz[hz["is_moresco"]]
    hz_o = hz[~hz["is_moresco"]]

    plt.figure(figsize=(8, 5))
    plt.errorbar(hz_o["z"], hz_o["H_obs"], yerr=hz_o["sigma_H"], fmt="o", markersize=4, capsize=2, label="Non-Moresco 17: stat only")
    plt.errorbar(hz_m["z"], hz_m["H_obs"], yerr=hz_m["sigma_H"], fmt="s", markersize=4, capsize=2, label="Moresco 15: covariance")
    plt.plot(z_h_grid, H_med, linewidth=2, label=f"{COSMOLOGY_MODEL} median fit")
    if H_curves.size > 0:
        # Draw the wider 2-sigma credible band first, then the narrower 1-sigma band on top.
        H_p16, H_p84 = np.percentile(H_curves, [16, 84], axis=0)
        H_p025, H_p975 = np.percentile(H_curves, [2.5, 97.5], axis=0)
        plt.fill_between(z_h_grid, H_p025, H_p975, alpha=0.13, label=r"$2\sigma$ MCMC band")
        plt.fill_between(z_h_grid, H_p16, H_p84, alpha=0.25, label=r"$1\sigma$ MCMC band")
    plt.xlabel("Redshift z")
    plt.ylabel(r"$H(z)$  [km s$^{-1}$ Mpc$^{-1}$]")
    plt.title(f"H(z) fit: {config['label']}")
    plt.legend()
    plt.tight_layout()
    plt.xlim(0, 7.5)
    save_or_show(os.path.join(outdir, "01_Hz_fit.png"))

    # SNe Hubble diagram
    z_sn = sn["zHD"].values
    zhel_sn = sn["zHEL"].values
    mu_obs = sn["m_b_corr"].values - p["MB"]
    sigma_mu = sn["m_b_err"].values
    z_sn_min_plot = 4.0e-3
    z_sn_max = min(z_sn.max() * 1.05, page_med.zmax * 0.995)
    z_sn_grid = np.linspace(z_sn_min_plot, z_sn_max, 500)
    mu_med = page_med.mu(z_sn_grid)
    mu_curves = []
    for s in band_samples:
        sp = unpack_theta(s, config)
        try:
            page = _make_cosmology(sp)
            mu_curves.append(page.mu(z_sn_grid))
        except Exception:
            continue
    mu_curves = np.asarray(mu_curves)

    plt.figure(figsize=(8, 5))
    plt.errorbar(z_sn, mu_obs, yerr=sigma_mu, fmt=".", markersize=3, alpha=0.35, label="Pantheon+SH0ES SNe")
    plt.plot(z_sn_grid, mu_med, linewidth=2, label=f"{COSMOLOGY_MODEL} median fit")
    if mu_curves.size > 0:
        # Draw the wider 2-sigma credible band first, then the narrower 1-sigma band on top.
        mu_p16, mu_p84 = np.percentile(mu_curves, [16, 84], axis=0)
        mu_p025, mu_p975 = np.percentile(mu_curves, [2.5, 97.5], axis=0)
        plt.fill_between(z_sn_grid, mu_p025, mu_p975, alpha=0.13, label=r"$2\sigma$ MCMC band")
        plt.fill_between(z_sn_grid, mu_p16, mu_p84, alpha=0.25, label=r"$1\sigma$ MCMC band")
    plt.xscale("log")
    plt.xlim(left=z_sn_min_plot)
    plt.xlabel("Redshift z")
    plt.ylabel(r"Distance modulus $\mu$")
    plt.title(f"SNe Ia fit: {config['label']}")
    plt.legend()
    plt.tight_layout()
    save_or_show(os.path.join(outdir, "02_SN_mu_fit.png"))

    # SNe residuals
    mu_th_data = page_med.mu_pantheon(z_sn, zhel_sn)
    sn_mu_residual = mu_obs - mu_th_data
    plt.figure(figsize=(8, 4))
    plt.errorbar(z_sn, sn_mu_residual, yerr=sigma_mu, fmt=".", markersize=3, alpha=0.35)
    plt.axhline(0.0, linestyle="--", linewidth=1)
    plt.xscale("log")
    plt.xlabel("Redshift z")
    plt.ylabel(r"$\mu_{\rm obs} - \mu_{\rm th}$")
    plt.title(f"SNe Ia residuals: {config['label']}")
    plt.tight_layout()
    save_or_show(os.path.join(outdir, "03_SN_mu_residuals.png"))

    if bool(config["uses_qso"]):
        qso_cache = qso.attrs["qso_cache"]
        fx_obs = qso_cache["logF_X"]
        fx_th = quasar_model_logfx(qso_cache, page_med, p["beta"], p["gamma"], p["alpha"], config)
        qso_residual = fx_obs - fx_th
        qso_sigma_eff = np.sqrt(p["delta"]**2 + qso_cache["sigma_logF_X"]**2 + p["gamma"]**2 * qso_cache["sigma_logF_UV"]**2)

        lo = float(min(np.percentile(fx_obs, 0.5), np.percentile(fx_th, 0.5)))
        hi = float(max(np.percentile(fx_obs, 99.5), np.percentile(fx_th, 99.5)))
        plt.figure(figsize=(6, 6))
        plt.scatter(fx_th, fx_obs, s=5, alpha=0.25)
        plt.plot([lo, hi], [lo, hi], linestyle="--", linewidth=1.5)
        plt.xlabel(r"Predicted $\log F_X$")
        plt.ylabel(r"Observed $\log F_X$")
        plt.title(f"Quasar flux relation: {config['label']}")
        plt.tight_layout()
        save_or_show(os.path.join(outdir, "04_quasar_logFX_pred_vs_obs.png"))

        plt.figure(figsize=(8, 4.5))
        plt.errorbar(qso_cache["z"], qso_residual, yerr=qso_sigma_eff, fmt=".", markersize=3, alpha=0.25)
        plt.axhline(0.0, linestyle="--", linewidth=1)
        plt.xscale("log")
        plt.xlabel("Redshift z")
        plt.ylabel(r"$\log F_{X,\rm obs} - \log F_{X,\rm th}$")
        plt.title(f"Quasar residuals: {config['label']}")
        plt.tight_layout()
        save_or_show(os.path.join(outdir, "05_quasar_residuals_vs_z.png"))

        # --------------------------------------------------------
        # 06. Observed quasar flux relation with the fitted Eq. (10)
        # --------------------------------------------------------
        # Eq. (10) is not a single straight line in the observed
        # logF_UV-logF_X plane, because the predicted logF_X also
        # depends on redshift through ln(a_bar+z) and d_L(z).  We
        # therefore show the observed fluxes, the model-predicted
        # points at the observed quasar redshifts, and several fitted
        # Eq. (10) curves evaluated at representative redshifts.
        logFUV = qso_cache["logF_UV"]
        z_qso = qso_cache["z"]
        z_color = np.log10(1.0 + z_qso)

        x_grid = np.linspace(
            float(np.percentile(logFUV, 1.0)),
            float(np.percentile(logFUV, 99.0)),
            240,
        )

        # Representative redshifts for overplotting Eq. (10) as curves.
        # Quantiles keep the curves inside the actual quasar redshift range.
        z_representative = np.unique(
            np.round(np.percentile(z_qso, [5, 25, 50, 75, 95]), 2)
        )

        cmap_qso = plt.cm.viridis
        norm_qso = plt.Normalize(vmin=float(np.min(z_color)), vmax=float(np.max(z_color)))

        plt.figure(figsize=(8.2, 5.7))

        sc = plt.scatter(
            logFUV,
            fx_obs,
            c=z_color,
            cmap=cmap_qso,
            norm=norm_qso,
            s=7,
            alpha=0.42,
            edgecolors="none",
            label="Observed quasars",
        )

        # Predicted points from the fitted Eq. (10) at each object's own z.
        plt.scatter(
            logFUV,
            fx_th,
            s=6,
            facecolors="none",
            edgecolors="black",
            linewidths=0.25,
            alpha=0.28,
            label="Eq. (10) prediction at observed z",
        )

        # Fitted Eq. (10) curves at representative redshifts.
        for iz, z_rep in enumerate(z_representative):
            fake_cache = {
                "z": np.full_like(x_grid, float(z_rep), dtype=float),
                "logF_UV": x_grid,
            }
            try:
                y_model = quasar_model_logfx(
                    fake_cache,
                    page_med,
                    beta=p["beta"],
                    gamma=p["gamma"],
                    alpha=p["alpha"],
                    config=config,
                )
            except Exception:
                continue

            color = cmap_qso(norm_qso(np.log10(1.0 + float(z_rep))))
            plt.plot(
                x_grid,
                y_model,
                color=color,
                lw=2.0,
                alpha=0.95,
                label="Fitted Eq. (10) curves" if iz == 0 else None,
            )

            # Label the curve near the high-F_UV end. Keep this light to avoid clutter.
            plt.text(
                x_grid[-1],
                y_model[-1],
                rf"$z={z_rep:.2g}$",
                fontsize=7,
                color=color,
                ha="left",
                va="center",
                clip_on=True,
            )

        plt.xlabel(r"Observed $\log F_{\rm UV}$")
        plt.ylabel(r"Observed / fitted $\log F_X$")
        plt.title(f"Quasar flux relation with fitted Eq. (10): {config['label']}")
        cb = plt.colorbar(sc)
        cb.set_label(r"$\log_{10}(1+z)$")
        plt.legend(fontsize=8, frameon=True, loc="best")
        plt.tight_layout()
        save_or_show(os.path.join(outdir, "06_quasar_observed_flux_relation.png"))

    # Trace plot
    fig, axes = plt.subplots(len(names), 1, figsize=(10, max(6, 1.4 * len(names))), sharex=True)
    if len(names) == 1:
        axes = [axes]
    for i, name in enumerate(names):
        axes[i].plot(chain[:, :, i], linewidth=0.35, alpha=0.35)
        axes[i].set_ylabel(name)
    axes[-1].set_xlabel("Step")
    fig.suptitle(f"MCMC trace: {config['label']}")
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "07_MCMC_trace.png"), dpi=300, bbox_inches="tight")
    if SHOW_PLOTS:
        plt.show()
    else:
        plt.close()
    print(f"Saved: {os.path.join(outdir, '07_MCMC_trace.png')}")

    # Posterior histograms
    ncols = 4 if len(names) >= 4 else len(names)
    nrows = int(np.ceil(len(names) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.5 * ncols, 3.0 * nrows))
    axes = np.asarray(axes).ravel()
    for i, name in enumerate(names):
        axes[i].hist(samples[:, i], bins=40, density=True, alpha=0.75)
        axes[i].axvline(med[i], linestyle="--", linewidth=1)
        axes[i].set_xlabel(name)
        axes[i].set_ylabel("Posterior density")
    for j in range(len(names), len(axes)):
        axes[j].axis("off")
    fig.suptitle(f"Posterior distributions: {config['label']}")
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "08_parameter_posteriors.png"), dpi=300, bbox_inches="tight")
    if SHOW_PLOTS:
        plt.show()
    else:
        plt.close()
    print(f"Saved: {os.path.join(outdir, '08_parameter_posteriors.png')}")

    plot_corner_basic(samples, names, os.path.join(outdir, "09_corner_plot.png"), title=f"Corner plot: {config['label']}")
    print("All figures and tables saved in:", outdir)


# ============================================================
# 10. Main program
# ============================================================

def parse_run_mode():
    """
    Command line modes:
        python page_typeI_a5_only.py fast
        python page_typeI_a5_only.py standard
        python page_typeI_a5_only.py precise
    """
    import sys
    mode = sys.argv[1].strip().lower() if len(sys.argv) > 1 else "standard"
    if mode == "fast":
        return mode, 100, 50, 32
    if mode == "precise":
        return mode, 5000, 1500, 64
    return "standard", 2000, 600, 48




# ============================================================
# 11. Joint PAge + SED analysis
# ============================================================
# This section combines the Type-I PAge likelihood above with the SSC SED
# likelihood.  The key coupling is that the same PAge(t0,H0,q0) object used
# in H(z), SNe, and quasar likelihoods is passed to agnpy Blob as
# cosmology=page.  Therefore agnpy calls page.luminosity_distance(z), and the
# SED flux is computed with the PAge luminosity distance at the source redshift.

import astropy.units as u
from pathlib import Path
from matplotlib.widgets import Slider, Button

try:
    from agnpy.spectra import BrokenPowerLaw
    from agnpy.emission_regions import Blob
    from agnpy.synchrotron import Synchrotron
    from agnpy.compton import SynchrotronSelfCompton as SSCEmission
    from agnpy.utils.plot import load_mpl_rc, sed_y_label
except Exception as exc:
    raise ImportError("This joint script requires agnpy for the SSC SED part.") from exc

try:
    load_mpl_rc()
except Exception:
    pass

# Add an Astropy-like luminosity_distance method to the PAge class defined above.
# dL(z) from PAge is already in Mpc, exactly as used by H(z)+SNe+quasar code.
def _page_luminosity_distance(self, z):
    return np.asarray(self.dL(z), dtype=float) * u.Mpc

PAge.luminosity_distance = _page_luminosity_distance

# ----------------------- Single-source user controls -----------------------
# This file is intentionally locked to one source. Environment variables may
# change only the location of its SED CSV, not the source identity or redshift.
SINGLE_SOURCE_ONLY = True
SOURCE_NAME = "FL16Y J0159.5+1046"
REDSHIFT = 1.6772
SOURCE_CLASS = os.environ.get("SSC_SOURCE_CLASS", "BL Lac")

_SINGLE_SOURCE_SED_FILENAME = f"{SOURCE_NAME}_fit_data.csv"
_explicit_sed_path = os.environ.get("SSC_SED_PATH", "").strip()
_single_source_root = Path(
    os.environ.get(
        "SED_DATA_ROOT",
        "/home/lthpc/idea_xiang/fangan2/High_z_sed_data",
    )
).expanduser()
_single_source_candidates = [
    Path.cwd() / _SINGLE_SOURCE_SED_FILENAME,
    Path.cwd() / SOURCE_NAME / _SINGLE_SOURCE_SED_FILENAME,
    _single_source_root / SOURCE_NAME / _SINGLE_SOURCE_SED_FILENAME,
    Path(__file__).resolve().parent / _SINGLE_SOURCE_SED_FILENAME,
    Path(__file__).resolve().parent / SOURCE_NAME / _SINGLE_SOURCE_SED_FILENAME,
    Path("/home/lthpc/idea_xiang/fangan1/High_z_sed_data")
    / SOURCE_NAME
    / _SINGLE_SOURCE_SED_FILENAME,
]
if _explicit_sed_path:
    sed_path = str(Path(_explicit_sed_path).expanduser())
else:
    sed_path = str(
        next(
            (candidate for candidate in _single_source_candidates if candidate.exists()),
            _single_source_candidates[0],
        )
    )

# ----------------------- Synchrotron self-absorption -----------------------
# Enable homogeneous one-zone synchrotron self-absorption in agnpy.  The same
# switch is passed both to Synchrotron and SynchrotronSelfCompton, so SSA affects
# the directly observed synchrotron component and the synchrotron target-photon
# field used in the SSC calculation.  Set USE_SYNCHROTRON_SELF_ABSORPTION=0 only
# for a controlled optically-thin comparison run.
USE_SYNCHROTRON_SELF_ABSORPTION = os.environ.get(
    "USE_SYNCHROTRON_SELF_ABSORPTION", "1"
).strip().lower() not in {"0", "false", "no"}

# ----------------------- Direct exact S21 EBL controls -----------------------
# No PAge interpolation grid and no .npz emulator are used in this version.
# Every unique PAge sample evaluates:
#   S21 j_nu -> equation-(9) PAge rescaling -> evolving EBL -> tau_gamma_gamma.
USE_EBL_ATTENUATION = True
EBL_TAU_SCALE = 1.0

# Quick mode is intended only for checking that the complete direct-EBL pipeline runs.
# Set QUICK_TEST=0 for a real science run.  Environment control is required by
# source-isolated batch workers.
QUICK_TEST = os.environ.get("QUICK_TEST", "1").strip().lower() not in {"0", "false", "no"}

# Direct exact EBL numerical profiles.  These are integration settings, not
# interpolation-grid settings.
EXACT_EBL_PROFILES = {
    "quick": {
        "redshift_step": 0.08,
        "ebl_integration": 140,
        "n_mu": 12,
    },
    "standard": {
        "redshift_step": 0.04,
        "ebl_integration": 300,
        "n_mu": 16,
    },
    "science": {
        "redshift_step": 0.02,
        "ebl_integration": 600,
        "n_mu": 24,
    },
}

# Default behavior:
#   QUICK_TEST=True  -> quick exact integration
#   QUICK_TEST=False -> science exact integration
# This still runs the full j_nu -> EBL -> tau chain; only the numerical resolution changes.
EXACT_EBL_PROFILE = os.environ.get("EXACT_EBL_PROFILE", "quick" if QUICK_TEST else "science")
if EXACT_EBL_PROFILE not in EXACT_EBL_PROFILES:
    raise ValueError(
        f"Unknown EXACT_EBL_PROFILE={EXACT_EBL_PROFILE!r}; "
        f"choose from {list(EXACT_EBL_PROFILES)}."
    )
EXACT_EBL_SETTINGS = EXACT_EBL_PROFILES[EXACT_EBL_PROFILE]

# Which implementation evaluates the exact S21 chain.  Both integrate the same
# equations on the same grid and agree to 8e-9 relative, which
# tests/test_legacy_opacity_engine.py checks; they differ in how the S21
# uncertainty is propagated.  "legacy" recomputes each of the 15 wavelength-
# coherent responses as its own line-of-sight integral, so the uncertainty
# costs about 16 times the central curve.  "packaged" stacks the central field
# and all 15 responses and runs them through once, which costs about 1.35
# times the central curve -- 50 s to 1.0 s per call on the quick grid.
EXACT_EBL_ENGINE = os.environ.get("EXACT_EBL_ENGINE", "packaged").strip().lower()
if EXACT_EBL_ENGINE not in {"legacy", "packaged"}:
    raise ValueError(
        f"Unknown EXACT_EBL_ENGINE={EXACT_EBL_ENGINE!r}; choose 'legacy' or 'packaged'."
    )


def _packaged_page_density(t0: float, H0: float, q0: float, source_redshift: float):
    """A rescaled S21 luminosity density for one PAge point.

    Building it costs 1.8 ms against a 1 s integral, so it is built per call
    rather than cached: the MCMC visits a new cosmology every time anyway.
    """
    from cosmoebl.cosmology import PageCosmology
    from cosmoebl.ebl import rescale_to_cosmology

    return rescale_to_cosmology(
        PageCosmology(
            t0_gyr=float(t0),
            h0=float(H0),
            q0=float(q0),
            z_max=max(10.0, float(source_redshift)),
        )
    )



# Below this observed gamma-ray energy, EBL pair-production attenuation is
# negligible.  Those points are assigned tau=0 exactly; no interpolation is used.
EXACT_EBL_MIN_ENERGY_TEV = 1.0e-3

# Exact-value memoization only.  The key contains the exact PAge floats and the
# complete energy tuple.  It does not round parameters and does not interpolate.
# It only avoids recomputing an identical request made repeatedly by plotting or diagnostics.
EXACT_EBL_CACHE_SIZE = 16

# Propagate the quoted S21 j_nu observational uncertainties into tau and
# then into the SED likelihood variance.  The exact engine constructs 15
# independent wavelength-coherent redshift-bin response curves from
# J_ERROR_DATA.  Because the EBL and tau integrals are linear in j_nu,
# sigma_tau^2 is the quadrature sum of those 15 responses.
PROPAGATE_S21_PHYSICAL_UNCERTAINTY = True

# Full exact uncertainty responses at every unique PAge MCMC point would be
# about 16 times more expensive than the already-direct central calculation.
# The default therefore computes the exact 15-bin response once on the first
# likelihood centre for each energy grid, then transports its fractional
# tau uncertainty to nearby PAge samples.  Use "exact_linear_response" to
# recompute all 15 responses for every PAge sample (physically exact but slow).
S21_UNCERTAINTY_MODE = os.environ.get("S21_UNCERTAINTY_MODE", "exact_linear_response")
S21_UNCERTAINTY_ALLOWED_MODES = {"reference_fractional", "exact_linear_response"}
if S21_UNCERTAINTY_MODE not in S21_UNCERTAINTY_ALLOWED_MODES:
    raise ValueError(
        f"Unknown S21_UNCERTAINTY_MODE={S21_UNCERTAINTY_MODE!r}; "
        f"choose from {sorted(S21_UNCERTAINTY_ALLOWED_MODES)}."
    )
S21_UNCERTAINTY_TAU_FLOOR = 1.0e-10

# One residual completeness-correction nuisance parameter.  The fitted parameter
# is delta_comp, with A_comp = 1 + delta_comp.  Use a broad uniform prior so that
# the SED likelihood, rather than a Gaussian pull toward zero, determines the
# preferred correction.  The lower limit stays above -1, ensuring A_comp > 0.
# This interval corresponds to A_comp in [0.1, 1.9].  1+DELTA =[0,1.1 ]  
COMPLETENESS_DELTA_INIT = 0.0
COMPLETENESS_DELTA_BOUNDS = (-0.9, 0.9)
COMPLETENESS_DELTA_SCATTER = 0.05

SHOW_INITIAL_PREVIEW = os.environ.get("SHOW_INITIAL_PREVIEW", "0").strip().lower() in {"1", "true", "yes"}
# Interactive visualization follows the import-time environment switch;
# it is enabled by default for single-source runs so backend and runtime behavior stay aligned.
SHOW_INTERACTIVE_PREFIT_GUI = _GUI_REQUESTED_AT_IMPORT
MAKE_CORNER_PLOT = os.environ.get("MAKE_CORNER_PLOT", "1").strip().lower() not in {"0", "false", "no"}
MAKE_SED_PLOT = os.environ.get("MAKE_SED_PLOT", "1").strip().lower() not in {"0", "false", "no"}
WRITE_SUPPLEMENTARY_FILES = os.environ.get("WRITE_SUPPLEMENTARY_FILES", "1").strip().lower() not in {"0", "false", "no"}
MAKE_POSTERIOR_BAND = os.environ.get("MAKE_POSTERIOR_BAND", "0").strip().lower() in {"1", "true", "yes"}
# Keep the final SED figure visually consistent with ssc_sed_ebl+可视化.py.
PLOT_INTRINSIC_MODEL = True

# Plotting-only low-energy intrinsic synchrotron diagnostics, matching
# 单个源处理方案.py.  These switches do not enter the likelihood, optimiser,
# MCMC state vector, EBL calculation, or any fitted parameter.
PLOT_SSA_INTRINSIC_DIAGNOSTIC = True
SSA_DIAGNOSTIC_RATIO_THRESHOLD = 0.995
SSA_DIAGNOSTIC_EXTENSION_DEX = 0.75

SED_EBL_LEGEND_NAME = "S21 direct exact"
RANDOM_SEED_JOINT = int(os.environ.get("RANDOM_SEED_JOINT", "42"))
MAX_INITIAL_RANDOM_TRIALS = 50 if QUICK_TEST else 200

# Automated SED-only Nelder--Mead prefit transplanted from the batch80 script.
# The nine SSC parameters, including log10_R, and delta_comp are optimized
# together in this initialization stage.  All PAge and cosmology/quasar parameters remain fixed
# only during this SED-only prefit, but are subsequently released and sampled by
# the joint MCMC.  Coordinates are normalized to their configured bounds, so no
# parameter range or prior logic is changed.
RUN_AUTOMATED_NELDERMEAD_PREFIT = os.environ.get(
    "RUN_AUTOMATED_NELDERMEAD_PREFIT", "1"
).strip().lower() not in {"0", "false", "no"}
# Backward-compatible alias retained for users of the previous switch name.
RUN_NELDERMEAD_PREFIT = RUN_AUTOMATED_NELDERMEAD_PREFIT
AUTO_NM_N_RUNS = int(os.environ.get("AUTO_NM_N_RUNS", "3"))
if AUTO_NM_N_RUNS < 0:
    raise ValueError("AUTO_NM_N_RUNS must be non-negative.")
GUI_DIRECT_REBUILD_MODEL = True
_GUI_ALL_PARAMETER_NAMES = [
    "t0", "H0", "q0", "MB", "delta", "beta", "gamma", "alpha",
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
]
if COSMOLOGY_MODEL == "LCDM":
    _GUI_ALL_PARAMETER_NAMES = QSO_PARAM_NAMES + _GUI_ALL_PARAMETER_NAMES[8:]
GUI_PARAMETER_NAMES = json.loads(
    os.environ.get("GUI_PARAMETER_NAMES", json.dumps(_GUI_ALL_PARAMETER_NAMES[-10:]))
)
GUI_NM_FIT_PARAMETER_NAMES = list(GUI_PARAMETER_NAMES)
for _gui_setting_name, _gui_parameter_names in (
    ("GUI_PARAMETER_NAMES", GUI_PARAMETER_NAMES),
    ("GUI_NM_FIT_PARAMETER_NAMES", GUI_NM_FIT_PARAMETER_NAMES),
):
    if (
        not isinstance(_gui_parameter_names, list)
        or not _gui_parameter_names
        or not all(isinstance(name, str) for name in _gui_parameter_names)
    ):
        raise ValueError(f"{_gui_setting_name} must be a non-empty JSON list of names.")
    _unknown_gui_names = [
        name for name in _gui_parameter_names if name not in _GUI_ALL_PARAMETER_NAMES
    ]
    if _unknown_gui_names:
        raise ValueError(f"{_gui_setting_name} has unsupported names {_unknown_gui_names}.")
    if len(set(_gui_parameter_names)) != len(_gui_parameter_names):
        raise ValueError(f"{_gui_setting_name} contains duplicate names.")
_hidden_gui_fit_names = [
    name for name in GUI_NM_FIT_PARAMETER_NAMES if name not in GUI_PARAMETER_NAMES
]
if _hidden_gui_fit_names:
    raise ValueError(
        "GUI_NM_FIT_PARAMETER_NAMES must be a subset of GUI_PARAMETER_NAMES; "
        f"missing {_hidden_gui_fit_names}."
    )
GUI_INITIAL_PARAMETERS_PATH = os.environ.get(
    "GUI_INITIAL_PARAMETERS_PATH", "visual_initial_parameters.yaml"
)
GUI_BASE_CONFIGURATION_PATH = os.environ.get("GUI_BASE_CONFIGURATION_PATH", "")
GUI_NM_MAXITER = int(os.environ.get("GUI_NM_MAXITER", "800"))
GUI_NM_MAXFEV = int(os.environ.get("GUI_NM_MAXFEV", "2500"))
GUI_NM_ADAPTIVE = os.environ.get("GUI_NM_ADAPTIVE", "1").strip().lower() not in {"0", "false", "no"}
GUI_NM_XATOL = float(os.environ.get("GUI_NM_XATOL", "1.0e-3"))
GUI_NM_FATOL = float(os.environ.get("GUI_NM_FATOL", "1.0e-2"))

if QUICK_TEST:
    # Fast-medium preset for the 18-dimensional all-parameter joint model:
    # eight PAge/cosmology/quasar parameters + nine SSC parameters + delta_comp.
    # 38 walkers is above 2*NDIM=36 while keeping quick tests practical.
    N_WALKERS = 38
    N_BURN = 2
    N_STEPS = 4
    THIN = 2
    N_BAND_SAMPLES = 50
    N_E_PLOT = 300
    N_E_PEAK = 800
else:
    SHOW_INITIAL_PREVIEW = False
    # Keep the import-time GUI choice; the default is enabled for single-source runs.
    SHOW_INTERACTIVE_PREFIT_GUI = _GUI_REQUESTED_AT_IMPORT
    MAKE_CORNER_PLOT = True
    MAKE_POSTERIOR_BAND = False
    N_WALKERS = 64
    N_BURN = 800
    N_STEPS = 2000
    THIN = 5
    N_BAND_SAMPLES = 250
    N_E_PLOT = 800
    N_E_PEAK = 1500

# Optional runtime overrides for batch jobs and heterogeneous machines.
N_WALKERS = int(os.environ.get("JOINT_N_WALKERS", str(N_WALKERS)))
N_BURN = int(os.environ.get("JOINT_N_BURN", str(N_BURN)))
N_STEPS = int(os.environ.get("JOINT_N_STEPS", str(N_STEPS)))
THIN = int(os.environ.get("JOINT_THIN", str(THIN)))
N_BAND_SAMPLES = int(os.environ.get("JOINT_N_BAND_SAMPLES", str(N_BAND_SAMPLES)))
N_E_PLOT = int(os.environ.get("JOINT_N_E_PLOT", str(N_E_PLOT)))
N_E_PEAK = int(os.environ.get("JOINT_N_E_PEAK", str(N_E_PEAK)))

# ----------------------- SSC constants -----------------------
c_cm_s = 2.99792458e10          # cm/s
h_eV_s = 4.135667662e-15       # eV s
m_e_c2_erg = 8.1871057769e-7
m_p_c2_erg = 1.503277615985e-3

# Derived physical quantities saved to *fit_parameter_summary.csv. Jet powers
# are one-sided powers for the emitting region, with Gamma = delta_D as in the
# Blob construction and one cold proton per radiating electron for U_p.
DERIVED_PHYSICAL_QUANTITY_NAMES = [
    "U_B",
    "U_e",
    "U_e_over_U_B",
    "n_e_total",
    "U_p",
    "P_B",
    "P_e",
    "P_p",
    "P_jet",
]
DERIVED_POSTERIOR_CHUNK_SIZE = max(
    1, int(os.environ.get("DERIVED_POSTERIOR_CHUNK_SIZE", "256"))
)

# Legacy broad model-domain bounds. These are retained only as numerical
# fallbacks and for derived peak searches. They are NOT used to filter the
# observed CSV points or restrict the SED likelihood.
E_min = (1e11 * u.Hz).to("eV", equivalencies=u.spectral()).value
E_max = (100 * u.TeV).to("eV").value
E_plot = np.logspace(np.log10(E_min), np.log10(E_max), N_E_PLOT)

# Same SED-axis policy as ssc_sed_emcee_mcmc_可视化.py.
USE_FIXED_LIMITS = False
AUTO_LIMIT_PADDING_DEX = 0.35
X_LIM = None
Y_LIM = None

# Same numerical grid used by the standalone script for derived SSC quantities.
DERIVED_INTEGRATION_N = 1500



def _positive_finite_values(*arrays) -> np.ndarray:
    vals = []
    for arr in arrays:
        if arr is None:
            continue
        a = np.asarray(arr, dtype=float).ravel()
        a = a[np.isfinite(a) & (a > 0)]
        if a.size:
            vals.append(a)
    if not vals:
        return np.array([], dtype=float)
    return np.concatenate(vals)


def observed_sed_energy_bounds(
    sed_data: dict,
    padding_dex: float = 0.08,
) -> tuple[float, float]:
    """Return plotting/model-grid bounds covering every valid observed SED point.

    This helper does not select or reject data.  It only builds a smooth model
    grid spanning all measured points and upper limits for visualization.
    """
    values = _positive_finite_values(
        sed_data.get("x_measure"),
        sed_data.get("x_upper"),
    )
    if values.size == 0:
        return float(E_min), float(E_max)

    log_lo = float(np.log10(np.min(values)))
    log_hi = float(np.log10(np.max(values)))
    if np.isclose(log_lo, log_hi):
        log_lo -= 0.5
        log_hi += 0.5
    else:
        pad = max(float(padding_dex), 0.0)
        log_lo -= pad
        log_hi += pad
    return 10.0 ** log_lo, 10.0 ** log_hi


def observed_sed_model_grid(sed_data: dict, n_points: int) -> np.ndarray:
    """Smooth model grid spanning the full observed CSV energy range."""
    lo, hi = observed_sed_energy_bounds(sed_data)
    return np.logspace(np.log10(lo), np.log10(hi), max(int(n_points), 2))


def apply_sed_log_autoscale(
    ax,
    x_arrays,
    y_arrays,
    padding_dex: float = AUTO_LIMIT_PADDING_DEX,
    use_fixed_limits: bool = USE_FIXED_LIMITS,
    x_lim=X_LIM,
    y_lim=Y_LIM,
) -> None:
    """Set self-consistent log-axis limits for SED figures.

    The limits are computed from positive finite values only.  In this script
    the final SED plot passes only observed data arrays to this function, not
    the SSC model curve. This keeps the displayed range controlled by the data
    points themselves rather than by long extrapolated model tails.
    """
    if use_fixed_limits and x_lim is not None and y_lim is not None:
        ax.set_xlim(*x_lim)
        ax.set_ylim(*y_lim)
        return

    x_vals = _positive_finite_values(*x_arrays)
    y_vals = _positive_finite_values(*y_arrays)

    if x_vals.size == 0 or y_vals.size == 0:
        raise ValueError("SED autoscaling requires positive finite x and y values.")

    log_xmin, log_xmax = np.log10(float(x_vals.min())), np.log10(float(x_vals.max()))
    log_ymin, log_ymax = np.log10(float(y_vals.min())), np.log10(float(y_vals.max()))

    if np.isclose(log_xmin, log_xmax):
        log_xmin -= padding_dex
        log_xmax += padding_dex
    else:
        log_xmin -= padding_dex
        log_xmax += padding_dex

    if np.isclose(log_ymin, log_ymax):
        log_ymin -= padding_dex
        log_ymax += padding_dex
    else:
        log_ymin -= padding_dex
        log_ymax += padding_dex

    ax.set_xlim(10.0 ** log_xmin, 10.0 ** log_xmax)
    ax.set_ylim(10.0 ** log_ymin, 10.0 ** log_ymax)

# ----------------------- Joint parameter vector -----------------------
COSMO_CONFIG = RELATION_CONFIGS["typeI"]
COSMO_FULL_PARAM_NAMES = list(COSMO_CONFIG["param_names"])

# All PAge expansion-history and cosmology/quasar parameters are sampled.
# Keep the former fixed-parameter containers empty so existing helper/output
# functions retain their interfaces without inserting duplicate parameters.
FIXED_PAGE_PARAM_NAMES: tuple[str, ...] = ()
FIXED_PAGE_PARAMETERS: dict[str, float] = {}

COSMO_PARAM_NAMES = list(COSMO_FULL_PARAM_NAMES)
COSMO_FREE_INIT = np.array([COSMO_QSO_INIT[name] for name in COSMO_PARAM_NAMES], dtype=float)
COSMO_FREE_LOWER = np.array(
    [COSMO_QSO_PRIOR_RANGES[name][0] for name in COSMO_PARAM_NAMES],
    dtype=float,
)
COSMO_FREE_UPPER = np.array(
    [COSMO_QSO_PRIOR_RANGES[name][1] for name in COSMO_PARAM_NAMES],
    dtype=float,
)
COSMO_FREE_SCATTER = np.array(
    [COSMO_QSO_SCATTER[name] for name in COSMO_PARAM_NAMES],
    dtype=float,
)

EXPECTED_FREE_COSMO_PARAM_NAMES = [
    "t0",
    "H0",
    "q0",
    "MB",
    "delta",
    "beta",
    "gamma",
    "alpha",
]
if COSMOLOGY_MODEL == "LCDM":
    EXPECTED_FREE_COSMO_PARAM_NAMES = list(QSO_PARAM_NAMES)
if COSMO_PARAM_NAMES != EXPECTED_FREE_COSMO_PARAM_NAMES:
    raise RuntimeError(
        "Unexpected free cosmology/quasar parameter block: "
        f"{COSMO_PARAM_NAMES}"
    )

SED_PARAM_NAMES = [
    "log10_k",
    "s",
    "r",
    "log10_gamma_0",
    "log10_gamma_min",
    "log10_gamma_max",
    "delta_D",
    "log10_B",
    "log10_R",
]

# Exact manual initial values from the reference LPPL SSC pipeline.
SED_INIT = np.array(
    [
        -5.885,  # log10_k
        2.558,   # s
        0.645,   # r = p2 - 1, converted from table value p2=1.645
        4.253,   # log10_gamma_0
        1.631,   # log10_gamma_min
        7.295,   # log10_gamma_max
        29.005,  # delta_D
        -0.584,  # log10_B
        16.7,    # log10_R, emission-region radius R_b in cm
    ],
    dtype=float,
)

# LPPL and SSC parameter boundaries.  The physical curvature r is sampled
# directly; agnpy's internal compatibility slot is set deterministically to
# p2_internal = 1 + r when a Blob is built.
SED_PRIOR_RANGES = {
    # Keep exactly synchronized with solution3_multithreaded.py.
    # Expanded SSC MCMC prior ranges.
    "log10_k": (-14.0, 4.0),
    "s": (1.0, 4.0),
    "r": (0.01, 2.0),
    "log10_gamma_0": (2.0, 7.0),
    "log10_gamma_min": (0.0, 4.0),
    "log10_gamma_max": (4.0, 8.5),
    "delta_D": (5.0, 70.0),
    "log10_B": (-4.0, 1.0),
    "log10_R": (14.0, 19.0),
}

SED_LOWER = np.array([SED_PRIOR_RANGES[name][0] for name in SED_PARAM_NAMES], dtype=float)
SED_UPPER = np.array([SED_PRIOR_RANGES[name][1] for name in SED_PARAM_NAMES], dtype=float)

# The standalone script initializes SSC walkers with 1e-4 of each allowed range.
SED_SCATTER = np.maximum(1.0e-4 * (SED_UPPER - SED_LOWER), 1.0e-5)

COMPLETENESS_PARAM_NAMES = ["delta_comp"]
COMPLETENESS_INIT = np.array([COMPLETENESS_DELTA_INIT], dtype=float)
COMPLETENESS_LOWER = np.array([COMPLETENESS_DELTA_BOUNDS[0]], dtype=float)
COMPLETENESS_UPPER = np.array([COMPLETENESS_DELTA_BOUNDS[1]], dtype=float)
COMPLETENESS_SCATTER = np.array([COMPLETENESS_DELTA_SCATTER], dtype=float)

# The sampled vector contains all eight PAge/cosmology/quasar parameters,
# nine SSC parameters, including log10_R, and the free completeness nuisance delta_comp.
# The override document is applied here, after every table it may replace and
# before the joint vectors assembled from them.  Anything derived from a table
# that changed has to be rebuilt; SED_SCATTER only when the file did not give
# one, since its default follows the prior width.
_cosmoebl_applied = _apply_cosmoebl_overrides("model", globals())
if _cosmoebl_applied:
    SED_LOWER = np.array([SED_PRIOR_RANGES[name][0] for name in SED_PARAM_NAMES], dtype=float)
    SED_UPPER = np.array([SED_PRIOR_RANGES[name][1] for name in SED_PARAM_NAMES], dtype=float)
    if "SED_SCATTER" not in _cosmoebl_applied:
        SED_SCATTER = np.maximum(1.0e-4 * (SED_UPPER - SED_LOWER), 1.0e-5)
    COMPLETENESS_INIT = np.array([COMPLETENESS_DELTA_INIT], dtype=float)
    COMPLETENESS_LOWER = np.array([COMPLETENESS_DELTA_BOUNDS[0]], dtype=float)
    COMPLETENESS_UPPER = np.array([COMPLETENESS_DELTA_BOUNDS[1]], dtype=float)
    COMPLETENESS_SCATTER = np.array([COMPLETENESS_DELTA_SCATTER], dtype=float)
    print("CosmoEBL configuration applied: " + ", ".join(_cosmoebl_applied), flush=True)

JOINT_PARAM_NAMES = COSMO_PARAM_NAMES + SED_PARAM_NAMES + COMPLETENESS_PARAM_NAMES
JOINT_INIT = np.concatenate([
    COSMO_FREE_INIT,
    SED_INIT,
    COMPLETENESS_INIT,
])
JOINT_LOWER = np.concatenate([
    COSMO_FREE_LOWER,
    SED_LOWER,
    COMPLETENESS_LOWER,
])
JOINT_UPPER = np.concatenate([
    COSMO_FREE_UPPER,
    SED_UPPER,
    COMPLETENESS_UPPER,
])
JOINT_SCATTER = np.concatenate([
    COSMO_FREE_SCATTER,
    SED_SCATTER,
    COMPLETENESS_SCATTER,
])
NDIM_JOINT = len(JOINT_PARAM_NAMES)

# Exact parameter order required by the full joint posterior and its corner plot.
EXPECTED_ALL_SAMPLED_PARAM_NAMES = [
    "t0",
    "H0",
    "q0",
    "MB",
    "delta",
    "beta",
    "gamma",
    "alpha",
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
]

if COSMOLOGY_MODEL == "LCDM":
    EXPECTED_ALL_SAMPLED_PARAM_NAMES = list(QSO_PARAM_NAMES) + SED_PARAM_NAMES + COMPLETENESS_PARAM_NAMES
    _LCDM_OPACITY = LcdmOpacity(globals())
if JOINT_PARAM_NAMES != EXPECTED_ALL_SAMPLED_PARAM_NAMES:
    raise RuntimeError(
        "The joint MCMC parameter vector is incomplete or out of order. "
        f"Expected {EXPECTED_ALL_SAMPLED_PARAM_NAMES}, got {JOINT_PARAM_NAMES}."
    )

if NDIM_JOINT != (18 if COSMOLOGY_MODEL == "PAge" else 17):
    raise RuntimeError(
        f"Unexpected number of sampled parameters for {COSMOLOGY_MODEL}: {NDIM_JOINT}: "
        f"{JOINT_PARAM_NAMES}"
    )
if N_WALKERS <= 2 * NDIM_JOINT:
    raise ValueError(f"N_WALKERS={N_WALKERS} is too small for ndim={NDIM_JOINT}; use > {2*NDIM_JOINT}.")


class BrokenPowerLawLogParabola(BrokenPowerLaw):
    r"""Low-energy power law + high-energy log-parabola electron distribution.

    The sampled physical curvature is ``r``.  agnpy still supplies an internal
    compatibility slot named ``p2``; this class interprets it only as
    ``p2_internal = 1 + r``.  It is never an independent MCMC parameter.
    """

    @staticmethod
    def _plain_value(x):
        try:
            return x.to_value("")
        except Exception:
            pass
        try:
            return x.value
        except Exception:
            return x

    def evaluate(self, gamma, *args):
        if len(args) >= 6:
            k, s, p2_internal, gamma_0, gamma_min, gamma_max = args[:6]
        else:
            k = self.k
            s = self.p1
            p2_internal = self.p2
            gamma_0 = self.gamma_b
            gamma_min = self.gamma_min
            gamma_max = self.gamma_max

        gamma_val = np.asarray(self._plain_value(gamma), dtype=float)
        gamma_0_val = float(self._plain_value(gamma_0))
        gamma_min_val = float(self._plain_value(gamma_min))
        gamma_max_val = float(self._plain_value(gamma_max))
        s_val = float(self._plain_value(s))
        r = float(self._plain_value(p2_internal)) - 1.0

        y = np.maximum(gamma_val / gamma_0_val, 1e-300)
        log_y = np.log10(y)
        index = np.where(
            gamma_val <= gamma_0_val,
            -s_val,
            -(s_val + r * log_y),
        )
        values = y ** index
        values = np.where((gamma_val >= gamma_min_val) & (gamma_val <= gamma_max_val), values, 0.0)

        try:
            return k * values
        except Exception:
            return float(self._plain_value(k)) * values

    @staticmethod
    def evaluate_SSA_integrand(
        gamma,
        k,
        s,
        p2_internal,
        gamma_0,
        gamma_min,
        gamma_max,
    ):
        r"""Return the LPPL synchrotron-self-absorption derivative integrand.

        agnpy uses

            gamma**2 d[n(gamma) / gamma**2] / dgamma

        when evaluating the homogeneous SSA optical depth.  For the high-energy
        LPPL branch, d ln(n) / d ln(gamma) = -s - 2 r log10(gamma/gamma_0).
        Defining this method is essential: inheriting BrokenPowerLaw's original
        SSA integrand would incorrectly treat the curved branch as a plain power
        law with index p2_internal.
        """
        gamma_val = np.asarray(
            BrokenPowerLawLogParabola._plain_value(gamma),
            dtype=float,
        )
        gamma_0_val = float(
            BrokenPowerLawLogParabola._plain_value(gamma_0)
        )
        gamma_min_val = float(
            BrokenPowerLawLogParabola._plain_value(gamma_min)
        )
        gamma_max_val = float(
            BrokenPowerLawLogParabola._plain_value(gamma_max)
        )
        s_val = float(BrokenPowerLawLogParabola._plain_value(s))
        r_val = float(
            BrokenPowerLawLogParabola._plain_value(p2_internal)
        ) - 1.0

        safe_gamma = np.maximum(gamma_val, 1.0e-300)
        y = np.maximum(safe_gamma / gamma_0_val, 1.0e-300)
        log_y = np.log10(y)
        exponent = np.where(
            gamma_val <= gamma_0_val,
            -s_val,
            -(s_val + r_val * log_y),
        )
        density_shape = np.power(y, exponent)

        # Positive local electron index s(gamma) defined through
        # d ln n / d ln gamma = -s(gamma).
        local_index = np.where(
            gamma_val <= gamma_0_val,
            s_val,
            s_val + 2.0 * r_val * log_y,
        )
        valid = (gamma_val >= gamma_min_val) & (gamma_val <= gamma_max_val)
        integrand_shape = np.where(
            valid,
            -(local_index + 2.0) * density_shape / safe_gamma,
            0.0,
        )

        try:
            return k * integrand_shape
        except Exception:
            return (
                float(BrokenPowerLawLogParabola._plain_value(k))
                * integrand_shape
            )

    def SSA_integrand(self, gamma):
        """Instance wrapper used by agnpy's Synchrotron SSA calculation."""
        return self.evaluate_SSA_integrand(
            gamma,
            self.k,
            self.p1,
            self.p2,
            self.gamma_b,
            self.gamma_min,
            self.gamma_max,
        )


def split_joint_theta(theta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the sampled PAge/cosmology/quasar block and nine SSC parameters."""
    theta = np.asarray(theta, dtype=float)
    n_cosmo = len(COSMO_PARAM_NAMES)
    n_sed = len(SED_PARAM_NAMES)
    return theta[:n_cosmo], theta[n_cosmo:n_cosmo + n_sed]


def expand_free_cosmo_theta(cosmo_free_theta: np.ndarray) -> np.ndarray:
    """Return the full sampled Type-I PAge/cosmology/quasar parameter vector."""
    cosmo_free_theta = np.asarray(cosmo_free_theta, dtype=float)
    if cosmo_free_theta.shape != (len(COSMO_PARAM_NAMES),):
        raise ValueError(
            f"Expected {len(COSMO_PARAM_NAMES)} free cosmology/quasar parameters, "
            f"got shape={cosmo_free_theta.shape}."
        )
    values = dict(FIXED_PAGE_PARAMETERS)
    values.update({
        name: float(value)
        for name, value in zip(COSMO_PARAM_NAMES, cosmo_free_theta)
    })
    return np.array([values[name] for name in COSMO_FULL_PARAM_NAMES], dtype=float)


def unpack_free_cosmo_theta(cosmo_free_theta: np.ndarray) -> Dict[str, float]:
    """Return the complete sampled PAge/cosmology/quasar dictionary."""
    return unpack_theta(expand_free_cosmo_theta(cosmo_free_theta), COSMO_CONFIG)


def in_prior_free_cosmo(cosmo_free_theta: np.ndarray) -> bool:
    """Check priors for the complete sampled PAge/cosmology/quasar block."""
    cosmo_free_theta = np.asarray(cosmo_free_theta, dtype=float)
    if cosmo_free_theta.shape != COSMO_FREE_LOWER.shape:
        return False
    if not np.all(np.isfinite(cosmo_free_theta)):
        return False
    if not (
        np.all(cosmo_free_theta > COSMO_FREE_LOWER)
        and np.all(cosmo_free_theta < COSMO_FREE_UPPER)
    ):
        return False
    return in_prior_relation(expand_free_cosmo_theta(cosmo_free_theta), COSMO_CONFIG)


def completeness_delta_from_joint(theta: np.ndarray) -> float:
    """Return delta_comp from the final element of the joint vector."""
    theta = np.asarray(theta, dtype=float)
    index = len(COSMO_PARAM_NAMES) + len(SED_PARAM_NAMES)
    return float(theta[index])


def expand_joint_theta_for_output(theta: np.ndarray) -> np.ndarray:
    """Return full sampled cosmology + SSC + delta_comp for output."""
    cosmo_free_theta, sed_theta = split_joint_theta(theta)
    full_cosmo_theta = expand_free_cosmo_theta(cosmo_free_theta)
    return np.concatenate([
        full_cosmo_theta,
        np.asarray(sed_theta, dtype=float),
        np.array([completeness_delta_from_joint(theta)], dtype=float),
    ])


OUTPUT_PARAM_NAMES = (
    COSMO_FULL_PARAM_NAMES + SED_PARAM_NAMES + COMPLETENESS_PARAM_NAMES
)


def completeness_amplitude(delta_comp: float) -> float:
    """Return A_comp = 1 + delta_comp."""
    return 1.0 + float(delta_comp)


def log_prior_completeness(delta_comp: float) -> float:
    """Normalized uniform prior within COMPLETENESS_DELTA_BOUNDS."""
    delta_comp = float(delta_comp)
    lower, upper = map(float, COMPLETENESS_DELTA_BOUNDS)

    if not np.isfinite(delta_comp):
        return -np.inf
    if not np.isfinite(lower) or not np.isfinite(upper) or lower >= upper:
        raise ValueError(
            "Invalid COMPLETENESS_DELTA_BOUNDS: "
            f"{COMPLETENESS_DELTA_BOUNDS}"
        )
    if not (lower <= delta_comp <= upper):
        return -np.inf
    if completeness_amplitude(delta_comp) <= 0.0:
        return -np.inf

    # A normalized Uniform(lower, upper) prior.  The constant does not change
    # posterior shapes or the MAP location, but keeps the reported log prior
    # mathematically normalized.
    return float(-np.log(upper - lower))


def sed_theta_to_values(sed_theta: np.ndarray) -> dict:
    return {name: float(value) for name, value in zip(SED_PARAM_NAMES, np.asarray(sed_theta, dtype=float))}


def pretty_param_label(name: str) -> str:
    return {
        "t0": r"$t_0$",
        "H0": r"$H_0$",
        "q0": r"$q_0$",
        "Om0": r"$\Omega_m$",
        "MB": r"$M_B$",
        "delta": r"$\delta_{\rm QSO}$",
        "beta": r"$\beta$",
        "gamma": r"$\gamma$",
        "alpha": r"$\alpha$",
        "log10_k": r"$\log_{10} k$",
        "s": r"$s$",
        "r": r"$r$",
        "log10_gamma_0": r"$\log_{10}\gamma_0$",
        "log10_gamma_min": r"$\log_{10}\gamma_{\min}$",
        "log10_gamma_max": r"$\log_{10}\gamma_{\max}$",
        "delta_D": r"$\delta_D$",
        "log10_B": r"$\log_{10} B$",
        "log10_R": r"$\log_{10}(R/{\rm cm})$",
        "delta_comp": r"$\delta_{\rm comp}$",
    }.get(name, name)


# The likelihood builds agnpy Blob objects directly. No variability time is
# introduced: the emission-region radius R_b is an independent sampled parameter.


def build_blob_from_sed_theta(sed_theta: np.ndarray, page: PAge) -> Blob:
    """Build an agnpy Blob with independently sampled R_b and the current PAge distance."""
    vals = sed_theta_to_values(sed_theta)
    delta_D = vals["delta_D"]
    z_val = float(REDSHIFT)

    # R_b is fitted independently; no t_var relation or causality equality is imposed.
    R_b_val = (10.0 ** vals["log10_R"]) * u.cm
    B_val = (10.0 ** vals["log10_B"]) * u.G
    Gamma_val = delta_D

    n_e_blob = BrokenPowerLawLogParabola(
        k=(10.0 ** vals["log10_k"]) * u.Unit("cm-3"),
        p1=vals["s"],
        p2=1.0 + vals["r"],  # internal agnpy compatibility value
        gamma_b=10.0 ** vals["log10_gamma_0"],
        gamma_min=10.0 ** vals["log10_gamma_min"],
        gamma_max=10.0 ** vals["log10_gamma_max"],
    )

    return Blob(
        R_b=R_b_val,
        z=z_val,
        delta_D=delta_D,
        Gamma=Gamma_val,
        B=B_val,
        n_e=n_e_blob,
        cosmology=page,
    )




def _trapezoid(y, x, axis: int = -1):
    """NumPy-version-compatible trapezoidal integration helper."""
    trapezoid = getattr(np, "trapezoid", None)
    if trapezoid is not None:
        return trapezoid(y, x=x, axis=axis)
    return np.trapz(y, x=x, axis=axis)


def integrate_log_grid(
    func,
    gmin: float,
    gmax: float,
    n: int = DERIVED_INTEGRATION_N,
) -> float:
    """Integrate ``func(gamma) dgamma`` on a logarithmic Lorentz-factor grid."""
    gmin = float(gmin)
    gmax = float(gmax)
    n = int(n)
    if not np.isfinite([gmin, gmax]).all() or gmin <= 0.0 or gmax <= gmin:
        raise ValueError(
            f"Invalid electron integration bounds: gmin={gmin}, gmax={gmax}."
        )
    if n < 2:
        raise ValueError(
            f"DERIVED_INTEGRATION_N must be at least 2, got {n}."
        )
    gamma = np.logspace(np.log10(gmin), np.log10(gmax), n)
    values = np.asarray(func(gamma), dtype=float)
    if values.shape != gamma.shape or not np.all(np.isfinite(values)):
        raise ValueError(
            "Non-finite or shape-mismatched electron-density integrand."
        )
    return float(_trapezoid(values, gamma))


def _electron_density_gamma_from_values(gamma, vals: dict) -> np.ndarray:
    """Return the fitted LPPL differential electron density n_e(gamma) [cm^-3]."""
    gamma = np.asarray(gamma, dtype=float)
    if np.any(gamma <= 0.0) or not np.all(np.isfinite(gamma)):
        raise ValueError(
            "Electron Lorentz factors must be positive and finite."
        )

    log_gamma = np.log10(gamma)
    log_gamma_0 = float(vals["log10_gamma_0"])
    log_y = log_gamma - log_gamma_0

    # This is exactly the LPPL density used by BrokenPowerLawLogParabola:
    # below gamma_0: n_e = k (gamma/gamma_0)^(-s)
    # above gamma_0: n_e = k 10^[-s log_y - r log_y^2]
    log_density = (
        float(vals["log10_k"])
        - float(vals["s"]) * log_y
    )
    log_density = np.where(
        log_y > 0.0,
        log_density - float(vals["r"]) * log_y**2,
        log_density,
    )

    gamma_min = 10.0 ** float(vals["log10_gamma_min"])
    gamma_max = 10.0 ** float(vals["log10_gamma_max"])
    density = np.power(10.0, log_density)
    return np.where(
        (gamma >= gamma_min) & (gamma <= gamma_max),
        density,
        0.0,
    )


def compute_derived_physical_quantities(
    sed_theta: np.ndarray,
) -> dict[str, float]:
    """Compute requested SSC energy densities and one-sided jet powers.

    Definitions:

        U_B = B^2 / (8 pi)
        U_e = m_e c^2 integral gamma n_e(gamma) dgamma
        n_e_total = integral n_e(gamma) dgamma
        U_p = m_p c^2 n_e_total
        P_i = pi R_b^2 Gamma^2 beta c U_i

    The proton term assumes one cold proton per radiating electron. Consistent
    with ``build_blob_from_sed_theta``, Gamma is set equal to delta_D and R_b is
    taken directly from the independently fitted log10_R parameter.
    """
    vals = sed_theta_to_values(np.asarray(sed_theta, dtype=float))
    gmin = 10.0 ** vals["log10_gamma_min"]
    gmax = 10.0 ** vals["log10_gamma_max"]

    def electron_density_gamma(gamma):
        return _electron_density_gamma_from_values(gamma, vals)

    B = 10.0 ** vals["log10_B"]
    U_B = B**2 / (8.0 * np.pi)
    U_e = m_e_c2_erg * integrate_log_grid(
        lambda g: g * electron_density_gamma(g),
        gmin,
        gmax,
    )
    n_e_total = integrate_log_grid(
        electron_density_gamma,
        gmin,
        gmax,
    )
    U_p = m_p_c2_erg * n_e_total

    Gamma = float(vals["delta_D"])
    if not np.isfinite(Gamma) or Gamma <= 1.0:
        raise ValueError(
            f"Gamma must exceed 1 for jet-power calculation, got {Gamma}."
        )
    beta = np.sqrt(1.0 - 1.0 / Gamma**2)
    R_b = 10.0 ** vals["log10_R"]
    jet_prefactor = np.pi * R_b**2 * Gamma**2 * beta * c_cm_s

    P_B = jet_prefactor * U_B
    P_e = jet_prefactor * U_e
    P_p = jet_prefactor * U_p
    P_jet = P_B + P_e + P_p
    Ue_UB = U_e / U_B if U_B > 0.0 else np.inf

    result = {
        "U_B": float(U_B),
        "U_e": float(U_e),
        "U_e_over_U_B": float(Ue_UB),
        "n_e_total": float(n_e_total),
        "U_p": float(U_p),
        "P_B": float(P_B),
        "P_e": float(P_e),
        "P_p": float(P_p),
        "P_jet": float(P_jet),
    }
    if not np.all(np.isfinite(list(result.values()))):
        raise ValueError(
            f"Non-finite derived physical quantities: {result}"
        )
    return result


def compute_derived_physical_quantities_for_samples(
    sed_samples: np.ndarray,
    chunk_size: int = DERIVED_POSTERIOR_CHUNK_SIZE,
) -> dict[str, np.ndarray]:
    """Propagate all posterior SED samples to the requested derived quantities."""
    sed_samples = np.asarray(sed_samples, dtype=float)
    if sed_samples.ndim != 2 or sed_samples.shape[1] != len(SED_PARAM_NAMES):
        raise ValueError(
            "sed_samples must have shape (N, len(SED_PARAM_NAMES)); "
            f"got {sed_samples.shape}."
        )
    if not np.all(np.isfinite(sed_samples)):
        raise ValueError(
            "Non-finite values found in posterior SED samples."
        )

    indices = {
        name: SED_PARAM_NAMES.index(name)
        for name in SED_PARAM_NAMES
    }
    n_samples = sed_samples.shape[0]
    output = {
        name: np.empty(n_samples, dtype=float)
        for name in DERIVED_PHYSICAL_QUANTITY_NAMES
    }
    unit_grid = np.linspace(
        0.0,
        1.0,
        int(DERIVED_INTEGRATION_N),
    )[None, :]

    for start in range(0, n_samples, max(1, int(chunk_size))):
        stop = min(
            start + max(1, int(chunk_size)),
            n_samples,
        )
        chunk = sed_samples[start:stop]

        log_gmin = chunk[:, indices["log10_gamma_min"]]
        log_gmax = chunk[:, indices["log10_gamma_max"]]
        if np.any(log_gmax <= log_gmin):
            raise ValueError(
                "Posterior sample has gamma_max <= gamma_min."
            )

        log_gamma = (
            log_gmin[:, None]
            + (log_gmax - log_gmin)[:, None] * unit_grid
        )
        gamma = np.power(10.0, log_gamma)

        log_y = (
            log_gamma
            - chunk[:, indices["log10_gamma_0"]][:, None]
        )
        log_density = (
            chunk[:, indices["log10_k"]][:, None]
            - chunk[:, indices["s"]][:, None] * log_y
        )
        log_density = np.where(
            log_y > 0.0,
            log_density
            - chunk[:, indices["r"]][:, None] * log_y**2,
            log_density,
        )
        density = np.power(10.0, log_density)

        n_e_total = _trapezoid(
            density,
            gamma,
            axis=1,
        )
        electron_energy_integral = _trapezoid(
            gamma * density,
            gamma,
            axis=1,
        )
        U_e = m_e_c2_erg * electron_energy_integral
        U_p = m_p_c2_erg * n_e_total

        B = np.power(
            10.0,
            chunk[:, indices["log10_B"]],
        )
        U_B = B**2 / (8.0 * np.pi)

        Gamma = chunk[:, indices["delta_D"]]
        if np.any(Gamma <= 1.0):
            raise ValueError(
                "Posterior sample has Gamma=delta_D <= 1."
            )
        beta = np.sqrt(1.0 - 1.0 / Gamma**2)
        R_b = np.power(10.0, chunk[:, indices["log10_R"]])
        prefactor = (
            np.pi
            * R_b**2
            * Gamma**2
            * beta
            * c_cm_s
        )

        output["U_B"][start:stop] = U_B
        output["U_e"][start:stop] = U_e
        output["U_e_over_U_B"][start:stop] = U_e / U_B
        output["n_e_total"][start:stop] = n_e_total
        output["U_p"][start:stop] = U_p
        output["P_B"][start:stop] = prefactor * U_B
        output["P_e"][start:stop] = prefactor * U_e
        output["P_p"][start:stop] = prefactor * U_p
        output["P_jet"][start:stop] = (
            output["P_B"][start:stop]
            + output["P_e"][start:stop]
            + output["P_p"][start:stop]
        )

    for name, values in output.items():
        if not np.all(np.isfinite(values)):
            raise ValueError(
                f"Non-finite posterior values found for derived quantity {name}."
            )
    return output


def evaluate_sed_with_page(sed_theta: np.ndarray, page: PAge, energy_eV, return_components: bool = False):
    """Evaluate SSA-attenuated Synchrotron + SSC with the PAge distance."""
    if REDSHIFT > page.zmax * 0.995:
        raise ValueError("PAge distance table does not cover source redshift.")
    blob = build_blob_from_sed_theta(sed_theta, page)
    energy = np.asarray(energy_eV, dtype=float) * u.eV
    nu_eval = energy.to(u.Hz, equivalencies=u.spectral())
    syn = Synchrotron(
        blob,
        ssa=bool(USE_SYNCHROTRON_SELF_ABSORPTION),
    )
    ssc = SSCEmission(
        blob,
        ssa=bool(USE_SYNCHROTRON_SELF_ABSORPTION),
    )
    sed_syn = syn.sed_flux(nu_eval).to_value(u.erg / (u.cm**2 * u.s))
    sed_ssc = ssc.sed_flux(nu_eval).to_value(u.erg / (u.cm**2 * u.s))
    sed_total = sed_syn + sed_ssc
    if return_components:
        return sed_total, sed_syn, sed_ssc
    return sed_total


def evaluate_optically_thin_synchrotron_with_page(
    sed_theta: np.ndarray,
    page: PAge,
    energy_eV,
) -> np.ndarray:
    """Evaluate the plotting-only optically-thin intrinsic synchrotron spectrum.

    The same MAP electron distribution, magnetic field, Doppler factor, source
    size, source redshift, and PAge luminosity distance are retained.  Only the
    synchrotron transfer switch is changed from ``ssa=True`` to ``ssa=False``.
    This diagnostic curve is never used by the likelihood, Nelder-Mead, or MCMC.
    """
    if REDSHIFT > page.zmax * 0.995:
        raise ValueError("PAge distance table does not cover source redshift.")

    blob = build_blob_from_sed_theta(sed_theta, page)
    energy = np.asarray(energy_eV, dtype=float) * u.eV
    nu_eval = energy.to(u.Hz, equivalencies=u.spectral())
    syn_thin = Synchrotron(blob, ssa=False)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        with np.errstate(
            divide="ignore",
            over="ignore",
            invalid="ignore",
            under="ignore",
        ):
            flux = syn_thin.sed_flux(nu_eval).to_value(
                u.erg / (u.cm**2 * u.s)
            )

    flux = np.asarray(flux, dtype=float)
    if np.any(~np.isfinite(flux)) or np.any(flux < 0.0):
        raise FloatingPointError(
            "Non-finite or negative optically-thin synchrotron diagnostic flux."
        )
    return flux


def _ssa_low_energy_plot_mask(
    energy_eV,
    synchrotron_with_ssa,
    synchrotron_optically_thin,
    ratio_threshold: float = SSA_DIAGNOSTIC_RATIO_THRESHOLD,
    extension_dex: float = SSA_DIAGNOSTIC_EXTENSION_DEX,
) -> np.ndarray:
    """Select the low-energy interval where SSA changes the synchrotron curve.

    The interval contains all points satisfying
    ``F_syn,SSA / F_syn,thin < ratio_threshold`` and extends slightly above the
    highest affected energy so that the curves can be seen merging.
    """
    energy = np.asarray(energy_eV, dtype=float)
    with_ssa = np.asarray(synchrotron_with_ssa, dtype=float)
    thin = np.asarray(synchrotron_optically_thin, dtype=float)

    finite = (
        np.isfinite(energy)
        & np.isfinite(with_ssa)
        & np.isfinite(thin)
        & (energy > 0.0)
        & (with_ssa > 0.0)
        & (thin > 0.0)
    )

    ratio = np.full_like(thin, np.nan, dtype=float)
    ratio[finite] = with_ssa[finite] / thin[finite]
    affected = finite & (ratio < float(ratio_threshold))

    if not np.any(affected):
        return np.zeros_like(finite, dtype=bool)

    highest_affected_energy = float(np.max(energy[affected]))
    upper_energy = highest_affected_energy * 10.0 ** float(extension_dex)
    return finite & (energy <= upper_energy)


def _exact_ebl_settings() -> tuple[float, int, int]:
    settings = EXACT_EBL_SETTINGS
    return (
        float(settings["redshift_step"]),
        int(settings["ebl_integration"]),
        int(settings["n_mu"]),
    )


@lru_cache(maxsize=EXACT_EBL_CACHE_SIZE)
def _cached_exact_tau_request(
    t0: float,
    H0: float,
    q0: float,
    source_redshift: float,
    energy_tev_tuple: tuple[float, ...],
    profile_name: str,
) -> tuple[float, ...]:
    """Evaluate one exact central S21 optical-depth request.

    This is exact-value memoization, not interpolation.  No PAge parameter is
    rounded.  A cached result is reused only when the complete input tuple is
    numerically identical.
    """
    if profile_name != EXACT_EBL_PROFILE:
        raise ValueError(
            f"Cache request profile {profile_name!r} does not match "
            f"EXACT_EBL_PROFILE={EXACT_EBL_PROFILE!r}."
        )

    energy_tev = np.asarray(energy_tev_tuple, dtype=float)
    redshift_step, ebl_integration, n_mu = _exact_ebl_settings()

    if EXACT_EBL_ENGINE == "packaged":
        from cosmoebl.ebl import optical_depth

        grid = optical_depth(
            _packaged_page_density(t0, H0, q0, source_redshift),
            energy_tev,
            z_max=float(source_redshift),
            source_redshifts=[float(source_redshift)],
            redshift_step=redshift_step,
            n_mu=n_mu,
            n_integration=ebl_integration,
        )
        tau = np.asarray(grid.at_source_redshift(float(source_redshift)), dtype=float).reshape(-1)
    else:
        result = compute_central_tau_for_page(
            t0_gyr=float(t0),
            h0_km_s_mpc=float(H0),
            q0=float(q0),
            source_redshift=float(source_redshift),
            energy_tev=energy_tev,
            redshift_step=redshift_step,
            ebl_integration=ebl_integration,
            n_mu=n_mu,
        )
        tau = np.asarray(result["tau"], dtype=float)
    if tau.shape != energy_tev.shape:
        raise RuntimeError(
            f"Exact S21 tau returned shape {tau.shape}; expected {energy_tev.shape}."
        )
    if np.any(~np.isfinite(tau)) or np.any(tau < 0.0):
        raise RuntimeError("Exact S21 optical-depth calculation returned invalid values.")

    return tuple(float(value) for value in tau)


@lru_cache(maxsize=EXACT_EBL_CACHE_SIZE)
def _cached_exact_tau_uncertainty_request(
    t0: float,
    H0: float,
    q0: float,
    source_redshift: float,
    energy_tev_tuple: tuple[float, ...],
    profile_name: str,
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Evaluate the exact 15-bin S21 tau uncertainty for one PAge request."""
    if profile_name != EXACT_EBL_PROFILE:
        raise ValueError(
            f"Cache request profile {profile_name!r} does not match "
            f"EXACT_EBL_PROFILE={EXACT_EBL_PROFILE!r}."
        )

    energy_tev = np.asarray(energy_tev_tuple, dtype=float)
    redshift_step, ebl_integration, n_mu = _exact_ebl_settings()
    if EXACT_EBL_ENGINE == "packaged":
        from cosmoebl.ebl import optical_depth_with_uncertainty

        answer = optical_depth_with_uncertainty(
            _packaged_page_density(t0, H0, q0, source_redshift),
            energy_tev,
            z_max=float(source_redshift),
            source_redshifts=[float(source_redshift)],
            redshift_step=redshift_step,
            n_mu=n_mu,
            n_integration=ebl_integration,
        )
        tau_rows, sigma_rows = answer.at_source_redshift(float(source_redshift))
        tau = np.asarray(tau_rows, dtype=float).reshape(-1)
        sigma_tau = np.asarray(sigma_rows, dtype=float).reshape(-1)
    else:
        result = compute_tau_with_s21_uncertainty_for_page(
            t0_gyr=float(t0),
            h0_km_s_mpc=float(H0),
            q0=float(q0),
            source_redshift=float(source_redshift),
            energy_tev=energy_tev,
            redshift_step=redshift_step,
            ebl_integration=ebl_integration,
            n_mu=n_mu,
            n_realizations=0,
        )
        tau = np.asarray(result["tau"], dtype=float)
        sigma_tau = np.asarray(result["sigma_tau"], dtype=float)
    if tau.shape != energy_tev.shape or sigma_tau.shape != energy_tev.shape:
        raise RuntimeError(
            "Exact S21 uncertainty engine returned an unexpected shape: "
            f"tau={tau.shape}, sigma_tau={sigma_tau.shape}, "
            f"expected={energy_tev.shape}."
        )
    if (
        np.any(~np.isfinite(tau))
        or np.any(tau < 0.0)
        or np.any(~np.isfinite(sigma_tau))
        or np.any(sigma_tau < 0.0)
    ):
        raise RuntimeError("Exact S21 uncertainty calculation returned invalid values.")

    return (
        tuple(float(value) for value in tau),
        tuple(float(value) for value in sigma_tau),
    )


def _s21_uncertainty_reference_key(
    source_redshift: float,
    energy_tev: np.ndarray,
) -> tuple:
    return (
        float(source_redshift),
        tuple(float(value) for value in np.asarray(energy_tev, dtype=float)),
        str(EXACT_EBL_PROFILE),
    )


def evaluate_exact_s21_tau_and_uncertainty(
    page: PAge,
    energy_tev,
    source_redshift: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Return central tau and propagated S21 physical sigma_tau.

    ``exact_linear_response`` recomputes all 15 S21 redshift-bin responses for
    every PAge sample.  ``reference_fractional`` computes that exact response
    once per energy grid and transports sigma_tau/tau to nearby PAge samples,
    while still evaluating the central tau exactly at every sample.
    """
    if COSMOLOGY_MODEL == "LCDM":
        return _LCDM_OPACITY.evaluate(page, energy_tev, source_redshift, uncertainty=True)
    energy_tev = np.asarray(energy_tev, dtype=float)
    if np.any(~np.isfinite(energy_tev)) or np.any(energy_tev <= 0.0):
        raise ValueError("energy_tev must contain finite positive values.")

    tau = np.zeros_like(energy_tev, dtype=float)
    sigma_tau = np.zeros_like(energy_tev, dtype=float)
    exact_mask = energy_tev >= float(EXACT_EBL_MIN_ENERGY_TEV)
    if not np.any(exact_mask):
        return tau, sigma_tau

    exact_energy = np.asarray(energy_tev[exact_mask], dtype=float)
    energy_tuple = tuple(float(value) for value in exact_energy)

    if S21_UNCERTAINTY_MODE == "exact_linear_response":
        tau_tuple, sigma_tuple = _cached_exact_tau_uncertainty_request(
            float(page.t0),
            float(page.H0),
            float(page.q0),
            float(source_redshift),
            energy_tuple,
            str(EXACT_EBL_PROFILE),
        )
        tau_exact = np.asarray(tau_tuple, dtype=float)
        sigma_exact = np.asarray(sigma_tuple, dtype=float)
    else:
        key = _s21_uncertainty_reference_key(source_redshift, exact_energy)
        reference = _S21_UNCERTAINTY_REFERENCE_CACHE.get(key)

        if reference is None:
            tau_tuple, sigma_tuple = _cached_exact_tau_uncertainty_request(
                float(page.t0),
                float(page.H0),
                float(page.q0),
                float(source_redshift),
                energy_tuple,
                str(EXACT_EBL_PROFILE),
            )
            tau_exact = np.asarray(tau_tuple, dtype=float)
            sigma_exact = np.asarray(sigma_tuple, dtype=float)
            _S21_UNCERTAINTY_REFERENCE_CACHE[key] = (
                tuple(float(value) for value in tau_exact),
                tuple(float(value) for value in sigma_exact),
            )
        else:
            tau_ref = np.asarray(reference[0], dtype=float)
            sigma_ref = np.asarray(reference[1], dtype=float)
            tau_exact = np.asarray(
                _cached_exact_tau_request(
                    float(page.t0),
                    float(page.H0),
                    float(page.q0),
                    float(source_redshift),
                    energy_tuple,
                    str(EXACT_EBL_PROFILE),
                ),
                dtype=float,
            )
            scale = np.ones_like(tau_exact)
            stable = tau_ref > float(S21_UNCERTAINTY_TAU_FLOOR)
            scale[stable] = tau_exact[stable] / tau_ref[stable]
            # At effectively zero optical depth retain the tiny absolute
            # reference uncertainty instead of dividing by numerical noise.
            sigma_exact = sigma_ref * np.maximum(scale, 0.0)

    tau[exact_mask] = tau_exact
    sigma_tau[exact_mask] = sigma_exact
    return tau, sigma_tau


def evaluate_exact_s21_tau(
    page: PAge,
    energy_tev,
    source_redshift: float,
) -> np.ndarray:
    """Directly evaluate the complete central S21 EBL and gamma-ray optical depth.

    Energies at or above EXACT_EBL_MIN_ENERGY_TEV are passed to
    compute_central_tau_for_page.  Lower energies receive tau=0 because they are
    below the EBL attenuation range used in this analysis.  No interpolation in
    (t0, H0, q0, E) is performed.
    """
    if COSMOLOGY_MODEL == "LCDM":
        return _LCDM_OPACITY.evaluate(page, energy_tev, source_redshift, uncertainty=False)
    energy_tev = np.asarray(energy_tev, dtype=float)
    if np.any(~np.isfinite(energy_tev)) or np.any(energy_tev <= 0.0):
        raise ValueError("energy_tev must contain finite positive values.")

    tau = np.zeros_like(energy_tev, dtype=float)
    exact_mask = energy_tev >= float(EXACT_EBL_MIN_ENERGY_TEV)

    if np.any(exact_mask):
        exact_energy = np.asarray(energy_tev[exact_mask], dtype=float)
        exact_tau = _cached_exact_tau_request(
            float(page.t0),
            float(page.H0),
            float(page.q0),
            float(source_redshift),
            tuple(float(value) for value in exact_energy),
            str(EXACT_EBL_PROFILE),
        )
        tau[exact_mask] = np.asarray(exact_tau, dtype=float)

    return tau


def evaluate_observed_sed_with_ebl(
    sed_theta: np.ndarray,
    page: PAge,
    energy_eV,
    return_components: bool = False,
    delta_comp: float = 0.0,
):
    """Evaluate intrinsic SYN(SSA)+SSC×EBL and apply direct PAge-dependent S21 EBL.

    The same PAge sample controls both the agnpy luminosity distance and the
    exact S21 j_nu -> evolving EBL -> tau calculation.  The single residual
    completeness nuisance is A_comp = 1 + delta_comp.  Since every step from
    j_nu to tau is linear, multiplying tau and sigma_tau by A_comp is exactly
    equivalent to multiplying the PAge-rescaled luminosity density by A_comp.
    """
    intrinsic, syn, ssc = evaluate_sed_with_page(
        sed_theta,
        page,
        energy_eV,
        return_components=True,
    )
    intrinsic = np.asarray(intrinsic, dtype=float)
    energy_tev = np.asarray(energy_eV, dtype=float) / 1.0e12

    if USE_EBL_ATTENUATION:
        if return_components and PROPAGATE_S21_PHYSICAL_UNCERTAINTY:
            tau_exact, sigma_tau_physical = evaluate_exact_s21_tau_and_uncertainty(
                page=page,
                energy_tev=energy_tev,
                source_redshift=float(REDSHIFT),
            )
        else:
            tau_exact = evaluate_exact_s21_tau(
                page=page,
                energy_tev=energy_tev,
                source_redshift=float(REDSHIFT),
            )
            sigma_tau_physical = np.zeros_like(tau_exact)

        A_comp = completeness_amplitude(delta_comp)
        if not np.isfinite(A_comp) or A_comp <= 0.0:
            raise ValueError("A_comp = 1 + delta_comp must be finite and positive.")
        tau_effective = (
            float(EBL_TAU_SCALE)
            * A_comp
            * np.asarray(tau_exact, dtype=float)
        )
        sigma_tau_effective = (
            abs(float(EBL_TAU_SCALE) * A_comp)
            * np.asarray(sigma_tau_physical, dtype=float)
        )
    else:
        tau_effective = np.zeros_like(intrinsic)
        sigma_tau_effective = np.zeros_like(intrinsic)

    transmission = np.exp(-np.clip(tau_effective, 0.0, 745.0))
    observed = intrinsic * transmission

    if return_components:
        return (
            observed,
            intrinsic,
            np.asarray(syn, dtype=float),
            np.asarray(ssc, dtype=float),
            tau_effective,
            sigma_tau_effective,
            transmission,
        )
    return observed


def load_sed_data(sed_csv_path: str):
    """Load every valid observed SED row without an energy/frequency fit cut.

    Rows with finite positive frequency and flux are retained.  Rows with
    ``err_flux > 0`` are measured detections and all of them enter the Gaussian
    SED likelihood.  Rows with ``err_flux <= 0`` remain upper limits for plotting;
    they are not silently converted into Gaussian detections.
    """
    csv_path = Path(sed_csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(f"SED CSV not found: {csv_path}")

    df = pd.read_csv(csv_path, skipinitialspace=True)
    df.columns = df.columns.str.strip()
    if "freq." in df.columns:
        freq_col = "freq."
    elif "freq" in df.columns:
        freq_col = "freq"
    else:
        raise ValueError(
            f"Cannot find frequency column. Available columns: {list(df.columns)}"
        )

    required_cols = [freq_col, "flux", "err_flux"]
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise ValueError(
            f"CSV missing required columns: {missing}; columns={list(df.columns)}"
        )

    # Coerce only the required fitting columns.  No lower/upper frequency or
    # energy boundary is applied anywhere in this loader.
    for col in required_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    freq_all = df[freq_col].to_numpy(dtype=float)
    flux_all = df["flux"].to_numpy(dtype=float)
    err_all = df["err_flux"].to_numpy(dtype=float)
    valid_base = (
        np.isfinite(freq_all)
        & np.isfinite(flux_all)
        & np.isfinite(err_all)
        & (freq_all > 0.0)
        & (flux_all > 0.0)
    )

    df_valid = df.loc[valid_base].copy()
    df_measure = df_valid[df_valid["err_flux"] > 0.0].copy()
    df_upper = df_valid[df_valid["err_flux"] <= 0.0].copy()

    def prepare_data(sub_df: pd.DataFrame):
        if len(sub_df) == 0:
            empty = np.array([], dtype=float)
            return empty, empty, empty
        freq_hz = sub_df[freq_col].to_numpy(dtype=float)
        flux_erg = sub_df["flux"].to_numpy(dtype=float)
        err_flux = sub_df["err_flux"].to_numpy(dtype=float)
        energy_eV = h_eV_s * freq_hz

        # Sort for stable plotting/output only. Every valid row is retained.
        order = np.argsort(energy_eV)
        return energy_eV[order], flux_erg[order], err_flux[order]

    x_measure, y_measure, stat_err = prepare_data(df_measure)
    if len(x_measure) == 0:
        raise ValueError(
            "No valid measured SED point was found. A fitted point requires "
            "finite freq>0, flux>0, and err_flux>0."
        )

    # Use only the uncertainty quoted in the SED input file (err_flux).
    # No additional energy-dependent systematic-error percentages are added.
    total_err = np.maximum(np.asarray(stat_err, dtype=float), 1e-30)
    x_upper, y_upper, _ = prepare_data(df_upper)

    n_total = int(len(df))
    n_valid = int(np.count_nonzero(valid_base))
    n_measured = int(len(x_measure))
    n_upper = int(len(x_upper))
    n_invalid = n_total - n_valid
    print(f"SED data loaded from: {csv_path.resolve()}")
    print(f"  CSV rows total                 = {n_total}")
    print(f"  valid positive freq/flux rows = {n_valid}")
    print(f"  measured rows fitted          = {n_measured}")
    print(f"  upper-limit rows retained     = {n_upper}")
    print(f"  invalid rows excluded         = {n_invalid}")
    print("  observed fitting range        = unrestricted")
    print(
        "  fitted observed energy span   = "
        f"[{np.min(x_measure):.6g}, {np.max(x_measure):.6g}] eV"
    )

    return {
        "df": df,
        "df_valid": df_valid,
        "freq_col": freq_col,
        "x_measure": x_measure,
        "y_measure": y_measure,
        "stat_err": stat_err,
        "total_err": total_err,
        "x_upper": x_upper,
        "y_upper": y_upper,
        "n_csv_rows": n_total,
        "n_valid_rows": n_valid,
        "n_measured_fitted": n_measured,
        "n_upper_limits": n_upper,
        "n_invalid_rows": n_invalid,
        "observed_fit_range_restricted": False,
    }


def in_prior_sed(sed_theta: np.ndarray) -> bool:
    sed_theta = np.asarray(sed_theta, dtype=float)
    if sed_theta.shape != SED_LOWER.shape:
        return False
    if not np.all(np.isfinite(sed_theta)):
        return False
    if not (np.all(sed_theta >= SED_LOWER) and np.all(sed_theta <= SED_UPPER)):
        return False
    vals = sed_theta_to_values(sed_theta)
    if not (vals["log10_gamma_min"] < vals["log10_gamma_0"] < vals["log10_gamma_max"]):
        return False
    if vals["r"] <= 0.0:
        return False
    return True


def in_prior_joint(theta: np.ndarray) -> bool:
    theta = np.asarray(theta, dtype=float)
    if theta.shape != JOINT_INIT.shape or not np.all(np.isfinite(theta)):
        return False
    cosmo_theta, sed_theta = split_joint_theta(theta)
    delta_comp = completeness_delta_from_joint(theta)
    comp_ok = (
        COMPLETENESS_LOWER[0] <= delta_comp <= COMPLETENESS_UPPER[0]
        and completeness_amplitude(delta_comp) > 0.0
    )
    return (
        in_prior_free_cosmo(cosmo_theta)
        and in_prior_sed(sed_theta)
        and comp_ok
    )


def log_likelihood_sed(
    sed_theta: np.ndarray,
    page: PAge,
    sed_data: dict,
    delta_comp: float = 0.0,
) -> tuple[float, dict]:
    """Gaussian SED likelihood for the direct-exact EBL-attenuated SSC model."""
    if not in_prior_sed(sed_theta):
        return -np.inf, {"valid": False}
    try:
        (
            model_y,
            intrinsic_y,
            _syn_y,
            _ssc_y,
            tau,
            sigma_tau,
            transmission,
        ) = evaluate_observed_sed_with_ebl(
            sed_theta,
            page,
            sed_data["x_measure"],
            return_components=True,
            delta_comp=delta_comp,
        )
    except Exception:
        return -np.inf, {"valid": False}

    arrays = [model_y, intrinsic_y, tau, sigma_tau, transmission]
    if any(np.shape(arr) != np.shape(sed_data["x_measure"]) for arr in arrays):
        return -np.inf, {"valid": False}
    if (
        not all(np.all(np.isfinite(arr)) for arr in arrays)
        or np.any(model_y <= 0.0)
        or np.any(intrinsic_y <= 0.0)
        or np.any(tau < 0.0)
        or np.any(sigma_tau < 0.0)
    ):
        return -np.inf, {"valid": False}

    # Observational variance uses only the quoted SED err_flux values.
    # The propagated S21 EBL uncertainty remains a separate model uncertainty below.
    observational_variance = np.asarray(sed_data["total_err"], dtype=float) ** 2

    # First-order propagation through F_obs = F_intrinsic exp(-tau):
    #
    #     |dF_obs/dtau| = F_obs,
    #     sigma_F,EBL = F_obs sigma_tau.
    #
    # sigma_tau is obtained from the 15 independent S21 j_nu redshift-bin
    # responses.  It is zero when physical uncertainty propagation is disabled.
    exact_ebl_flux_error = np.asarray(model_y, dtype=float) * np.asarray(
        sigma_tau,
        dtype=float,
    )
    total_variance = observational_variance + exact_ebl_flux_error**2
    total_variance = np.maximum(total_variance, 1.0e-60)

    residual = np.asarray(sed_data["y_measure"], dtype=float) - model_y
    chi2_sed = float(np.sum(residual**2 / total_variance))
    # Observed photon energies are in eV; upper limits are not detections.
    high_energy = np.asarray(sed_data["x_measure"], dtype=float) > 1.0e10
    chi2_sed_gt10gev = (
        float(np.sum(residual[high_energy]**2 / total_variance[high_energy]))
        if np.any(high_energy) else np.nan
    )
    lognorm_sed = float(np.sum(np.log(2.0 * np.pi * total_variance)))
    lnL_sed = -0.5 * (chi2_sed + lognorm_sed)
    dof = max(
        len(sed_data["y_measure"]) - len(SED_PARAM_NAMES) - 1,
        1,
    )

    return float(lnL_sed), {
        "valid": True,
        "chi2_sed": chi2_sed,
        "chi2_sed_gt10gev": chi2_sed_gt10gev,
        "lognorm_sed": lognorm_sed,
        "lnL_sed": float(lnL_sed),
        "reduced_chi2_sed": float(chi2_sed / dof),
        "n_sed": int(len(sed_data["y_measure"])),
        "tau_min_sed": float(np.min(tau)),
        "tau_max_sed": float(np.max(tau)),
        "sigma_tau_max_sed": float(np.max(sigma_tau)),
        "sigma_tau_mean_sed": float(np.mean(sigma_tau)),
        "transmission_min_sed": float(np.min(transmission)),
        "transmission_mean_sed": float(np.mean(transmission)),
        "exact_ebl_flux_error_max": float(np.max(exact_ebl_flux_error)),
        "log10_R": float(sed_theta_to_values(sed_theta)["log10_R"]),
        "R_b_cm": float(10.0 ** sed_theta_to_values(sed_theta)["log10_R"]),
        "delta_comp": float(delta_comp),
        "A_comp": float(completeness_amplitude(delta_comp)),
    }


def automated_sed_neldermead_prefit(
    initial_theta: np.ndarray,
    n_runs: int = AUTO_NM_N_RUNS,
) -> np.ndarray:
    """Optimize the nine SSC parameters, including log10_R, and delta_comp before emcee.

    All PAge and cosmology/quasar parameters are held at their current centres
    only during this SED-only initialization fit.
    The selected SSC coordinates and ``delta_comp`` are mapped to a unit cube
    using their configured bounds.  The latest finite optimizer point is used
    as the MCMC centre even when SciPy stops at ``maxiter``/``maxfev``.

    This prefit minimizes the SED negative log posterior for the fitted
    coordinates.  The uniform prior on ``delta_comp`` contributes a constant
    inside the allowed interval and rejects values outside the configured bounds.
    """
    theta_current = repair_joint_theta(np.asarray(initial_theta, dtype=float))
    if not RUN_AUTOMATED_NELDERMEAD_PREFIT or n_runs == 0:
        print(
            "\nAutomated SED Nelder-Mead prefit skipped. "
            "Set RUN_AUTOMATED_NELDERMEAD_PREFIT=1 and AUTO_NM_N_RUNS>0 to enable it."
        )
        return theta_current

    if SED_DATA is None:
        warnings.warn("SED data are not loaded; automated SED Nelder-Mead prefit is skipped.")
        return theta_current

    cosmo_theta, sed_theta = split_joint_theta(theta_current)
    delta_comp_current = completeness_delta_from_joint(theta_current)
    cosmo_pars = unpack_free_cosmo_theta(cosmo_theta)
    try:
        page_for_prefit = _make_cosmology(cosmo_pars)
    except Exception as exc:
        warnings.warn(
            "Could not build PAge object for SED Nelder-Mead prefit; "
            f"skipped. Error: {exc}"
        )
        return theta_current

    prefit_param_names = list(SED_PARAM_NAMES) + ["delta_comp"]
    prefit_lower = np.concatenate([SED_LOWER, COMPLETENESS_LOWER])
    prefit_upper = np.concatenate([SED_UPPER, COMPLETENESS_UPPER])

    # The non-interactive prefit keeps its reference behavior
    # and always fits all ten SED/completeness coordinates. GUI selection applies
    # only to the later interactive window.
    selected_names = list(prefit_param_names)

    selected_indices = [prefit_param_names.index(name) for name in selected_names]
    selected_lower = prefit_lower[selected_indices]
    selected_upper = prefit_upper[selected_indices]
    selected_width = selected_upper - selected_lower
    if np.any(selected_width <= 0.0):
        raise ValueError("All automated prefit parameter bounds must have positive width.")

    def combine_joint(sed_vector: np.ndarray, delta_comp: float) -> np.ndarray:
        return np.concatenate([
            np.asarray(cosmo_theta, dtype=float),
            np.asarray(sed_vector, dtype=float),
            np.array([float(delta_comp)], dtype=float),
        ])

    def current_values_dict(sed_vector: np.ndarray, delta_comp: float) -> dict:
        values = sed_theta_to_values(sed_vector)
        values["delta_comp"] = float(delta_comp)
        return values

    def values_to_unit(values: dict) -> np.ndarray:
        arr = np.array([float(values[name]) for name in selected_names], dtype=float)
        return (arr - selected_lower) / selected_width

    def unit_to_values(uvec: np.ndarray, base_values: dict) -> dict:
        values = dict(base_values)
        mapped = selected_lower + np.asarray(uvec, dtype=float) * selected_width
        for name, value in zip(selected_names, mapped):
            values[name] = float(value)
        return values

    def sed_vector_from_values(values: dict) -> np.ndarray:
        return np.array([float(values[name]) for name in SED_PARAM_NAMES], dtype=float)

    def objective(uvec: np.ndarray, base_values: dict) -> float:
        uvec = np.asarray(uvec, dtype=float)
        if not np.all(np.isfinite(uvec)):
            return 1.0e100
        if np.any(uvec < 0.0) or np.any(uvec > 1.0):
            penalty = np.sum(
                np.minimum(uvec, 0.0) ** 2
                + np.maximum(uvec - 1.0, 0.0) ** 2
            )
            return float(1.0e80 * (1.0 + penalty))

        values = unit_to_values(uvec, base_values)
        candidate_sed = sed_vector_from_values(values)
        candidate_delta_comp = float(values["delta_comp"])
        if not in_prior_sed(candidate_sed):
            return 1.0e90
        if not (
            COMPLETENESS_LOWER[0] <= candidate_delta_comp <= COMPLETENESS_UPPER[0]
            and completeness_amplitude(candidate_delta_comp) > 0.0
        ):
            return 1.0e90

        lnL_sed, components = log_likelihood_sed(
            candidate_sed,
            page_for_prefit,
            SED_DATA,
            delta_comp=candidate_delta_comp,
        )
        lnprior_comp = log_prior_completeness(candidate_delta_comp)
        if (
            not np.isfinite(lnL_sed)
            or not np.isfinite(lnprior_comp)
            or not components.get("valid", False)
        ):
            return 1.0e90
        objective_value = -2.0 * (float(lnL_sed) + float(lnprior_comp))
        return objective_value if np.isfinite(objective_value) else 1.0e90

    print("\nAutomated fast SED Nelder-Mead prefit started.")
    print(f"  runs={int(n_runs)}")
    print("  fitted initialization parameters:", ", ".join(selected_names))
    print(
        f"  maxiter={GUI_NM_MAXITER}, maxfev={GUI_NM_MAXFEV}, "
        f"adaptive={GUI_NM_ADAPTIVE}"
    )
    print("  All PAge and cosmology/quasar parameters are held fixed only during this SED prefit.")
    print(
        "  The delta_comp uniform prior is used in this initialization "
        "objective and in the joint MCMC."
    )

    for run_idx in range(1, max(int(n_runs), 0) + 1):
        values0 = current_values_dict(sed_theta, delta_comp_current)
        x0 = np.clip(values_to_unit(values0), 1.0e-6, 1.0 - 1.0e-6)
        objective_0 = objective(x0, values0)

        print(f"\n  Nelder-Mead pass {run_idx}/{int(n_runs)}")
        print(f"    initial -2 log posterior objective = {objective_0:.6g}")
        print(f"    initial delta_comp = {delta_comp_current:.6g}")

        try:
            result = minimize(
                lambda unit: objective(unit, values0),
                x0,
                method="Nelder-Mead",
                options={
                    "maxiter": GUI_NM_MAXITER,
                    "maxfev": GUI_NM_MAXFEV,
                    "adaptive": GUI_NM_ADAPTIVE,
                    "xatol": GUI_NM_XATOL,
                    "fatol": GUI_NM_FATOL,
                    "disp": False,
                },
            )
            candidate_u = np.clip(np.asarray(result.x, dtype=float), 0.0, 1.0)
            candidate_values = unit_to_values(candidate_u, values0)
            candidate_sed = sed_vector_from_values(candidate_values)
            candidate_delta_comp = float(candidate_values["delta_comp"])
            candidate_joint = repair_joint_theta(
                combine_joint(candidate_sed, candidate_delta_comp)
            )
            _, repaired_sed = split_joint_theta(candidate_joint)
            repaired_delta_comp = completeness_delta_from_joint(candidate_joint)

            repaired_values = current_values_dict(repaired_sed, repaired_delta_comp)
            repaired_u = np.clip(values_to_unit(repaired_values), 0.0, 1.0)
            candidate_objective = objective(repaired_u, repaired_values)

            # Preserve the latest finite optimizer point even if convergence is
            # not formally declared, matching the previous prefit behavior.
            if np.isfinite(candidate_objective) and candidate_objective < 1.0e89:
                sed_theta = repaired_sed
                delta_comp_current = repaired_delta_comp
            else:
                candidate_objective = objective(x0, values0)

            print("    success =", result.success)
            print("    message =", result.message)
            print(f"    final -2 log posterior objective = {candidate_objective:.6g}")
            print(f"    final delta_comp = {delta_comp_current:.6g}")
        except Exception as exc:
            warnings.warn(f"Automated SED Nelder-Mead pass {run_idx} failed: {exc}")
            break

    theta_out = repair_joint_theta(combine_joint(sed_theta, delta_comp_current))
    final_cosmo, final_sed = split_joint_theta(theta_out)
    final_delta_comp = completeness_delta_from_joint(theta_out)
    final_pars = unpack_free_cosmo_theta(final_cosmo)
    final_page = _make_cosmology(final_pars)
    lnL_final, comp_final = log_likelihood_sed(
        final_sed,
        final_page,
        SED_DATA,
        delta_comp=final_delta_comp,
    )

    print("\nAutomated fast SED Nelder-Mead prefit finished.")
    print(f"  current SED log-likelihood = {lnL_final:.6g}")
    print(f"  current SED chi-square = {comp_final.get('chi2_sed', np.nan):.6g}")
    print("  current initialization parameters used for the MCMC centre:")
    for name, value in zip(SED_PARAM_NAMES, final_sed):
        print(f"    {name:<22s} val={value:.6g}")
    print(f"    {'delta_comp':<22s} val={final_delta_comp:.6g}")

    return theta_out


# These globals are filled in main() and used by GUI callbacks and emcee.
HZ_DATA = None
SN_DATA = None
QSO_DATA = None
SED_DATA = None


def _init_joint_worker(
    hz_data,
    sn_data,
    qso_data,
    sed_data,
    uncertainty_reference_cache=None,
) -> None:
    """Initialize data and S21 uncertainty references in each worker."""
    global HZ_DATA, SN_DATA, QSO_DATA, SED_DATA
    global _S21_UNCERTAINTY_REFERENCE_CACHE
    HZ_DATA = hz_data
    SN_DATA = sn_data
    QSO_DATA = qso_data
    SED_DATA = sed_data
    _S21_UNCERTAINTY_REFERENCE_CACHE = dict(
        uncertainty_reference_cache or {}
    )


def log_probability_joint(theta: np.ndarray) -> float:
    if not in_prior_joint(theta):
        return -np.inf
    cosmo_theta, sed_theta = split_joint_theta(theta)
    delta_comp = completeness_delta_from_joint(theta)
    p = unpack_free_cosmo_theta(cosmo_theta)
    try:
        page = _make_cosmology(p)
    except Exception:
        return -np.inf

    full_cosmo_theta = expand_free_cosmo_theta(cosmo_theta)
    lnL_cosmo = log_likelihood_model(
        full_cosmo_theta,
        HZ_DATA,
        SN_DATA,
        QSO_DATA,
        COSMO_CONFIG,
    )
    if not np.isfinite(lnL_cosmo):
        return -np.inf

    lnL_sed, _ = log_likelihood_sed(
        sed_theta,
        page,
        SED_DATA,
        delta_comp=delta_comp,
    )
    lnprior_comp = log_prior_completeness(delta_comp)
    if not np.isfinite(lnL_sed) or not np.isfinite(lnprior_comp):
        return -np.inf
    return float(lnL_cosmo + lnL_sed + lnprior_comp)


def log_likelihood_components_joint(theta: np.ndarray) -> dict:
    if not in_prior_joint(theta):
        return {"valid": False}
    cosmo_theta, sed_theta = split_joint_theta(theta)
    delta_comp = completeness_delta_from_joint(theta)
    p = unpack_free_cosmo_theta(cosmo_theta)
    try:
        page = _make_cosmology(p)
    except Exception:
        return {"valid": False}

    full_cosmo_theta = expand_free_cosmo_theta(cosmo_theta)
    comp_cosmo = log_likelihood_components_model(
        full_cosmo_theta,
        HZ_DATA,
        SN_DATA,
        QSO_DATA,
        COSMO_CONFIG,
    )
    if not comp_cosmo.get("valid", False):
        return {"valid": False}
    lnL_sed, comp_sed = log_likelihood_sed(
        sed_theta,
        page,
        SED_DATA,
        delta_comp=delta_comp,
    )
    if not comp_sed.get("valid", False):
        return {"valid": False}
    out = dict(comp_cosmo)
    out.update(comp_sed)
    lnprior_comp = log_prior_completeness(delta_comp)
    out["lnL_cosmo_total"] = float(comp_cosmo.get("lnL_total", np.nan))
    out["lnprior_completeness"] = float(lnprior_comp)
    out["lnL_total"] = float(comp_cosmo.get("lnL_total", 0.0) + lnL_sed)
    out["log_posterior_total"] = float(out["lnL_total"] + lnprior_comp)
    out["minus2lnL_total"] = float(-2.0 * out["lnL_total"])

    # Residual-only chi-square diagnostics for each data block.
    # These values are intended for diagnosing which data set drives or degrades
    # the joint fit. They are not identical to -2 ln L when log-normalization
    # terms are included in the likelihood.
    chi2_hz = float(out.get("chi2_hz_total32", np.nan))
    chi2_sn = float(out.get("chi2_sn", np.nan))
    chi2_qso = float(out.get("chi2_qso", np.nan))
    chi2_sed = float(out.get("chi2_sed", np.nan))
    residual_terms = np.array([chi2_hz, chi2_sn, chi2_qso, chi2_sed], dtype=float)
    if np.all(np.isfinite(residual_terms)):
        chi2_total_residual_only = float(np.sum(residual_terms))
    else:
        chi2_total_residual_only = np.nan
    out["chi2_total_residual_only"] = chi2_total_residual_only
    if np.isfinite(chi2_total_residual_only) and chi2_total_residual_only > 0.0:
        out["chi2_fraction_hz"] = float(chi2_hz / chi2_total_residual_only)
        out["chi2_fraction_sn"] = float(chi2_sn / chi2_total_residual_only)
        out["chi2_fraction_qso"] = float(chi2_qso / chi2_total_residual_only)
        out["chi2_fraction_sed"] = float(chi2_sed / chi2_total_residual_only)

    out["D_L_sed_Mpc"] = float(page.dL(REDSHIFT)[0])
    out["D_L_sed_Gpc"] = out["D_L_sed_Mpc"] / 1000.0
    out["page_zmax"] = float(page.zmax)
    out["valid"] = True
    return out


def repair_joint_theta(theta: np.ndarray, eps_frac: float = 1e-6) -> np.ndarray:
    """Clip joint parameters and apply the standalone SSC gamma-order repair."""
    theta = np.array(theta, dtype=float, copy=True)
    for j in range(len(theta)):
        width = JOINT_UPPER[j] - JOINT_LOWER[j]
        eps = eps_frac * width
        theta[j] = np.clip(theta[j], JOINT_LOWER[j] + eps, JOINT_UPPER[j] - eps)

    offset = len(COSMO_PARAM_NAMES)
    i_min = offset + SED_PARAM_NAMES.index("log10_gamma_min")
    i_b = offset + SED_PARAM_NAMES.index("log10_gamma_0")
    i_max = offset + SED_PARAM_NAMES.index("log10_gamma_max")
    gap = 0.15

    gmin = theta[i_min]
    gb = theta[i_b]
    gmax = theta[i_max]

    if not (gmin + gap < gb < gmax - gap):
        gmin = np.clip(
            gmin,
            JOINT_LOWER[i_min] + 0.05,
            min(JOINT_UPPER[i_min] - 0.05, 3.5),
        )
        gb_low = max(JOINT_LOWER[i_b] + 0.05, gmin + gap)
        gb_high = min(JOINT_UPPER[i_b] - 0.05, JOINT_UPPER[i_max] - 2 * gap)
        gb = np.clip(gb, gb_low, gb_high)
        gmax_low = max(JOINT_LOWER[i_max] + 0.05, gb + gap)
        gmax = np.clip(gmax, gmax_low, JOINT_UPPER[i_max] - 0.05)

        if not (gmin + gap < gb < gmax - gap):
            gmin = SED_INIT[SED_PARAM_NAMES.index("log10_gamma_min")]
            gb = SED_INIT[SED_PARAM_NAMES.index("log10_gamma_0")]
            gmax = SED_INIT[SED_PARAM_NAMES.index("log10_gamma_max")]

        theta[i_min], theta[i_b], theta[i_max] = gmin, gb, gmax

    return theta


def initialise_walkers_joint(
    center: np.ndarray,
    rng: np.random.Generator,
    *,
    pool=None,
    batch_size: int = 1,
    return_log_prob: bool = False,
):
    """Check candidates in parallel, preserving the serial candidate/RNG order."""
    from multiprocessing import TimeoutError as PoolTimeoutError

    started = time.perf_counter()
    pos = np.empty((N_WALKERS, NDIM_JOINT), dtype=float)
    log_prob = np.empty(N_WALKERS, dtype=float)
    widths = JOINT_UPPER - JOINT_LOWER
    scales = np.maximum(1.0e-4 * widths, 1.0e-5)
    scales[: len(COSMO_PARAM_NAMES)] = np.maximum(COSMO_FREE_SCATTER, 1.0e-5)
    comp_index = len(COSMO_PARAM_NAMES) + len(SED_PARAM_NAMES)
    scales[comp_index] = float(COMPLETENESS_DELTA_SCATTER)
    batch_size = max(1, int(batch_size)) if pool is not None else 1
    accepted = rejected = attempts = 0
    print(
        f"[Initialization] started: 0/{N_WALKERS} walkers, batch_size={batch_size}",
        flush=True,
    )
    while accepted < N_WALKERS:
        # Never generate more candidates than remaining walkers: even if every
        # candidate succeeds, none are left over to advance the RNG spuriously.
        # Cap at the original per-walker retry limit as well.
        count = min(batch_size, N_WALKERS - accepted, 10000 - attempts)
        trials = []
        for _ in range(count):
            trial = np.asarray(center, dtype=float) + rng.normal(0.0, scales, size=NDIM_JOINT)
            for j in range(NDIM_JOINT):
                if trial[j] <= JOINT_LOWER[j] or trial[j] >= JOINT_UPPER[j]:
                    width = JOINT_UPPER[j] - JOINT_LOWER[j]
                    trial[j] = rng.uniform(
                        JOINT_LOWER[j] + 1.0e-6 * width,
                        JOINT_UPPER[j] - 1.0e-6 * width,
                    )
            trials.append(repair_joint_theta(trial))
        results = (
            pool.imap(log_probability_joint, trials, chunksize=1)
            if pool is not None else map(log_probability_joint, trials)
        )
        for trial in trials:
            while True:
                try:
                    lp = results.next(timeout=10) if pool is not None else next(results)
                    break
                except PoolTimeoutError:
                    print(
                        f"[Initialization] waiting: {accepted}/{N_WALKERS}, "
                        f"rejected={rejected}, elapsed={time.perf_counter() - started:.1f}s",
                        flush=True,
                    )
            attempts += 1
            if np.isfinite(lp):
                pos[accepted] = trial
                log_prob[accepted] = lp
                accepted += 1
                attempts = 0
            else:
                rejected += 1
                if attempts >= 10000:
                    raise RuntimeError("Failed to initialise joint walkers inside the prior and finite likelihood.")
            print(
                f"[Initialization] {accepted}/{N_WALKERS}, rejected={rejected}, "
                f"elapsed={time.perf_counter() - started:.1f}s",
                flush=True,
            )
    print(f"[Initialization] finished in {time.perf_counter() - started:.1f}s", flush=True)
    return (pos, log_prob) if return_log_prob else pos


def _sample_joint(initial_theta, rng, *, pool=None, init_batch_size=1):
    """Reuse validated log probabilities and one pool across initialization/MCMC."""
    pos0, log_prob0 = initialise_walkers_joint(
        initial_theta, rng, pool=pool, batch_size=init_batch_size, return_log_prob=True,
    )
    initial_state = emcee.State(pos0, log_prob=log_prob0)
    print("\nStarting joint emcee MCMC (reusing initial log probabilities)...", flush=True)
    sampler = emcee.EnsembleSampler(
        N_WALKERS, NDIM_JOINT, log_probability_joint, pool=pool,
    )
    state = _run_emcee_with_progress(sampler, initial_state, N_BURN, "Burn-in")
    sampler.reset()
    _run_emcee_with_progress(sampler, state, N_STEPS, "Production")
    return sampler


def build_page_from_joint(theta: np.ndarray) -> PAge:
    cosmo_theta, _ = split_joint_theta(theta)
    p = unpack_free_cosmo_theta(cosmo_theta)
    return _make_cosmology(p)


def build_residual_contribution_table(comp: dict, hz=None, sn=None, qso=None, sed_data=None) -> pd.DataFrame:
    """Build a compact table of residual-only chi-square contributions.

    The returned chi-square values are diagnostic residual terms. They should
    not be confused with -2 ln L when likelihood normalization terms are
    included.
    """
    n_hz = int(len(hz)) if hz is not None else np.nan
    if sn is not None and getattr(sn, "attrs", None) is not None:
        n_sn = int(sn.attrs.get("sn_cache", {}).get("n_sn", len(sn)))
    else:
        n_sn = np.nan
    if qso is not None and getattr(qso, "attrs", None) is not None:
        n_qso = int(qso.attrs.get("qso_cache", {}).get("n_qso", len(qso)))
    else:
        n_qso = np.nan
    if sed_data is not None:
        n_sed = int(len(sed_data.get("y_measure", [])))
    else:
        n_sed = int(comp.get("n_sed", 0)) if np.isfinite(comp.get("n_sed", np.nan)) else np.nan

    rows = [
        {"dataset": "H(z)", "chi2": float(comp.get("chi2_hz_total32", np.nan)), "n_data": n_hz},
        {"dataset": "SNe", "chi2": float(comp.get("chi2_sn", np.nan)), "n_data": n_sn},
        {"dataset": "quasar", "chi2": float(comp.get("chi2_qso", np.nan)), "n_data": n_qso},
        {"dataset": "SED", "chi2": float(comp.get("chi2_sed", np.nan)), "n_data": n_sed},
    ]
    df = pd.DataFrame(rows)
    finite = np.isfinite(df["chi2"].to_numpy(float))
    chi2_total = float(np.sum(df.loc[finite, "chi2"])) if finite.any() else np.nan
    if np.isfinite(chi2_total) and chi2_total > 0.0:
        df["fraction_of_residual_chi2"] = df["chi2"] / chi2_total
    else:
        df["fraction_of_residual_chi2"] = np.nan
    df["chi2_per_point"] = df.apply(
        lambda row: row["chi2"] / row["n_data"]
        if np.isfinite(row["chi2"]) and np.isfinite(row["n_data"]) and row["n_data"] > 0
        else np.nan,
        axis=1,
    )
    df.loc[len(df)] = {
        "dataset": "total_residual_only",
        "chi2": chi2_total,
        "n_data": float(np.nansum(df["n_data"].to_numpy(float))),
        "fraction_of_residual_chi2": 1.0 if np.isfinite(chi2_total) and chi2_total > 0.0 else np.nan,
        "chi2_per_point": np.nan,
    }
    return df


FIT_STATISTIC_COLUMNS = [
    "N_data",
    "N_free_parameters",
    "degrees_of_freedom",
    "chi_square_MAP",
    "reduced_chi_square_MAP",
    "log_likelihood_MAP",
    "log10_likelihood_MAP",
    "likelihood_MAP",
    "minus2_log_likelihood_MAP",
    "AIC_MAP",
    "AICc_MAP",
    "BIC_MAP",
    "AIC_chi2_only_MAP",
    "BIC_chi2_only_MAP",
    "normalization_term_MAP",
    "log_probability_MAP",
    "chi_square_SED_gt10GeV_MAP",
]


def _safe_likelihood_from_log(log_likelihood: float) -> float:
    """Exponentiate a log-likelihood without raising overflow warnings."""
    log_likelihood = float(log_likelihood)
    if not np.isfinite(log_likelihood):
        return np.nan
    log_max = float(np.log(np.finfo(float).max))
    log_min = float(np.log(np.finfo(float).tiny))
    if log_likelihood > log_max:
        return np.inf
    if log_likelihood < log_min:
        return 0.0
    return float(np.exp(log_likelihood))


def build_fit_statistics_row(
    n_data: int,
    n_free_parameters: int,
    chi_square_map: float,
    log_likelihood_map: float,
    log_probability_map: float,
    chi_square_sed_gt10gev_map: float = np.nan,
) -> dict:
    """Return one MAP fit-statistics row.

    AIC, AICc, and BIC use the sampling log-likelihood convention.
    H(z) and SNe omit parameter-independent Gaussian constants. The
    ``*_chi2_only_*`` quantities are retained only as residual diagnostics and
    are not interchangeable with likelihood-based information criteria when
    parameter-dependent normalization terms are present.
    """
    n_data = int(n_data)
    n_free_parameters = int(n_free_parameters)
    chi_square_map = float(chi_square_map)
    log_likelihood_map = float(log_likelihood_map)
    log_probability_map = float(log_probability_map)

    degrees_of_freedom = n_data - n_free_parameters
    reduced_chi_square = (
        chi_square_map / degrees_of_freedom
        if degrees_of_freedom > 0 and np.isfinite(chi_square_map)
        else np.nan
    )
    minus2_log_likelihood = (
        -2.0 * log_likelihood_map
        if np.isfinite(log_likelihood_map)
        else np.nan
    )
    log10_likelihood = (
        log_likelihood_map / np.log(10.0)
        if np.isfinite(log_likelihood_map)
        else np.nan
    )

    if n_data > 0 and np.isfinite(log_likelihood_map):
        aic = 2.0 * n_free_parameters - 2.0 * log_likelihood_map
        bic = (
            n_free_parameters * np.log(float(n_data))
            - 2.0 * log_likelihood_map
        )
    else:
        aic = np.nan
        bic = np.nan

    if (
        np.isfinite(aic)
        and n_data > n_free_parameters + 1
    ):
        aicc = aic + (
            2.0
            * n_free_parameters
            * (n_free_parameters + 1.0)
            / (n_data - n_free_parameters - 1.0)
        )
    else:
        aicc = np.nan

    if n_data > 0 and np.isfinite(chi_square_map):
        aic_chi2_only = chi_square_map + 2.0 * n_free_parameters
        bic_chi2_only = (
            chi_square_map
            + n_free_parameters * np.log(float(n_data))
        )
    else:
        aic_chi2_only = np.nan
        bic_chi2_only = np.nan

    normalization_term = (
        minus2_log_likelihood - chi_square_map
        if np.isfinite(minus2_log_likelihood) and np.isfinite(chi_square_map)
        else np.nan
    )

    return {
        "N_data": n_data,
        "N_free_parameters": n_free_parameters,
        "degrees_of_freedom": degrees_of_freedom,
        "chi_square_MAP": chi_square_map,
        "reduced_chi_square_MAP": float(reduced_chi_square),
        "log_likelihood_MAP": log_likelihood_map,
        "log10_likelihood_MAP": float(log10_likelihood),
        "likelihood_MAP": _safe_likelihood_from_log(log_likelihood_map),
        "minus2_log_likelihood_MAP": float(minus2_log_likelihood),
        "AIC_MAP": float(aic),
        "AICc_MAP": float(aicc),
        "BIC_MAP": float(bic),
        "AIC_chi2_only_MAP": float(aic_chi2_only),
        "BIC_chi2_only_MAP": float(bic_chi2_only),
        "normalization_term_MAP": float(normalization_term),
        "log_probability_MAP": log_probability_map,
        "chi_square_SED_gt10GeV_MAP": float(chi_square_sed_gt10gev_map),
    }


def build_map_fit_statistics_tables(
    comp: dict,
    best_log_probability: float,
    hz=None,
    sn=None,
    qso=None,
    sed_data=None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Build joint, SED and per-relation diagnostics at the joint MAP.

    Component rows are evaluated at the retained joint MAP sample, not at
    independently optimized component maxima. Their N-k and information
    criteria are descriptive diagnostics, not independent-fit estimates.
    H(z) and SNe retain the sampling convention lnL = -chi2/2 (fixed Gaussian
    constants omitted); quasars retain their parameter-dependent lognorm.
    The cosmology/relation box priors contribute zero inside their bounds,
    so component log_probability equals lnL. The completeness prior is
    included only in the existing SED and joint rows, without double counting.
    """
    n_hz = int(len(hz)) if hz is not None else int(comp.get("n_hz", 0))
    if sn is not None and getattr(sn, "attrs", None) is not None:
        n_sn = int(sn.attrs.get("sn_cache", {}).get("n_sn", len(sn)))
    else:
        n_sn = int(comp.get("n_sn", 0))
    if qso is not None and getattr(qso, "attrs", None) is not None:
        n_qso = int(qso.attrs.get("qso_cache", {}).get("n_qso", len(qso)))
    else:
        n_qso = int(comp.get("n_qso", 0))
    if sed_data is not None:
        n_sed = int(len(sed_data.get("y_measure", [])))
    else:
        n_sed = int(comp.get("n_sed", 0))

    n_joint = n_hz + n_sn + n_qso + n_sed
    k_joint = int(NDIM_JOINT)
    k_sed = int(len(SED_PARAM_NAMES) + len(COMPLETENESS_PARAM_NAMES))

    joint_row = build_fit_statistics_row(
        n_data=n_joint,
        n_free_parameters=k_joint,
        chi_square_map=float(comp.get("chi2_total_residual_only", np.nan)),
        log_likelihood_map=float(comp.get("lnL_total", np.nan)),
        log_probability_map=float(best_log_probability),
    )
    sed_log_probability = float(comp.get("lnL_sed", np.nan)) + float(
        comp.get("lnprior_completeness", 0.0)
    )
    sed_row = build_fit_statistics_row(
        n_data=n_sed,
        n_free_parameters=k_sed,
        chi_square_map=float(comp.get("chi2_sed", np.nan)),
        log_likelihood_map=float(comp.get("lnL_sed", np.nan)),
        log_probability_map=sed_log_probability,
        chi_square_sed_gt10gev_map=float(comp.get("chi2_sed_gt10gev", np.nan)),
    )

    joint_df = pd.DataFrame([joint_row], columns=FIT_STATISTIC_COLUMNS)
    sed_df = pd.DataFrame([sed_row], columns=FIT_STATISTIC_COLUMNS)
    # Count only sampled parameters entering each relation; shared PAge
    # parameters occur in several rows, so component k values are not additive.
    relation_specs = (
        ("Hz_only", n_hz, tuple(COSMOLOGY_PARAM_NAMES),
         float(comp.get("chi2_hz_total32", np.nan)),
         -0.5 * float(comp.get("chi2_hz_total32", np.nan))),
        ("SNe_only", n_sn, (*COSMOLOGY_PARAM_NAMES, "MB"),
         float(comp.get("chi2_sn", np.nan)),
         -0.5 * float(comp.get("chi2_sn", np.nan))),
        ("QSO_only", n_qso, (*COSMOLOGY_PARAM_NAMES, "delta", "beta", "gamma", "alpha"),
         float(comp.get("chi2_qso", np.nan)),
         float(comp.get("lnL_qso", np.nan))),
    )
    relation_rows = []
    for scope, n_data, parameter_names, chi2, lnL in relation_specs:
        row = build_fit_statistics_row(
            n_data=n_data,
            n_free_parameters=sum(name in COSMO_PARAM_NAMES for name in parameter_names),
            chi_square_map=chi2,
            log_likelihood_map=lnL,
            log_probability_map=lnL,
        )
        relation_rows.append(dict(scope=scope, **row))
    combined_df = pd.concat(
        [
            joint_df.assign(scope="joint_total"),
            sed_df.assign(scope="SED_only"),
            pd.DataFrame(relation_rows),
        ],
        ignore_index=True,
    )
    combined_df = combined_df[["scope"] + FIT_STATISTIC_COLUMNS]
    return joint_df, sed_df, combined_df


def write_fit_statistics_text_table(handle, statistics_df: pd.DataFrame) -> None:
    """Write a readable compact MAP-statistics table to an open text stream."""
    handle.write(
        f"{'scope':<14s} {'N':>7s} {'k':>5s} {'dof':>7s} "
        f"{'chi2':>14s} {'chi2/dof':>12s} {'lnL':>14s} "
        f"{'-2lnL':>14s} {'AIC':>14s} {'AICc':>14s} {'BIC':>14s}\n"
    )
    for _, row in statistics_df.iterrows():
        handle.write(
            f"{str(row['scope']):<14s} "
            f"{int(row['N_data']):7d} "
            f"{int(row['N_free_parameters']):5d} "
            f"{int(row['degrees_of_freedom']):7d} "
            f"{float(row['chi_square_MAP']):14.7g} "
            f"{float(row['reduced_chi_square_MAP']):12.7g} "
            f"{float(row['log_likelihood_MAP']):14.7g} "
            f"{float(row['minus2_log_likelihood_MAP']):14.7g} "
            f"{float(row['AIC_MAP']):14.7g} "
            f"{float(row['AICc_MAP']):14.7g} "
            f"{float(row['BIC_MAP']):14.7g}\n"
        )


# ----------------------- Interactive joint prefit GUI -----------------------
def interactive_joint_prefit_gui(initial_theta: np.ndarray) -> np.ndarray:
    """Interactive SSC + delta_comp initialization GUI.

    The YAML configuration chooses which SSC/completeness parameters are exposed
    as sliders and fits those same parameters. Hidden values retain their YAML
    initial values. The PAge
    expansion and cosmology/quasar parameters can also be selected; their fit
    uses the complete joint likelihood. Closing returns the displayed values as the
    joint-MCMC initial centre.
    """
    print("\nOpening interactive prefit GUI. Adjust sliders, then close the window to continue.")
    print("The GUI changes only the YAML-selected parameters in the joint MCMC initial centre.")

    from cosmoebl.legacy_compat.visualization import _restore_hidden_initials

    initial_theta = _restore_hidden_initials(
        repair_joint_theta(np.asarray(initial_theta, dtype=float)),
        JOINT_INIT, JOINT_PARAM_NAMES, GUI_PARAMETER_NAMES,
    )
    cosmo_theta, sed_initial = split_joint_theta(initial_theta)
    delta_comp_initial = completeness_delta_from_joint(initial_theta)
    p_cosmo = unpack_free_cosmo_theta(cosmo_theta)
    page_gui = _make_cosmology(p_cosmo)

    x_measure = np.asarray(SED_DATA["x_measure"], dtype=float)
    y_measure = np.asarray(SED_DATA["y_measure"], dtype=float)
    total_err = np.asarray(SED_DATA["total_err"], dtype=float)
    x_upper = np.asarray(SED_DATA["x_upper"], dtype=float)
    y_upper = np.asarray(SED_DATA["y_upper"], dtype=float)

    # Smooth GUI grid spanning every observed point in the CSV.  This is only
    # a display grid; the likelihood itself is evaluated at all x_measure rows.
    e_gui = observed_sed_model_grid(SED_DATA, max(120, N_E_PLOT))

    all_gui_param_names = list(SED_PARAM_NAMES) + ["delta_comp"]
    all_gui_lower = np.concatenate([SED_LOWER, COMPLETENESS_LOWER])
    all_gui_upper = np.concatenate([SED_UPPER, COMPLETENESS_UPPER])
    all_gui_initial = np.concatenate([
        np.asarray(sed_initial, dtype=float),
        np.array([delta_comp_initial], dtype=float),
    ])
    joint_fit = any(name in JOINT_PARAM_NAMES[:len(cosmo_theta)] for name in GUI_PARAMETER_NAMES)
    if joint_fit:
        all_gui_param_names = list(JOINT_PARAM_NAMES)
        all_gui_lower = JOINT_LOWER
        all_gui_upper = JOINT_UPPER
        all_gui_initial = initial_theta.copy()
    lower_by_name = dict(zip(all_gui_param_names, all_gui_lower))
    upper_by_name = dict(zip(all_gui_param_names, all_gui_upper))
    initial_by_name = dict(zip(all_gui_param_names, all_gui_initial))
    gui_param_names = list(GUI_PARAMETER_NAMES)
    gui_lower = np.asarray([lower_by_name[name] for name in gui_param_names], dtype=float)
    gui_upper = np.asarray([upper_by_name[name] for name in gui_param_names], dtype=float)
    gui_initial = np.asarray([initial_by_name[name] for name in gui_param_names], dtype=float)

    npars = len(gui_param_names)
    fig_h = max(8.5, 4.2 + 0.48 * npars)
    fig = plt.figure(figsize=(11.5, fig_h))
    ax = fig.add_axes([0.08, 0.55, 0.68, 0.38])

    ax.errorbar(
        x_measure,
        y_measure,
        yerr=total_err,
        marker="o",
        ms=4,
        ls="",
        color="steelblue",
        label="Measured data",
    )
    if x_upper.size:
        ax.scatter(x_upper, y_upper, marker="v", s=42, color="gray", alpha=0.75, label="Upper limits")

    try:
        y0 = evaluate_observed_sed_with_ebl(
            sed_initial, page_gui, e_gui, delta_comp=delta_comp_initial
        )
    except Exception:
        y0 = np.full_like(e_gui, np.nan, dtype=float)
    (model_line,) = ax.loglog(e_gui, y0, color="black", lw=1.8, label="Current SSC + EBL model")

    ax.set_ylabel(sed_y_label)
    ax.set_xlabel(r"$E\,/\,{\rm eV}$")
    ax.set_title(f"{SOURCE_NAME} - interactive SSC + delta_comp prefit")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(fontsize=8, loc="best")

    try:
        apply_sed_log_autoscale(
            ax,
            x_arrays=[x_measure, x_upper],
            y_arrays=[y_measure, y_measure + total_err, y_measure - total_err, y_upper],
        )
    except Exception:
        gui_lo, gui_hi = observed_sed_energy_bounds(SED_DATA)
        ax.set_xlim(gui_lo, gui_hi)

    def sed_metrics(
        sed_theta: np.ndarray,
        delta_comp: float,
    ) -> tuple[float, float, float]:
        try:
            lnL, components = log_likelihood_sed(
                sed_theta,
                page_gui,
                SED_DATA,
                delta_comp=float(delta_comp),
            )
            lnprior_comp = log_prior_completeness(float(delta_comp))
        except Exception:
            return np.inf, -np.inf, -np.inf
        if (
            not np.isfinite(lnL)
            or not np.isfinite(lnprior_comp)
            or not components.get("valid", False)
        ):
            return np.inf, -np.inf, -np.inf
        return (
            float(components.get("chi2_sed", np.inf)),
            float(lnL),
            float(lnL + lnprior_comp),
        )

    def theta_from_values(values):
        theta = initial_theta.copy()
        for index, name in enumerate(JOINT_PARAM_NAMES):
            if name in values:
                theta[index] = values[name]
        return theta

    def page_from_values(values):
        if not joint_fit:
            return page_gui
        cosmo, _sed = split_joint_theta(theta_from_values(values))
        params = unpack_free_cosmo_theta(cosmo)
        return _make_cosmology(params)

    def fit_metrics(values):
        if not joint_fit:
            sed = np.asarray([values[name] for name in SED_PARAM_NAMES], dtype=float)
            return sed_metrics(sed, values["delta_comp"])
        try:
            components = log_likelihood_components_joint(theta_from_values(values))
            if not components.get("valid", False):
                return np.inf, -np.inf, -np.inf
            return (
                float(components["chi2_total_residual_only"]),
                float(components["lnL_total"]),
                float(components["log_posterior_total"]),
            )
        except Exception:
            return np.inf, -np.inf, -np.inf

    def display_metrics(values):
        # Keep the objective/valid-start path in fit_metrics unchanged.
        try:
            if joint_fit:
                components = log_likelihood_components_joint(theta_from_values(values))
                logpost = float(components.get("log_posterior_total", -np.inf))
            else:
                sed = np.asarray([values[name] for name in SED_PARAM_NAMES], dtype=float)
                lnL, components = log_likelihood_sed(
                    sed, page_gui, SED_DATA, delta_comp=float(values["delta_comp"])
                )
                components = dict(components, lnL_sed=lnL)
                logpost = lnL + log_prior_completeness(float(values["delta_comp"]))
            if not components.get("valid", False):
                return np.inf, -np.inf, -np.inf, np.inf
            return (
                float(components["chi2_sed"]), float(components["lnL_sed"]),
                float(logpost), float(components.get("chi2_sed_gt10gev", np.nan)),
            )
        except Exception:
            return np.inf, -np.inf, -np.inf, np.inf

    chi2, loglike, _logpost, chi2_high = display_metrics(initial_by_name)
    from cosmoebl.legacy_compat.visualization import _format_prefit_metrics

    n_sed_data = len(y_measure)
    sed_parameter_names = set(SED_PARAM_NAMES) | {"delta_comp", *COSMOLOGY_PARAM_NAMES}
    n_sed_parameters = sum(name in sed_parameter_names for name in gui_param_names)
    info_text = ax.text(
        0.03,
        0.06,
        _format_prefit_metrics(
            chi2, loglike, n_sed_data, n_sed_parameters, chi2_high=chi2_high
        ),
        transform=ax.transAxes,
        fontsize=12,
        bbox=dict(boxstyle="round", facecolor="white", alpha=0.75, edgecolor="none"),
    )

    slider_axes = []
    sliders = []
    y_start = 0.45
    y_step = min(0.04, 0.40 / max(npars, 1))
    slider_height = min(0.025, y_step * 0.72)

    def nice_label(name: str) -> str:
        return {
            "t0": r"$t_0$",
            "H0": r"$H_0$",
            "q0": r"$q_0$",
        "Om0": r"$\Omega_m$",
            "MB": r"$M_B$",
            "delta": r"$\delta$",
            "beta": r"$\beta$",
            "gamma": r"$\gamma$",
            "alpha": r"$\alpha$",
            "log10_k": r"$\log_{10} k$",
            "s": r"$s$",
            "r": r"$r$",
            "log10_gamma_0": r"$\log_{10}\gamma_0$",
            "log10_gamma_min": r"$\log_{10}\gamma_{min}$",
            "log10_gamma_max": r"$\log_{10}\gamma_{max}$",
            "delta_D": r"$\delta_D$",
            "log10_B": r"$\log_{10} B$",
            "delta_comp": r"$\delta_{\rm comp}$",
        }.get(name, name)

    for i, name in enumerate(gui_param_names):
        y = y_start - i * y_step
        ax_s = fig.add_axes([0.18, y, 0.58, slider_height])
        slider = Slider(
            ax=ax_s,
            label=nice_label(name),
            valmin=float(gui_lower[i]),
            valmax=float(gui_upper[i]),
            valinit=float(gui_initial[i]),
            valfmt="%.4g",
        )
        slider_axes.append(ax_s)
        sliders.append(slider)

    ax_fit = fig.add_axes([0.80, 0.40, 0.18, 0.06])
    btn_fit = Button(ax_fit, "Do Nelder-Mead fit")

    ax_reset = fig.add_axes([0.80, 0.32, 0.18, 0.06])
    btn_reset = Button(ax_reset, "Reset initial values")

    ax_save = fig.add_axes([0.80, 0.24, 0.18, 0.06])
    btn_save = Button(ax_save, "Save initial parameters")

    ax_start = fig.add_axes([0.80, 0.16, 0.18, 0.06])
    btn_start = Button(ax_start, "Save and start run")

    updating = {"lock": False}
    result_state = {
        "joint_theta": initial_theta.copy(),
        "sed_theta": np.array(sed_initial, dtype=float, copy=True),
        "delta_comp": float(delta_comp_initial),
    }

    def slider_values_dict() -> dict:
        values = {name: float(value) for name, value in initial_by_name.items()}
        values.update(
            {
                name: float(slider.val)
                for slider, name in zip(sliders, gui_param_names)
            }
        )
        return values

    def slider_theta() -> np.ndarray:
        values = slider_values_dict()
        return np.asarray([values[name] for name in SED_PARAM_NAMES], dtype=float)

    def slider_delta_comp() -> float:
        return float(slider_values_dict()["delta_comp"])

    last_valid_values = {"values": None}

    def compute_preview(state):
        # Worker-side numerical work only. No widgets or Matplotlib objects.
        sed_theta = np.asarray([state[name] for name in SED_PARAM_NAMES], dtype=float)
        delta_comp = state["delta_comp"]
        page = page_from_values(state)
        y_model = evaluate_observed_sed_with_ebl(
            sed_theta, page, e_gui, delta_comp=delta_comp
        )
        intrinsic = evaluate_sed_with_page(sed_theta, page, e_gui)
        metrics = display_metrics(state)
        return y_model, intrinsic, metrics

    def display_preview(state, payload, error):
        # Called on the GUI thread, and only for the newest slider state.
        if error is not None:
            view.set_status(f"model failed\n{type(error).__name__}")
            from cosmoebl.legacy_compat.visualization import _format_prefit_metrics

            info_text.set_text(_format_prefit_metrics(
                np.inf, -np.inf, n_sed_data, n_sed_parameters, chi2_high=np.inf
            ))
        else:
            sed_theta = np.asarray([state[name] for name in SED_PARAM_NAMES], dtype=float)
            delta_comp = state["delta_comp"]
            y_model, intrinsic, (chi2_now, loglike_now, _logpost_now, chi2_high) = payload
            valid = np.isfinite(y_model) & (y_model > 0)
            if np.any(valid):
                model_line.set_data(e_gui, y_model)
                view.update_spectrum(e_gui, y_model, theta_from_values(state)[:-1], lambda: intrinsic)
            from cosmoebl.legacy_compat.visualization import _format_prefit_metrics

            info_text.set_text(_format_prefit_metrics(
                chi2_now, loglike_now, n_sed_data, n_sed_parameters, chi2_high=chi2_high
            ))
            result_state["sed_theta"] = np.array(sed_theta, dtype=float, copy=True)
            result_state["delta_comp"] = float(delta_comp)
            if np.all(np.isfinite([chi2_now, loglike_now, _logpost_now])):
                last_valid_values["values"] = dict(state)
            else:
                view.set_status("Invalid model at observed energies; adjust parameters or fit from a valid start.")
        fig.canvas.draw_idle()

    def preview_state():
        return slider_values_dict()

    def update_model(_event=None) -> None:
        if not updating["lock"]:
            preview.render_now(preview_state())

    def on_slider_changed(_val) -> None:
        if not updating["lock"]:
            preview.request(preview_state())

    def on_fit_clicked(_event) -> None:
        selected_names = list(gui_param_names)
        vals0 = slider_values_dict()

        def to_unit(vals: dict) -> np.ndarray:
            out = []
            for name in selected_names:
                width = float(upper_by_name[name] - lower_by_name[name])
                out.append((float(vals[name]) - float(lower_by_name[name])) / width)
            return np.asarray(out, dtype=float)

        def from_unit(uvec: np.ndarray) -> dict:
            vals = vals0.copy()
            for ui, name in zip(uvec, selected_names):
                width = float(upper_by_name[name] - lower_by_name[name])
                vals[name] = float(lower_by_name[name]) + float(ui) * width
            return vals

        def objective(uvec: np.ndarray) -> float:
            if not np.all(np.isfinite(uvec)):
                return 1.0e100
            if np.any(uvec < 0.0) or np.any(uvec > 1.0):
                penalty = np.sum(
                    np.minimum(uvec, 0.0) ** 2
                    + np.maximum(uvec - 1.0, 0.0) ** 2
                )
                return float(1.0e80 * (1.0 + penalty))

            vals = from_unit(uvec)
            if not (vals["log10_gamma_min"] < vals["log10_gamma_0"] < vals["log10_gamma_max"]):
                return 1.0e75 + 1.0e6 * (
                    abs(vals["log10_gamma_min"] - vals["log10_gamma_0"])
                    + abs(vals["log10_gamma_0"] - vals["log10_gamma_max"])
                )

            sed_theta = np.asarray([vals[name] for name in SED_PARAM_NAMES], dtype=float)
            delta_comp = float(vals["delta_comp"])
            if completeness_amplitude(delta_comp) <= 0.0:
                return 1.0e90
            if joint_fit:
                _chi2_value, _lnlike_value, logpost_value = fit_metrics(vals)
                objective_value = -2.0 * logpost_value
                return objective_value if np.isfinite(objective_value) else 1.0e90
            _chi2_value, _lnlike_value, logpost_value = sed_metrics(
                sed_theta,
                delta_comp,
            )
            objective_value = -2.0 * logpost_value
            return objective_value if np.isfinite(objective_value) else 1.0e90

        def valid_start(values):
            return bool(np.all(np.isfinite(fit_metrics(values))))

        from cosmoebl.legacy_compat.visualization import _choose_fit_start

        start, recovered = _choose_fit_start(
            vals0, selected_names,
            [last_valid_values["values"], initial_by_name], valid_start,
        )
        if start is None:
            update_model()
            view.set_status("Fit not started: no valid initial point. Reset or adjust the selected parameters.")
            print("Interactive fit not started: no valid initial point for the selected parameters.")
            return
        vals0 = start
        x0 = np.clip(to_unit(vals0), 1.0e-6, 1.0 - 1.0e-6)
        if not valid_start(from_unit(x0)):
            update_model()
            view.set_status("Fit not started: the interior starting point is invalid. Adjust initial parameters.")
            return
        objective_0 = objective(x0)
        if recovered:
            print("Current sliders give an invalid likelihood; restarting from valid saved initial values.")
        view.set_status(f"Running Nelder-Mead on {len(selected_names)} parameters"
                            + (" from a recovered valid start." if recovered else "."))
        fig.canvas.draw_idle()
        try:
            fig.canvas.flush_events()
        except Exception:
            pass
        plt.pause(0.05)

        print("\nInteractive fast Nelder-Mead started.")
        print("  fitted GUI parameters:", ", ".join(selected_names))
        print(f"  maxiter={GUI_NM_MAXITER}, maxfev={GUI_NM_MAXFEV}")
        print(f"  initial -2 log posterior objective = {objective_0:.6g}")
        print(f"  initial delta_comp = {vals0['delta_comp']:.6g}")

        try:
            result = minimize(
                objective,
                x0,
                method="Nelder-Mead",
                options={
                    "maxiter": GUI_NM_MAXITER,
                    "maxfev": GUI_NM_MAXFEV,
                    "adaptive": GUI_NM_ADAPTIVE,
                    "xatol": GUI_NM_XATOL,
                    "fatol": GUI_NM_FATOL,
                    "disp": False,
                },
            )
            best_u = np.clip(np.asarray(result.x, dtype=float), 0.0, 1.0)
            best_vals = from_unit(best_u)
            objective_1 = objective(best_u)
            valid_result = valid_start(best_vals)
            improved = valid_result and np.isfinite(objective_1) and objective_1 <= objective_0
            if not improved:
                best_u = x0
                best_vals = from_unit(x0)
                objective_1 = objective_0
            print("Interactive fast Nelder-Mead finished.")
            print("  success =", result.success)
            print("  message =", result.message)
            print(f"  final -2 log posterior objective = {objective_1:.6g}")
            print(f"  final delta_comp = {best_vals['delta_comp']:.6g}")

            updating["lock"] = True
            for name in gui_param_names:
                value = best_vals[name]
                index = gui_param_names.index(name)
                sliders[index].set_val(float(np.clip(value, gui_lower[index], gui_upper[index])))
            updating["lock"] = False
            update_model()

            if not improved:
                status = "Nelder-Mead returned no valid improvement; retained the valid starting point."
            elif result.success:
                status = "Nelder-Mead converged."
            else:
                status = f"Nelder-Mead stopped; valid result retained. {result.message}"
            if recovered:
                status = "Recovered valid start. " + status
            view.set_status(status)
            fig.canvas.draw_idle()
        except Exception as exc:
            warnings.warn(f"Interactive fast Nelder-Mead failed: {exc}")
            view.set_status(f"Nelder-Mead failed\n{type(exc).__name__}")
            fig.canvas.draw_idle()

    def accept_current_values() -> None:
        result_state["joint_theta"] = theta_from_values(slider_values_dict())
        result_state["sed_theta"] = slider_theta()
        result_state["delta_comp"] = slider_delta_comp()

    def save_current_values() -> None:
        from cosmoebl.legacy_compat.visualization import save_visual_initial_parameters

        saved = save_visual_initial_parameters(
            GUI_INITIAL_PARAMETERS_PATH,
            base_configuration=GUI_BASE_CONFIGURATION_PATH,
            values=slider_values_dict(),
            visible_parameters=GUI_PARAMETER_NAMES,
        )
        print(f"Interactive initial parameters saved to: {saved}")
        view.set_status(f"Initial parameters saved\n{saved.name}")
        fig.canvas.draw_idle()

    def on_reset_clicked(_event) -> None:
        updating["lock"] = True
        for index, name in enumerate(gui_param_names):
            sliders[index].set_val(float(initial_by_name[name]))
        updating["lock"] = False
        update_model()
        view.set_status("Initial slider values restored")
        fig.canvas.draw_idle()

    def on_save_clicked(_event) -> None:
        try:
            save_current_values()
        except Exception as exc:
            warnings.warn(f"Saving interactive initial parameters failed: {exc}")
            view.set_status(f"Save failed\n{type(exc).__name__}: {exc}")
            fig.canvas.draw_idle()

    def on_start_clicked(_event) -> None:
        try:
            save_current_values()
        except Exception as exc:
            warnings.warn(f"Saving interactive initial parameters failed: {exc}")
            view.set_status(f"Save failed; run not started\n{type(exc).__name__}: {exc}")
            fig.canvas.draw_idle()
            return
        accept_current_values()
        plt.close(fig)

    callback_ids = []
    for slider in sliders:
        callback_ids.append(slider.on_changed(on_slider_changed))
    callback_ids.append(btn_fit.on_clicked(
        lambda event: preview.exclusive(on_fit_clicked, event)
    ))
    callback_ids.append(btn_reset.on_clicked(
        lambda event: preview.exclusive(on_reset_clicked, event)
    ))
    callback_ids.append(btn_save.on_clicked(
        lambda event: preview.exclusive(on_save_clicked, event)
    ))
    callback_ids.append(btn_start.on_clicked(
        lambda event: preview.exclusive(on_start_clicked, event)
    ))

    fig._ssc_prefit_widgets = {
        "sliders": sliders,
        "buttons": [btn_fit, btn_reset, btn_save, btn_start],
        "callback_ids": callback_ids,
    }
    GUI_WIDGET_REFS.append(fig._ssc_prefit_widgets)

    from cosmoebl.legacy_compat.visualization import _style_prefit_window

    view = _style_prefit_window(
        fig, ax, sliders, gui_param_names,
        [btn_fit, btn_reset, btn_save, btn_start],
        model_line, info_text, source=SOURCE_NAME, redshift=REDSHIFT,
    )
    if joint_fit:
        view.subtitle.set_text("Synchrotron + SSC + EBL · joint H(z), SNe, quasar and SED statistics")
        view.set_status("Joint Nelder-Mead uses all four data sets; unlisted parameters stay at YAML initial values.")
    cosmology_label = "\u039bCDM" if COSMOLOGY_MODEL == "LCDM" else "PAge"
    view.subtitle.set_text(f"Current Cosmological Model: {cosmology_label}")
    fig.canvas.manager.set_window_title(f"{cosmology_label} | {SOURCE_NAME}")
    from cosmoebl.legacy_compat.visualization import _LatestPreview, _SliderPainter

    preview = _LatestPreview(fig.canvas, compute_preview, display_preview, view.preview_status)
    painter = _SliderPainter(fig.canvas, sliders)
    fig._ssc_prefit_widgets.update(view=view, preview=preview, painter=painter)

    def close_preview(_event=None):
        # A native window close must also preserve the latest slider positions.
        accept_current_values()
        preview.close()
        painter.close()

    fig.canvas.mpl_connect("close_event", close_preview)
    update_model()
    try:
        plt.show(block=True)
    finally:
        close_preview()

    sed_final = np.asarray(result_state["sed_theta"], dtype=float)
    delta_comp_final = float(result_state["delta_comp"])
    joint_final = _restore_hidden_initials(
        repair_joint_theta(result_state["joint_theta"]),
        JOINT_INIT, JOINT_PARAM_NAMES, GUI_PARAMETER_NAMES,
    )
    delta_comp_final = completeness_delta_from_joint(joint_final)
    print("\nInteractive prefit finished. Current values will be used in the joint MCMC initial centre:")
    for name, value in zip(JOINT_PARAM_NAMES, joint_final):
        print(f"  {name:<40s} val={value:.6g}")
    return joint_final



def estimate_log_parabolic_peak(
    freq_hz: np.ndarray,
    flux: np.ndarray,
    mask: np.ndarray | None = None,
    n_side: int = 2,
    label: str = "component",
) -> dict:
    """Estimate SED peak with a local quadratic fit in log-log space.

    Parameters
    ----------
    freq_hz : array-like
        Frequency grid in Hz.
    flux : array-like
        SED flux, nu F_nu, in erg cm^-2 s^-1.
    mask : array-like or None
        Optional boolean mask selecting the component-dominated energy region.
    n_side : int
        Number of neighbouring points on each side of the rough maximum used
        for the quadratic fit. n_side=2 gives a five-point local fit whenever
        possible.
    label : str
        Name used only in diagnostic messages.

    Returns
    -------
    dict
        Peak estimates in linear and log space, plus fit diagnostics.
    """
    freq_hz = np.asarray(freq_hz, dtype=float)
    flux = np.asarray(flux, dtype=float)

    valid = np.isfinite(freq_hz) & np.isfinite(flux) & (freq_hz > 0) & (flux > 0)
    if mask is not None:
        valid &= np.asarray(mask, dtype=bool)

    if np.count_nonzero(valid) < 3:
        raise RuntimeError(f"Not enough valid points to estimate the {label} peak.")

    x_all = np.log10(freq_hz[valid])
    y_all = np.log10(flux[valid])
    order = np.argsort(x_all)
    x_all = x_all[order]
    y_all = y_all[order]

    i0 = int(np.argmax(y_all))
    i1 = max(0, i0 - n_side)
    i2 = min(len(x_all), i0 + n_side + 1)

    # Make sure at least three points are available for a quadratic fit.
    if i2 - i1 < 3:
        if i0 < 1:
            i1, i2 = 0, min(len(x_all), 3)
        elif i0 > len(x_all) - 2:
            i1, i2 = max(0, len(x_all) - 3), len(x_all)
        else:
            i1, i2 = i0 - 1, i0 + 2

    x_fit = x_all[i1:i2]
    y_fit = y_all[i1:i2]

    # Default fallback: rough grid maximum.
    x_peak = float(x_all[i0])
    y_peak = float(y_all[i0])
    method = "grid_maximum_fallback"
    coeff = (np.nan, np.nan, np.nan)

    try:
        a, b, c = np.polyfit(x_fit, y_fit, 2)
        coeff = (float(a), float(b), float(c))
        candidate_x = -b / (2.0 * a) if a != 0 else np.nan
        if (
            np.isfinite(candidate_x)
            and a < 0
            and x_fit.min() <= candidate_x <= x_fit.max()
        ):
            x_peak = float(candidate_x)
            y_peak = float(a * candidate_x**2 + b * candidate_x + c)
            method = "local_log_parabola"
    except Exception:
        pass

    nu_peak = 10.0 ** x_peak
    return {
        "valid": True,
        "label": label,
        "nu_peak": nu_peak,
        "nuFnu_peak": 10.0 ** y_peak,
        "E_peak_eV": h_eV_s * nu_peak,
        "log_nu_peak": x_peak,
        "log_nuFnu_peak": y_peak,
        "method": method,
        "a": coeff[0],
        "b": coeff[1],
        "c": coeff[2],
        "n_fit_points": int(len(x_fit)),
        "x_fit_min": float(x_fit.min()),
        "x_fit_max": float(x_fit.max()),
        "rough_log_nu_grid": float(x_all[i0]),
        "rough_log_nuFnu_grid": float(y_all[i0]),
    }


# ===================== Reference-style KDE corner plot helpers =====================
SSC_CORNER_MAX_POINTS = 9000
SSC_CORNER_BW_1D = 2.0
SSC_CORNER_BW_2D = 2.8
SSC_CORNER_NGRID_2D = 135
SSC_CORNER_COLOR = "#4C4A9B"
SSC_CORNER_ALPHA_OUTER = 0.16
SSC_CORNER_ALPHA_INNER = 0.36
SSC_CORNER_LW = 0.85
SSC_CORNER_RANGE_PERCENTILES = (0.05, 99.95)
SSC_CORNER_RANGE_PAD_FRAC = 0.35
SSC_CORNER_WSPACE = 0.0
SSC_CORNER_HSPACE = 0.0
SSC_CORNER_PANEL_SIZE = 1.24


def _ssc_param_label(name: str) -> str:
    """Pretty labels; SSC labels are exactly those of the standalone script."""
    return pretty_param_label(name)


def _kde_thresholds_from_density_grid(Z: np.ndarray, probs=(0.68, 0.95)) -> list[float]:
    """Return density thresholds enclosing the requested probability masses."""
    flat = np.asarray(Z, dtype=float).ravel()
    flat = flat[np.isfinite(flat)]
    flat = flat[flat > 0]
    if flat.size == 0:
        return []

    order = np.argsort(flat)[::-1]
    s = flat[order]
    cdf = np.cumsum(s)
    if cdf[-1] <= 0:
        return []
    cdf = cdf / cdf[-1]

    thresholds = []
    for p in probs:
        idx = min(np.searchsorted(cdf, p), len(s) - 1)
        thresholds.append(float(s[idx]))

    cleaned = []
    for t in thresholds:
        if np.isfinite(t) and t > 0 and not any(np.isclose(t, x) for x in cleaned):
            cleaned.append(t)
    return cleaned


def _kde_with_bandwidth(data: np.ndarray, bw_factor: float):
    """Build gaussian_kde with multiplicative bandwidth and robust fallback."""
    if gaussian_kde is None:
        raise RuntimeError("scipy.stats.gaussian_kde is unavailable")
    kde = gaussian_kde(data)
    kde.set_bandwidth(kde.factor * bw_factor)
    return kde


def _get_sed_corner_ranges(samples: np.ndarray) -> list[tuple[float, float]]:
    """Wide robust ranges for all SSC corner-plot axes.

    The reference-style corner plot should show the full 2-sigma structure.
    Therefore the axes are intentionally wider than the central posterior
    percentile range.  This avoids clipping the outer 95% KDE contour.
    """
    ranges = []
    qlo, qhi = SSC_CORNER_RANGE_PERCENTILES
    for j in range(samples.shape[1]):
        data = np.asarray(samples[:, j], dtype=float)
        data = data[np.isfinite(data)]
        if data.size == 0:
            ranges.append((-1.0, 1.0))
            continue

        lo, hi = np.percentile(data, [qlo, qhi])
        if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
            lo, hi = float(np.nanmin(data)), float(np.nanmax(data))

        if hi <= lo:
            pad = 0.08 * max(abs(lo), 1.0)
            lo, hi = lo - pad, hi + pad
        else:
            pad = SSC_CORNER_RANGE_PAD_FRAC * (hi - lo)
            lo, hi = lo - pad, hi + pad

        ranges.append((float(lo), float(hi)))
    return ranges


def _plot_1d_kde_sed(ax, data: np.ndarray, color: str, label: str | None = None,
                     x_range=None, bw: float = SSC_CORNER_BW_1D,
                     alpha: float = 0.34, lw: float = 1.15):
    """page_fourfits-style 1D KDE: filled normalized posterior curve, no vertical guide lines."""
    data = np.asarray(data, dtype=float)
    data = data[np.isfinite(data)]
    if data.size < 5:
        ax.set_yticks([])
        return

    if np.ptp(data) < 1e-12 or gaussian_kde is None:
        # Degenerate distributions are intentionally not drawn as delta-function lines,
        # matching the clean page_fourfits corner-plot style.
        ax.set_yticks([])
        return

    try:
        kde = _kde_with_bandwidth(data, bw)
    except Exception:
        ax.set_yticks([])
        return

    if x_range is None:
        lo, hi = np.percentile(data, [0.1, 99.9])
        pad = 0.15 * (hi - lo) if hi > lo else 1.0
        x = np.linspace(lo - pad, hi + pad, 450)
    else:
        x = np.linspace(x_range[0], x_range[1], 450)

    y = kde(x)
    if not np.isfinite(y).any() or np.nanmax(y) <= 0:
        ax.set_yticks([])
        return

    y = y / np.nanmax(y)
    ax.fill_between(x, y, color=color, alpha=alpha, linewidth=0)
    ax.plot(x, y, color=color, lw=lw, label=label)
    ax.set_ylim(0.0, 1.08)
    ax.set_yticks([])
    ax.tick_params(axis="y", left=False, labelleft=False)
    for sp in ["top", "right", "left"]:
        ax.spines[sp].set_visible(False)


def _plot_2d_kde_sed(ax, x: np.ndarray, y: np.ndarray, color: str, xr, yr,
                     bw: float = SSC_CORNER_BW_2D, n_grid: int = SSC_CORNER_NGRID_2D,
                     alpha_outer: float = SSC_CORNER_ALPHA_OUTER,
                     alpha_inner: float = SSC_CORNER_ALPHA_INNER,
                     lw: float = SSC_CORNER_LW):
    """page_fourfits-style 2D Gaussian KDE 68% / 95% filled contours."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    mask = np.isfinite(x) & np.isfinite(y)
    x, y = x[mask], y[mask]
    if x.size < 10 or gaussian_kde is None:
        return

    if np.ptp(x) < 1e-12 or np.ptp(y) < 1e-12:
        # Do not draw fixed-parameter vertical/horizontal guide lines.
        return

    try:
        kde = _kde_with_bandwidth(np.vstack([x, y]), bw)
    except Exception:
        rng_local = np.random.default_rng(202406)
        sx = np.std(x) if np.std(x) > 0 else 1.0
        sy = np.std(y) if np.std(y) > 0 else 1.0
        try:
            kde = _kde_with_bandwidth(
                np.vstack([
                    x + rng_local.normal(0, 1e-5 * sx, size=x.shape),
                    y + rng_local.normal(0, 1e-5 * sy, size=y.shape),
                ]),
                bw,
            )
        except Exception:
            return

    x_grid = np.linspace(xr[0], xr[1], n_grid)
    y_grid = np.linspace(yr[0], yr[1], n_grid)
    X, Y = np.meshgrid(x_grid, y_grid)
    pts = np.vstack([X.ravel(), Y.ravel()])
    Z = kde(pts).reshape(X.shape)

    if not np.isfinite(Z).any() or np.nanmax(Z) <= 0:
        return

    th = _kde_thresholds_from_density_grid(Z, probs=(0.68, 0.95))
    zmax = float(np.nanmax(Z))
    if len(th) >= 2 and th[1] < th[0] < zmax:
        ax.contourf(X, Y, Z, levels=[th[1], zmax], colors=[color], alpha=alpha_outer, antialiased=True)
        ax.contourf(X, Y, Z, levels=[th[0], zmax], colors=[color], alpha=alpha_inner, antialiased=True)
        ax.contour(X, Y, Z, levels=[th[1], th[0]], colors=[color], linewidths=lw, alpha=0.75)
    elif len(th) >= 1 and th[0] < zmax:
        ax.contourf(X, Y, Z, levels=[th[0], zmax], colors=[color], alpha=0.28, antialiased=True)
        ax.contour(X, Y, Z, levels=[th[0]], colors=[color], linewidths=lw, alpha=0.75)

    for sp in ["top", "right"]:
        ax.spines[sp].set_visible(False)


def _apply_corner_axis_style(ax, diagonal: bool = False):
    """Reference-like boxed corner axis style with seamless neighbouring panels."""
    # Keep a full box around every visible panel.  With wspace/hspace = 0,
    # neighbouring boxes touch each other and form the seamless triangular grid
    # seen in the reference corner plot.
    for side in ["left", "bottom", "right", "top"]:
        ax.spines[side].set_visible(True)
        ax.spines[side].set_linewidth(0.75)
        ax.spines[side].set_color("black")

    ax.set_facecolor("white")
    ax.grid(False)

    ax.tick_params(
        axis="both",
        which="major",
        direction="in",
        top=True,
        right=True,
        length=3.0,
        width=0.75,
        pad=2,
    )
    ax.tick_params(
        axis="both",
        which="minor",
        direction="in",
        top=True,
        right=True,
        length=1.8,
        width=0.55,
        pad=2,
    )

    ax.ticklabel_format(axis="both", style="plain", useOffset=False)
    axes = (ax.xaxis,) if diagonal else (ax.xaxis, ax.yaxis)
    for axis in axes:
        lo, hi = axis.get_view_interval()
        width = hi - lo
        decimals = int(1 - np.floor(np.log10(width)))
        ticks = np.round([lo + 0.25 * width, hi - 0.25 * width], decimals)
        axis.set_ticks(ticks)


def plot_joint_kde_corner(samples: np.ndarray, names: list[str], filename: str,
                          title: str = "Joint posterior corner plot",
                          max_points: int = SSC_CORNER_MAX_POINTS,
                          legend_label: str = "Joint MCMC") -> None:
    """Draw the complete 18-dimensional joint posterior corner plot."""
    samples = np.asarray(samples, dtype=float)
    names = list(names)

    if names != EXPECTED_ALL_SAMPLED_PARAM_NAMES:
        raise RuntimeError(
            f"The joint corner plot must use all {NDIM_JOINT} sampled parameters in the "
            f"joint-MCMC order. Got names={names}."
        )
    if samples.ndim != 2:
        raise RuntimeError(
            f"Joint corner samples must be a 2-D array, got shape={samples.shape}."
        )
    if samples.shape[1] != NDIM_JOINT:
        raise RuntimeError(
            "The joint corner plot received an incomplete posterior matrix: "
            f"shape={samples.shape}, required columns={NDIM_JOINT}."
        )

    samples = samples[np.all(np.isfinite(samples), axis=1)]
    if samples.shape[0] < 10:
        print("Corner plot skipped: too few finite posterior samples.")
        return

    rng_corner = np.random.default_rng(13579)
    if samples.shape[0] > max_points:
        index = rng_corner.choice(samples.shape[0], size=max_points, replace=False)
        samples_plot = samples[index]
    else:
        samples_plot = samples

    labels = [_ssc_param_label(name) for name in names]
    ranges = _get_sed_corner_ranges(samples_plot)
    n = len(names)

    fig_size = max(5.2, SSC_CORNER_PANEL_SIZE * n)
    fig, axes = plt.subplots(
        n,
        n,
        figsize=(fig_size, fig_size),
        gridspec_kw={"wspace": SSC_CORNER_WSPACE, "hspace": SSC_CORNER_HSPACE},
    )
    if n == 1:
        axes = np.array([[axes]])

    color = SSC_CORNER_COLOR
    for i in range(n):
        for j in range(n):
            ax = axes[i, j]
            if i < j:
                ax.set_visible(False)
                continue

            xr = ranges[j]
            ax.set_xlim(xr)
            if i == j:
                _plot_1d_kde_sed(
                    ax,
                    samples_plot[:, j],
                    color,
                    label=legend_label if i == 0 else None,
                    x_range=xr,
                    bw=SSC_CORNER_BW_1D,
                    alpha=0.34,
                    lw=1.05,
                )
                _apply_corner_axis_style(ax, diagonal=True)
                ax.set_yticks([])
                ax.tick_params(axis="y", left=False, right=False, labelleft=False, labelright=False)
            else:
                yr = ranges[i]
                ax.set_ylim(yr)
                _plot_2d_kde_sed(
                    ax,
                    samples_plot[:, j],
                    samples_plot[:, i],
                    color,
                    xr,
                    yr,
                    bw=SSC_CORNER_BW_2D,
                    n_grid=SSC_CORNER_NGRID_2D,
                    alpha_outer=SSC_CORNER_ALPHA_OUTER,
                    alpha_inner=SSC_CORNER_ALPHA_INNER,
                    lw=SSC_CORNER_LW,
                )
                _apply_corner_axis_style(ax, diagonal=False)

            if i == n - 1:
                ax.set_xlabel(labels[j], fontsize=10)
                ax.tick_params(axis="x", labelsize=7, labelbottom=True)
            else:
                ax.tick_params(axis="x", labelbottom=False)

            if j == 0 and i > 0:
                ax.set_ylabel(labels[i], fontsize=10)
                ax.tick_params(axis="y", labelsize=7, labelleft=True)
            else:
                ax.tick_params(axis="y", labelleft=False)

            if i == j:
                ax.tick_params(axis="y", left=False, right=False, labelleft=False, labelright=False)

    handle = Patch(facecolor=color, edgecolor=color, alpha=0.65, label=legend_label)
    fig.legend(handles=[handle], loc="upper right", bbox_to_anchor=(0.92, 0.965), fontsize=8.5, frameon=True)
    fig.subplots_adjust(left=0.08, right=0.985, bottom=0.085, top=0.985, wspace=0.0, hspace=0.0)

    filename = Path(filename)
    for path in ([filename] if WRITE_SUPPLEMENTARY_FILES else []) + [filename.with_suffix(".pdf")]:
        fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
        print(f"Saved seamless reference-style joint corner plot to: {path}")
    plt.close(fig)


def plot_sed_kde_corner(samples: np.ndarray, names: list[str], filename: str,
                        title: str = "SSC posterior corner plot",
                        max_points: int = SSC_CORNER_MAX_POINTS) -> None:
    """Draw an SSC corner plot in the seamless boxed style of the reference figure.

    Main visual choices:
      * lower-triangular corner matrix;
      * no raw MCMC scatter points;
      * smooth filled 68% and 95% KDE contours;
      * no gaps between neighbouring subplots;
      * sufficiently wide limits to avoid clipping the 2-sigma contour.
    """
    samples = np.asarray(samples, dtype=float)
    finite_mask = np.all(np.isfinite(samples), axis=1)
    samples = samples[finite_mask]
    if samples.shape[0] < 10:
        print("Corner plot skipped: too few finite posterior samples.")
        return

    rng_corner = np.random.default_rng(13579)
    if samples.shape[0] > max_points:
        idx = rng_corner.choice(samples.shape[0], size=max_points, replace=False)
        samples_plot = samples[idx]
    else:
        samples_plot = samples

    labels = [_ssc_param_label(n) for n in names]
    ranges = _get_sed_corner_ranges(samples_plot)
    n = len(names)

    # Square panels with zero spacing, like the uploaded reference image.
    fig_size = max(5.2, SSC_CORNER_PANEL_SIZE * n)
    fig, axes = plt.subplots(
        n,
        n,
        figsize=(fig_size, fig_size),
        gridspec_kw={"wspace": SSC_CORNER_WSPACE, "hspace": SSC_CORNER_HSPACE},
    )
    if n == 1:
        axes = np.array([[axes]])

    color = SSC_CORNER_COLOR
    for i in range(n):
        for j in range(n):
            ax = axes[i, j]

            if i < j:
                ax.set_visible(False)
                continue

            xr = ranges[j]
            ax.set_xlim(xr)

            if i == j:
                _plot_1d_kde_sed(
                    ax,
                    samples_plot[:, j],
                    color,
                    label="SYN+SSC MCMC" if i == 0 else None,
                    x_range=xr,
                    bw=SSC_CORNER_BW_1D,
                    alpha=0.34,
                    lw=1.05,
                )
                # Restore the full box because _plot_1d_kde_sed hides some spines.
                _apply_corner_axis_style(ax, diagonal=True)
                ax.set_yticks([])
                ax.tick_params(axis="y", left=False, right=False, labelleft=False, labelright=False)
            else:
                yr = ranges[i]
                ax.set_ylim(yr)
                _plot_2d_kde_sed(
                    ax,
                    samples_plot[:, j],
                    samples_plot[:, i],
                    color,
                    xr,
                    yr,
                    bw=SSC_CORNER_BW_2D,
                    n_grid=SSC_CORNER_NGRID_2D,
                    alpha_outer=SSC_CORNER_ALPHA_OUTER,
                    alpha_inner=SSC_CORNER_ALPHA_INNER,
                    lw=SSC_CORNER_LW,
                )
                _apply_corner_axis_style(ax, diagonal=False)

            # Only outer labels are shown.  Interior panels keep tick marks but not labels.
            if i == n - 1:
                ax.set_xlabel(labels[j], fontsize=10)
                ax.tick_params(axis="x", labelsize=7, labelbottom=True)
            else:
                ax.tick_params(axis="x", labelbottom=False)

            if j == 0 and i > 0:
                ax.set_ylabel(labels[i], fontsize=10)
                ax.tick_params(axis="y", labelsize=7, labelleft=True)
            else:
                ax.tick_params(axis="y", labelleft=False)

            # Suppress y labels for all diagonal KDE panels.
            if i == j:
                ax.tick_params(axis="y", left=False, right=False, labelleft=False, labelright=False)

    # Legend in the blank upper-right region.  Keep it outside the triangular grid.
    handle = Patch(facecolor=color, edgecolor=color, alpha=0.65, label="SYN+SSC MCMC")
    fig.legend(
        handles=[handle],
        loc="upper right",
        bbox_to_anchor=(0.92, 0.965),
        fontsize=8.5,
        frameon=True,
    )

    # Compact caption below the plot is intentionally omitted.
    # Use the paper caption instead, e.g.:
    # "Marginalized posterior distributions and two-dimensional contours
    # corresponding to approximately 1sigma and 2sigma credible levels."
    # Zero hspace/wspace gives seamless panel borders.  Leave only outer margins for labels/caption.
    fig.subplots_adjust(left=0.08, right=0.985, bottom=0.085, top=0.985, wspace=0.0, hspace=0.0)

    filename = Path(filename)
    pdf_file = filename.with_suffix(".pdf")
    for path in ([filename] if WRITE_SUPPLEMENTARY_FILES else []) + [pdf_file]:
        fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
        print(f"Saved seamless reference-style corner plot to: {path}")
    plt.close(fig)

def save_joint_sed_plot(best_theta: np.ndarray, outdir: Path, mode_tag: str):
    """Save the MAP SED using the standalone reference figure style.

    The scientific forward model remains unchanged: the solid black curve is
    the direct-exact S21-EBL attenuated SYN+SSC model used by the likelihood.
    Only the plotting layer is matched to ``ssc_sed_ebl+可视化.py`` and its
    ``FL16Y J0000.0+3145_sed_plot_quick.png`` output.
    """
    page = build_page_from_joint(best_theta)
    _, sed_theta = split_joint_theta(best_theta)
    delta_comp = completeness_delta_from_joint(best_theta)

    # Plot/output the model over the complete observed CSV energy span.
    E_plot = observed_sed_model_grid(SED_DATA, N_E_PLOT)
    (
        observed_flux,
        intrinsic_flux,
        syn_flux,
        ssc_flux,
        tau_plot,
        sigma_tau_plot,
        transmission_plot,
    ) = evaluate_observed_sed_with_ebl(
        sed_theta,
        page,
        E_plot,
        return_components=True,
        delta_comp=delta_comp,
    )

    # Match the reference script exactly: 8 x 6 inch canvas at 150 dpi.
    fig, ax = plt.subplots(figsize=(8, 6), dpi=150)

    x_measure = np.asarray(SED_DATA["x_measure"], dtype=float)
    y_measure = np.asarray(SED_DATA["y_measure"], dtype=float)
    total_err = np.asarray(SED_DATA["total_err"], dtype=float)
    x_upper = np.asarray(SED_DATA["x_upper"], dtype=float)
    y_upper = np.asarray(SED_DATA["y_upper"], dtype=float)

    ax.errorbar(
        x_measure,
        y_measure,
        yerr=total_err,
        marker="o",
        ms=4,
        ls="",
        color="steelblue",
        label="Measured data",
    )

    if x_upper.size:
        # Avoid FancyArrow on a logarithmic x axis. Its default shaft width is
        # expressed in x-data units (0.001), which becomes enormous for radio
        # upper limits at x ~ 1e-6--1e-5 eV and appears as a long gray bar.
        #
        # vlines uses a display-space linewidth, so the stem stays thin at all
        # logarithmic x positions.
        ax.vlines(
            x_upper,
            0.8 * y_upper,
            y_upper,
            colors="gray",
            linewidth=1.0,
            alpha=0.7,
            zorder=3,
        )
        ax.scatter(
            x_upper,
            y_upper,
            marker="v",
            s=40,
            color="gray",
            alpha=0.7,
            label="Upper limits",
            zorder=4,
        )

    # Posterior SED band is intentionally not plotted.  As in the reference
    # figure, only the MAP fitting curve and the plotting-only intrinsic curves appear.
    if PLOT_INTRINSIC_MODEL:
        intrinsic_mask = (
            np.isfinite(E_plot)
            & np.isfinite(intrinsic_flux)
            & (E_plot > 0)
            & (intrinsic_flux > 0)
        )
        ax.loglog(
            E_plot[intrinsic_mask],
            intrinsic_flux[intrinsic_mask],
            ls="--",
            color="gray",
            lw=1.6,
            label="Intrinsic SYN+SSC model",
        )

    # Low-energy intrinsic synchrotron drawing copied in style from
    # 单个源处理方案.py.  The SSA-processed synchrotron component and the
    # counterfactual optically-thin synchrotron component are both plotting-only.
    # Their legend entries are suppressed so the main figure retains the single
    # unified label "Intrinsic SYN+SSC model".
    ssa_diagnostic_mask = np.zeros_like(E_plot, dtype=bool)
    intrinsic_syn_thin_plot = None
    if (
        PLOT_SSA_INTRINSIC_DIAGNOSTIC
        and USE_SYNCHROTRON_SELF_ABSORPTION
    ):
        intrinsic_syn_thin_plot = evaluate_optically_thin_synchrotron_with_page(
            sed_theta,
            page,
            E_plot,
        )
        ssa_diagnostic_mask = _ssa_low_energy_plot_mask(
            E_plot,
            syn_flux,
            intrinsic_syn_thin_plot,
        )

        if np.any(ssa_diagnostic_mask):
            ax.loglog(
                E_plot[ssa_diagnostic_mask],
                syn_flux[ssa_diagnostic_mask],
                ls="-.",
                lw=1.6,
                label="_nolegend_",
            )
            ax.loglog(
                E_plot[ssa_diagnostic_mask],
                intrinsic_syn_thin_plot[ssa_diagnostic_mask],
                ls="--",
                color="gray",
                lw=1.6,
                label="_nolegend_",
            )
        else:
            print(
                "Low-energy intrinsic SSA curves were not drawn: "
                "the MAP synchrotron spectrum never differs from the "
                "optically-thin curve by more than "
                f"{100.0 * (1.0 - SSA_DIAGNOSTIC_RATIO_THRESHOLD):.3g}% "
                "on the plotting grid."
            )

    absorbed_mask = (
        np.isfinite(E_plot)
        & np.isfinite(observed_flux)
        & (E_plot > 0)
        & (observed_flux > 0)
    )
    synchrotron_tag = (
        "SYN(SSA)+SSC×EBL"
        if USE_SYNCHROTRON_SELF_ABSORPTION
        else "SYN+SSC"
    )
    absorbed_label = (
        f"SYN(SSA)+SSC×EBL model"
        if USE_EBL_ATTENUATION
        else f"{synchrotron_tag} model"
    )
    ax.loglog(
        E_plot[absorbed_mask],
        observed_flux[absorbed_mask],
        ls="-",
        color="black",
        lw=1.8,
        label=absorbed_label,
    )

    # Peak values are still estimated for the results file, but—matching the
    # reference figure—are intentionally not marked on the final SED plot.
    observed_lo, observed_hi = observed_sed_energy_bounds(SED_DATA, padding_dex=0.0)
    peak_lo = min(float(E_min), float(observed_lo))
    peak_hi = max(float(E_max), float(observed_hi))
    E_peak = np.logspace(np.log10(peak_lo), np.log10(peak_hi), N_E_PEAK)
    freq_peak = E_peak / h_eV_s
    _, syn_dense, ssc_dense = evaluate_sed_with_page(
        sed_theta,
        page,
        E_peak,
        return_components=True,
    )
    sy_peak = estimate_log_parabolic_peak(
        freq_peak,
        syn_dense,
        mask=E_peak < 1e4,
        n_side=2,
        label="synchrotron",
    )
    ss_peak = estimate_log_parabolic_peak(
        freq_peak,
        ssc_dense,
        mask=E_peak > 1e7,
        n_side=2,
        label="SSC",
    )

    ax.set_ylabel(sed_y_label)
    ax.set_xlabel(r"$E\,/\,{\rm eV}$")
    ax.set_title(
        f"{SOURCE_NAME} - "
        + ("SYN(SSA)+SSC×EBL" if USE_SYNCHROTRON_SELF_ABSORPTION else "SYN+SSC×EBL")
        + " MCMC Fit"
    )
    ax.legend(fontsize=8)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.grid(True, which="both", alpha=0.25)

    # Critical reference-style behavior: determine both axes only from observed
    # data, their error bars, and upper limits.  Do not include the MAP model
    # curve, otherwise its low-flux tails compress the observed SED vertically.
    apply_sed_log_autoscale(
        ax,
        x_arrays=[x_measure, x_upper],
        y_arrays=[
            y_measure,
            y_measure + total_err,
            y_measure - total_err,
            y_upper,
        ],
    )

    # Always save the SED PDF; the duplicate PNG is optional.
    plot_file = outdir / f"{SOURCE_NAME.replace('/', '_')}_joint_sed_ebl_plot_{mode_tag}.png"
    plot_pdf_file = outdir / f"{SOURCE_NAME.replace('/', '_')}_joint_sed_ebl_plot_{mode_tag}.pdf"

    if WRITE_SUPPLEMENTARY_FILES:
        fig.savefig(plot_file, dpi=150, bbox_inches="tight")
    fig.savefig(plot_pdf_file, bbox_inches="tight")
    plt.close(fig)

    if WRITE_SUPPLEMENTARY_FILES:
        print(f"Saved reference-style SED plot to: {plot_file}")
    print(f"Saved reference-style SED PDF to:  {plot_pdf_file}")

    if WRITE_SUPPLEMENTARY_FILES:
        attenuation_file = outdir / f"{SOURCE_NAME.replace('/', '_')}_joint_map_tau_transmission_{mode_tag}.csv"
        pd.DataFrame(
            {
                "energy_eV": E_plot,
                "energy_TeV": E_plot / 1.0e12,
                "delta_comp": np.full_like(E_plot, delta_comp, dtype=float),
                "A_comp": np.full_like(
                    E_plot, completeness_amplitude(delta_comp), dtype=float
                ),
                "tau": tau_plot,
                "sigma_tau_S21_physical": sigma_tau_plot,
                "transmission_exp_minus_tau": transmission_plot,
                "ebl_flux_uncertainty_1sigma_linear": observed_flux * sigma_tau_plot,
                "intrinsic_syn_flux": syn_flux,
                "intrinsic_ssc_flux": ssc_flux,
                "intrinsic_total_flux": intrinsic_flux,
                "ebl_absorbed_total_flux": observed_flux,
            }
        ).to_csv(attenuation_file, index=False)
        print(f"Saved MAP optical-depth and SED curves to: {attenuation_file}")
    return (plot_file if WRITE_SUPPLEMENTARY_FILES else plot_pdf_file), sy_peak, ss_peak

def save_joint_relation_plots(best_theta: np.ndarray, samples: np.ndarray, outdir: Path, mode_tag: str, n_band: int = 180) -> dict:
    """Save joint PAge+SSC relation plots using the same style as the Type-I-only plots.

    Outputs:
      01_Hz_fit.png
      02_SN_mu_fit.png
      03_quasar_logFX_pred_vs_obs.png
      04_quasar_luminosity_relation_3d_1sigma_2sigma.png

    The H(z), SNe and 3D quasar luminosity figures use two panels: the main
    relation above and residuals below, sharing the same x axis.  The 1sigma
    and 2sigma MCMC credible bands are shown only in the main panels.  The
    residual panels show residual points, observational error bars and the
    zero-reference line, without MCMC bands.
    """
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    safe_source = SOURCE_NAME.replace("/", "_")

    samples = np.asarray(samples, dtype=float)
    samples = samples[np.all(np.isfinite(samples), axis=1)]
    if samples.shape[0] == 0:
        print("Joint relation plots skipped: no finite posterior samples.")
        return {}

    rng = np.random.default_rng(97531)
    if samples.shape[0] > n_band:
        band_samples = samples[rng.choice(samples.shape[0], size=n_band, replace=False)]
    else:
        band_samples = samples

    # Central relation curves use the posterior median of the joint chain.
    theta_med = np.median(samples, axis=0)
    cosmo_med, _ = split_joint_theta(theta_med)
    p_med = unpack_free_cosmo_theta(cosmo_med)
    page_med = _make_cosmology(p_med)
    saved = {}

    # ------------------------------------------------------------
    # 1) H(z) fit + residual panel.
    # ------------------------------------------------------------
    z_h_max = min(float(HZ_DATA["z"].max()) * 1.12, page_med.zmax * 0.995)
    z_h_grid = np.linspace(0.0, max(z_h_max, 0.2), 350)
    H_med = page_med.Hz(z_h_grid)
    H_curves = []
    for s in band_samples:
        cosmo_s, _ = split_joint_theta(s)
        sp = unpack_free_cosmo_theta(cosmo_s)
        try:
            H_curves.append(_make_cosmology(sp).Hz(z_h_grid))
        except Exception:
            continue
    H_curves = np.asarray(H_curves, dtype=float)

    hz_m = HZ_DATA[HZ_DATA["is_moresco"]]
    hz_o = HZ_DATA[~HZ_DATA["is_moresco"]]
    z_o = hz_o["z"].to_numpy(float)
    H_o = hz_o["H_obs"].to_numpy(float)
    sig_o = hz_o["sigma_H"].to_numpy(float)
    z_m = hz_m["z"].to_numpy(float)
    H_m = hz_m["H_obs"].to_numpy(float)
    sig_m = hz_m["sigma_H"].to_numpy(float)
    H_res_o = H_o - page_med.Hz(z_o)
    H_res_m = H_m - page_med.Hz(z_m)

    fig, (ax, axr) = plt.subplots(
        2,
        1,
        figsize=(8.4, 6.5),
        sharex=True,
        gridspec_kw={"height_ratios": [3.2, 1.05], "hspace": 0.04},
    )

    # Same H(z) point style as the Type-I-only plot.
    ax.errorbar(z_o, H_o, yerr=sig_o, fmt="o", markersize=4.5, capsize=2.5,
                label="Non-Moresco 17: stat only")
    ax.errorbar(z_m, H_m, yerr=sig_m, fmt="s", markersize=4.5, capsize=2.5,
                label="Moresco 15: covariance")

    if H_curves.size > 0:
        H_p16, H_p84 = np.percentile(H_curves, [16, 84], axis=0)
        H_p025, H_p975 = np.percentile(H_curves, [2.5, 97.5], axis=0)
        print("H(z) band width:")
        print(f"  1sigma median width = {np.median(H_p84 - H_p16):.5f} km/s/Mpc")
        print(f"  2sigma median width = {np.median(H_p975 - H_p025):.5f} km/s/Mpc")
        print(f"  1sigma max width    = {np.max(H_p84 - H_p16):.5f} km/s/Mpc")
        print(f"  2sigma max width    = {np.max(H_p975 - H_p025):.5f} km/s/Mpc")
        ax.fill_between(z_h_grid, H_p025, H_p975, color="tab:blue", alpha=0.12,
                        linewidth=0, label=r"$2\sigma$ MCMC band")
        ax.fill_between(z_h_grid, H_p16, H_p84, color="tab:blue", alpha=0.24,
                        linewidth=0, label=r"$1\sigma$ MCMC band")

    ax.plot(z_h_grid, H_med, color="tab:green", lw=2.2, label=f"{COSMOLOGY_MODEL} median fit")
    ax.set_ylabel(r"$H(z)$  [km s$^{-1}$ Mpc$^{-1}$]")
    ax.set_title(f"H(z) fit: joint {COSMOLOGY_MODEL} + SSC")
    ax.legend(fontsize=8.5, frameon=True)
    ax.grid(True, alpha=0.25)

    axr.axhline(0.0, color="black", lw=1.0, ls="--", alpha=0.75)
    axr.errorbar(z_o, H_res_o, yerr=sig_o, fmt="o", markersize=4.0, capsize=2.2, alpha=0.85)
    axr.errorbar(z_m, H_res_m, yerr=sig_m, fmt="s", markersize=4.0, capsize=2.2, alpha=0.85)
    axr.set_xlabel("Redshift z")
    axr.set_ylabel(r"$\Delta H$")
    axr.grid(True, alpha=0.25)

    H_res_all = np.r_[H_res_o, H_res_m]
    H_sig_all = np.r_[sig_o, sig_m]
    H_norm = H_res_all / H_sig_all
    print("H(z) residual diagnostics:")
    print(f"  residual mean        = {np.mean(H_res_all):.5f} km/s/Mpc")
    print(f"  residual RMS         = {np.sqrt(np.mean(H_res_all**2)):.5f} km/s/Mpc")
    print(f"  normalized RMS       = {np.sqrt(np.mean(H_norm**2)):.5f}")

    fig.tight_layout()
    path_hz = outdir / f"{safe_source}_joint_{mode_tag}_01_Hz_fit.png"
    fig.savefig(path_hz, dpi=300, bbox_inches="tight")
    plt.close(fig)
    saved["H(z)"] = str(path_hz)
    print(f"Saved joint H(z) relation plot to: {path_hz}")

    # ------------------------------------------------------------
    # 2) SNe Ia Hubble diagram + residual panel.
    # ------------------------------------------------------------
    z_sn = SN_DATA["zHD"].to_numpy(float)
    zhel_sn = SN_DATA["zHEL"].to_numpy(float)
    mu_obs = SN_DATA["m_b_corr"].to_numpy(float) - p_med["MB"]
    sigma_mu = SN_DATA["m_b_err"].to_numpy(float)
    z_sn_min_plot = 4.0e-3
    z_sn_max = min(float(np.nanmax(z_sn)) * 1.05, page_med.zmax * 0.995)
    z_sn_grid = np.linspace(z_sn_min_plot, max(z_sn_max, 0.02), 600)
    mu_med = page_med.mu(z_sn_grid)
    mu_th_data = page_med.mu_pantheon(z_sn, zhel_sn)
    mu_res = mu_obs - mu_th_data

    mu_curves = []
    for s in band_samples:
        cosmo_s, _ = split_joint_theta(s)
        sp = unpack_free_cosmo_theta(cosmo_s)
        try:
            mu_curves.append(_make_cosmology(sp).mu(z_sn_grid))
        except Exception:
            continue
    mu_curves = np.asarray(mu_curves, dtype=float)

    fig, (ax, axr) = plt.subplots(
        2,
        1,
        figsize=(8.4, 6.5),
        sharex=True,
        gridspec_kw={"height_ratios": [3.2, 1.05], "hspace": 0.04},
    )

    # Same SNe point/errorbar style as page_typeI_a5_only_SN_style_like_quasar.py.
    ax.errorbar(
        z_sn,
        mu_obs,
        yerr=sigma_mu,
        fmt="o",
        ms=3.0,
        elinewidth=1,
        capsize=1,
        alpha=0.5,
        color="tab:blue",
        ecolor="tab:blue",
        markeredgewidth=0.0,
        label="Pantheon+SHOES SNe" if False else "Pantheon+SH0ES SNe",
        rasterized=True,
    )

    if mu_curves.size > 0:
        mu_p16, mu_p84 = np.percentile(mu_curves, [16, 84], axis=0)
        mu_p025, mu_p975 = np.percentile(mu_curves, [2.5, 97.5], axis=0)
        print("SNe mu band width:")
        print(f"  1sigma median width = {np.median(mu_p84 - mu_p16):.5f} mag")
        print(f"  2sigma median width = {np.median(mu_p975 - mu_p025):.5f} mag")
        print(f"  1sigma max width    = {np.max(mu_p84 - mu_p16):.5f} mag")
        print(f"  2sigma max width    = {np.max(mu_p975 - mu_p025):.5f} mag")
        ax.fill_between(z_sn_grid, mu_p025, mu_p975, color="tab:orange", alpha=0.16,
                        linewidth=0, label=r"$2\sigma$ MCMC band")
        ax.fill_between(z_sn_grid, mu_p16, mu_p84, color="tab:orange", alpha=0.32,
                        linewidth=0, label=r"$1\sigma$ MCMC band")

    ax.plot(z_sn_grid, mu_med, color="black", lw=2.0, label=f"{COSMOLOGY_MODEL} median fit")
    ax.set_xscale("linear")
    ax.set_xlim(left=-0.1)
    ax.set_ylabel(r"Distance modulus $\mu$")
    ax.set_title(f"SNe Ia Hubble diagram: joint {COSMOLOGY_MODEL} + SSC")
    ax.legend(fontsize=8.0, frameon=True)
    ax.grid(True, alpha=0.25)

    axr.axhline(0.0, color="black", lw=1.0, ls="--", alpha=0.75)
    axr.errorbar(
        z_sn,
        mu_res,
        yerr=sigma_mu,
        fmt="o",
        ms=2.0,
        elinewidth=0.35,
        capsize=0,
        alpha=0.22,
        color="tab:blue",
        ecolor="tab:blue",
        markeredgewidth=0.0,
        rasterized=True,
    )
    axr.set_xscale("linear")
    axr.set_xlim(left=-0.1)
    axr.set_xlabel("Redshift z")
    axr.set_ylabel(r"$\Delta\mu$")
    axr.grid(True, alpha=0.25)

    print("SNe mu residual diagnostics:")
    print(f"  residual mean        = {np.mean(mu_res):.5f} mag")
    print(f"  residual RMS         = {np.sqrt(np.mean(mu_res**2)):.5f} mag")
    print(f"  normalized RMS       = {np.sqrt(np.mean((mu_res / sigma_mu)**2)):.5f}")

    fig.tight_layout()
    path_sn = outdir / f"{safe_source}_joint_{mode_tag}_02_SN_mu_fit.png"
    fig.savefig(path_sn, dpi=300, bbox_inches="tight")
    plt.close(fig)
    saved["SNe_mu"] = str(path_sn)
    print(f"Saved joint SNe relation plot to: {path_sn}")

    # ------------------------------------------------------------
    # 3) Quasar Eq. (10): predicted versus observed log F_X.
    # ------------------------------------------------------------
    if bool(COSMO_CONFIG.get("uses_qso", False)):
        qso_cache = QSO_DATA.attrs["qso_cache"]
        fx_obs = qso_cache["logF_X"]
        fx_th = quasar_model_logfx(
            qso_cache,
            page_med,
            beta=p_med["beta"],
            gamma=p_med["gamma"],
            alpha=p_med["alpha"],
            config=COSMO_CONFIG,
        )

        # Observational errors for the predicted-vs-observed flux plot.
        # x = predicted log F_X from Eq. (10); its point-wise observational
        # uncertainty mainly comes from log F_UV through gamma*logF_UV.
        # y = observed log F_X; its observational uncertainty is sigma_logF_X.
        fx_xerr = np.abs(p_med["gamma"]) * qso_cache["sigma_logF_UV"]
        fx_yerr = qso_cache["sigma_logF_X"]

        lo = float(min(np.nanmin(fx_obs - fx_yerr), np.nanmin(fx_th - fx_xerr)))
        hi = float(max(np.nanmax(fx_obs + fx_yerr), np.nanmax(fx_th + fx_xerr)))
        pad = 0.08 * (hi - lo) if hi > lo else 0.1

        fig, ax = plt.subplots(figsize=(6.4, 6.2))
        ax.errorbar(
            fx_th,
            fx_obs,
            xerr=fx_xerr,
            yerr=fx_yerr,
            fmt="o",
            ms=1.3,
            elinewidth=0.80,
            capsize=1.2,
            capthick=0.80,
            alpha=0.5,
            color="tab:blue",
            ecolor="tab:blue",
            label="Quasars",
            rasterized=True,
            zorder=2,
        )
        ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], ls="--", lw=1.9,
                color="tab:blue", label="1:1", zorder=3)
        ax.set_xlabel(r"Predicted $\log F_X$")
        ax.set_ylabel(r"Observed $\log F_X$")
        ax.set_title(f"Quasar flux relation: joint {COSMOLOGY_MODEL} + SSC")
        ax.set_xlim(lo - pad, hi + pad)
        ax.set_ylim(lo - pad, hi + pad)
        ax.legend(fontsize=8.5, frameon=True)
        fig.tight_layout()
        path_qso = outdir / f"{safe_source}_joint_{mode_tag}_03_quasar_logFX_pred_vs_obs.png"
        fig.savefig(path_qso, dpi=300, bbox_inches="tight")
        plt.close(fig)
        saved["quasar_pred_vs_obs"] = str(path_qso)
        print(f"Saved joint quasar relation plot to: {path_qso}")

        # ------------------------------------------------------------
        # 4) Redshift-corrected 3D quasar luminosity relation + residual panel.
        # ------------------------------------------------------------
        z_qso = qso_cache["z"]
        logFUV = qso_cache["logF_UV"]
        sigma_fx = qso_cache["sigma_logF_X"]
        sigma_fuv = qso_cache["sigma_logF_UV"]
        dL_mpc_med = page_med.dL(z_qso)
        dL_cm_med = dL_mpc_med * MPC_TO_CM
        log_4pi_dL2_med = np.log10(4.0 * np.pi * dL_cm_med**2)
        logLUV = logFUV + log_4pi_dL2_med
        logLX = fx_obs + log_4pi_dL2_med

        a_bar_med = float(COSMO_CONFIG.get("a_bar", 5.0))
        alpha_med = float(p_med["alpha"])
        beta_med = float(p_med["beta"])
        gamma_med = float(p_med["gamma"])
        delta_med = float(p_med["delta"])
        logLX_prime = logLX - alpha_med * np.log(a_bar_med + z_qso)

        x_lo = float(np.nanmin(logLUV))
        x_hi = float(np.nanmax(logLUV))
        x_pad = 0.08 * (x_hi - x_lo) if x_hi > x_lo else 0.1
        x_grid_lum = np.linspace(x_lo - x_pad, x_hi + x_pad, 300)

        lum_curves = []
        for s in band_samples:
            cosmo_s, _ = split_joint_theta(s)
            sp = unpack_free_cosmo_theta(cosmo_s)
            try:
                beta_s = float(sp["beta"])
                gamma_s = float(sp["gamma"])
                if np.isfinite(beta_s) and np.isfinite(gamma_s):
                    lum_curves.append(beta_s + gamma_s * x_grid_lum)
            except Exception:
                continue
        lum_curves = np.asarray(lum_curves, dtype=float)

        y_med_lum = beta_med + gamma_med * x_grid_lum
        y_med_data = beta_med + gamma_med * logLUV
        lum_res = logLX_prime - y_med_data
        finite_y = np.r_[logLX_prime[np.isfinite(logLX_prime)], y_med_lum[np.isfinite(y_med_lum)]]
        y_lo = float(np.nanmin(finite_y))
        y_hi = float(np.nanmax(finite_y))
        y_pad = 0.08 * (y_hi - y_lo) if y_hi > y_lo else 0.1

        fig, (ax, axr) = plt.subplots(
            2,
            1,
            figsize=(6.8, 7.0),
            sharex=True,
            gridspec_kw={"height_ratios": [3.2, 1.05], "hspace": 0.04},
        )

        # Observational uncertainties in the luminosity plane.
        # The luminosities are built as
        #   logL_UV = logF_UV + log10(4 pi d_L^2)
        #   logL_X' = logF_X + log10(4 pi d_L^2) - alpha ln(a_bar + z)
        # For the plotted data-point error bars we propagate only the measured
        # flux uncertainties. The PAge/alpha posterior uncertainty is already
        # represented by the 1sigma/2sigma credible bands of the fitted relation.
        sigma_logLUV = sigma_fuv
        sigma_logLX_prime = sigma_fx
        sigma_lum_res_obs = np.sqrt(sigma_fx**2 + gamma_med**2 * sigma_fuv**2)

        ax.errorbar(
            logLUV,
            logLX_prime,
            xerr=sigma_logLUV,
            yerr=sigma_logLX_prime,
            fmt="o",
            ms=2.0,
            elinewidth=0.8,
            capsize=1,
            alpha=0.45,
            color="tab:blue",
            ecolor="tab:blue",
            markeredgewidth=0.0,
            label="Quasars",
            rasterized=True,
        )

        if lum_curves.size > 0:
            y_2lo, y_2hi = np.percentile(lum_curves, [2.5, 97.5], axis=0)
            y_1lo, y_1hi = np.percentile(lum_curves, [16.0, 84.0], axis=0)
            print("Quasar 3D luminosity-relation band width:")
            print(f"  1sigma median width = {np.median(y_1hi - y_1lo):.5f} dex")
            print(f"  2sigma median width = {np.median(y_2hi - y_2lo):.5f} dex")
            print(f"  1sigma max width    = {np.max(y_1hi - y_1lo):.5f} dex")
            print(f"  2sigma max width    = {np.max(y_2hi - y_2lo):.5f} dex")
            ax.fill_between(x_grid_lum, y_2lo, y_2hi, color="tab:blue", alpha=0.13,
                            linewidth=0, label=r"2$\sigma$ credible band")
            ax.fill_between(x_grid_lum, y_1lo, y_1hi, color="tab:blue", alpha=0.28,
                            linewidth=0, label=r"1$\sigma$ credible band")

        ax.plot(x_grid_lum, y_med_lum, color="black", lw=2.0, label="3-Dimension")
        ax.set_ylabel(r"$\log L_X^\prime$")
        ax.set_title(f"Quasar redshift-corrected luminosity relation: joint {COSMOLOGY_MODEL} + SSC")
        ax.set_xlim(x_lo - x_pad, x_hi + x_pad)
        ax.set_ylim(y_lo - y_pad, y_hi + y_pad)
        ax.legend(fontsize=8.5, frameon=True, loc="best")
        ax.grid(True, alpha=0.25)

        axr.axhline(0.0, color="black", lw=1.0, ls="--", alpha=0.75)
        axr.errorbar(
            logLUV,
            lum_res,
            yerr=sigma_lum_res_obs,
            fmt="o",
            ms=2.0,
            elinewidth=0.35,
            capsize=0,
            alpha=0.22,
            color="tab:blue",
            ecolor="tab:blue",
            markeredgewidth=0.0,
            rasterized=True,
        )
        axr.set_xlabel(r"$\log L_{\rm UV}$")
        axr.set_ylabel(r"$\Delta\log L_X^\prime$")
        axr.grid(True, alpha=0.25)

        var_qso = delta_med**2 + sigma_fx**2 + gamma_med**2 * sigma_fuv**2
        std_res = lum_res / np.sqrt(var_qso)
        print("Quasar 3D luminosity-relation residual diagnostics:")
        print(f"  residual mean        = {np.mean(lum_res):.5f} dex")
        print(f"  residual RMS         = {np.sqrt(np.mean(lum_res**2)):.5f} dex")
        print(f"  normalized RMS       = {np.sqrt(np.mean(std_res**2)):.5f}")

        fig.tight_layout()
        path_qso_lum = outdir / f"{safe_source}_joint_{mode_tag}_04_quasar_luminosity_relation_3d_1sigma_2sigma.png"
        fig.savefig(path_qso_lum, dpi=300, bbox_inches="tight")
        plt.close(fig)
        saved["quasar_luminosity_relation_3d"] = str(path_qso_lum)
        print(f"Saved joint quasar 3D luminosity relation plot to: {path_qso_lum}")

    return saved

def main():
    global HZ_DATA, SN_DATA, QSO_DATA, SED_DATA
    np.random.seed(RANDOM_SEED_JOINT)
    rng = np.random.default_rng(RANDOM_SEED_JOINT)

    print("\nLoading H(z), SNe, quasar and SED data...")
    HZ_DATA = load_hz()
    SN_DATA = load_sn()
    QSO_DATA = load_quasar()
    SED_DATA = load_sed_data(sed_path)

    print(
        "Synchrotron self-absorption enabled = "
        f"{USE_SYNCHROTRON_SELF_ABSORPTION}"
    )

    if USE_EBL_ATTENUATION:
        redshift_step, ebl_integration, n_mu = _exact_ebl_settings()
        print("Using direct exact S21 EBL calculation:")
        print("  interpolation/emulator = disabled")
        print(f"  source redshift = {REDSHIFT:g}")
        print(f"  exact profile = {EXACT_EBL_PROFILE}")
        print(f"  exact engine = {EXACT_EBL_ENGINE}")
        print(f"  redshift_step = {redshift_step:g}")
        print(f"  ebl_integration = {ebl_integration}")
        print(f"  n_mu = {n_mu}")
        print(f"  minimum exact EBL energy = {EXACT_EBL_MIN_ENERGY_TEV:g} TeV")
        print(f"  exact cache size = {EXACT_EBL_CACHE_SIZE}")
        print(
            "  propagate S21 physical uncertainty = "
            f"{PROPAGATE_S21_PHYSICAL_UNCERTAINTY}"
        )
        if PROPAGATE_S21_PHYSICAL_UNCERTAINTY:
            print(f"  S21 uncertainty mode = {S21_UNCERTAINTY_MODE}")
        print("  completeness nuisance = A_comp = 1 + delta_comp")
        print(
            "  delta_comp prior = Uniform"
            f"{COMPLETENESS_DELTA_BOUNDS}"
        )
    else:
        print("S21 EBL attenuation is disabled.")

    print(f"\nAll {COSMOLOGY_MODEL}, cosmology/quasar, SSC, and completeness parameters are sampled.")

    print("\nSampled joint parameters:")
    for name, val, lo, hi in zip(JOINT_PARAM_NAMES, JOINT_INIT, JOINT_LOWER, JOINT_UPPER):
        print(f"  {name:<20s} init={val: .6g}  [{lo: .6g}, {hi: .6g}]")

    initial_theta = repair_joint_theta(JOINT_INIT)
    lp0 = log_probability_joint(initial_theta)
    print(f"\nInitial joint log posterior = {lp0}")
    if not np.isfinite(lp0):
        print("Initial point is invalid; trying small random search around prior center...")
        for _ in range(MAX_INITIAL_RANDOM_TRIALS):
            trial = rng.uniform(JOINT_LOWER, JOINT_UPPER)
            trial = repair_joint_theta(trial)
            lp = log_probability_joint(trial)
            if np.isfinite(lp):
                initial_theta = trial
                lp0 = lp
                print("Using random finite initial point.")
                break
        else:
            raise RuntimeError("Could not find finite joint initial point.")

    if RUN_AUTOMATED_NELDERMEAD_PREFIT:
        theta_before_nm = initial_theta.copy()
        initial_theta_nm = automated_sed_neldermead_prefit(
            initial_theta,
            AUTO_NM_N_RUNS,
        )
        lp_nm = log_probability_joint(initial_theta_nm)
        print(f"\nJoint log posterior after automated SED Nelder-Mead prefit = {lp_nm}")
        if np.isfinite(lp_nm):
            initial_theta = initial_theta_nm
            lp0 = lp_nm
        else:
            warnings.warn(
                "Automated SED Nelder-Mead returned a non-finite joint posterior; "
                "falling back to the pre-Nelder-Mead initial centre."
            )
            initial_theta = theta_before_nm

    if SHOW_INTERACTIVE_PREFIT_GUI:
        print("\nInteractive parameter tuning is enabled.")
        initial_theta = interactive_joint_prefit_gui(initial_theta)
        lp0 = log_probability_joint(initial_theta)
        print("\nInitial centre after GUI:")
        for name, val in zip(JOINT_PARAM_NAMES, initial_theta):
            print(f"  {name:<20s} = {val:.6g}")
        print(f"GUI joint log posterior = {lp0}")
        if not np.isfinite(lp0):
            raise RuntimeError("GUI returned a non-finite joint likelihood point. Move sliders back into a valid region.")

    # Ensure the exact 15-bin reference response is built in the parent process
    # before multiprocessing workers are created.  On repeated calls this is a
    # cache hit and adds no extra EBL integration.
    if (
        USE_EBL_ATTENUATION
        and PROPAGATE_S21_PHYSICAL_UNCERTAINTY
        and S21_UNCERTAINTY_MODE == "reference_fractional"
    ):
        cosmo_initial, _ = split_joint_theta(initial_theta)
        p_initial = unpack_free_cosmo_theta(cosmo_initial)
        page_initial = _make_cosmology(p_initial)
        _tau_ref, _sigma_tau_ref = evaluate_exact_s21_tau_and_uncertainty(
            page_initial,
            np.asarray(SED_DATA["x_measure"], dtype=float) / 1.0e12,
            float(REDSHIFT),
        )
        print(
            "Primed S21 physical-uncertainty reference: "
            f"max sigma_tau={np.max(_sigma_tau_ref):.4g}"
        )

    print(f"\nSampling configuration: QUICK_TEST={QUICK_TEST}", flush=True)
    print(f"  ndim={NDIM_JOINT}, nwalkers={N_WALKERS}, burn={N_BURN}, steps={N_STEPS}, thin={THIN}", flush=True)
    joint_processes = max(1, min(int(NPROCESSES), int(cpu_count() or 1), int(N_WALKERS)))
    if joint_processes > 1:
        print(f"  initialization and MCMC = {joint_processes} processes", flush=True)
        pool_started = time.perf_counter()
        with Pool(
            processes=joint_processes,
            initializer=_init_joint_worker,
            initargs=(
                HZ_DATA,
                SN_DATA,
                QSO_DATA,
                SED_DATA,
                dict(_S21_UNCERTAINTY_REFERENCE_CACHE),
            ),
        ) as pool:
            print(f"[Pool] created in {time.perf_counter() - pool_started:.1f}s", flush=True)
            sampler = _sample_joint(
                initial_theta, rng, pool=pool, init_batch_size=joint_processes,
            )
    else:
        print("  initialization and MCMC = 1 process", flush=True)
        sampler = _sample_joint(initial_theta, rng)

    flat_samples = sampler.get_chain(discard=0, thin=THIN, flat=True)
    flat_log_prob = sampler.get_log_prob(discard=0, thin=THIN, flat=True)

    if flat_samples.ndim != 2 or flat_samples.shape[1] != NDIM_JOINT:
        raise RuntimeError(
            f"The production posterior does not contain the complete {NDIM_JOINT}-dimensional "
            f"sample vector: flat_samples.shape={flat_samples.shape}, "
            f"NDIM_JOINT={NDIM_JOINT}."
        )
    if JOINT_PARAM_NAMES != EXPECTED_ALL_SAMPLED_PARAM_NAMES:
        raise RuntimeError(
            "Joint parameter names changed before posterior output/corner plotting."
        )
    if flat_log_prob.ndim != 1 or flat_log_prob.shape[0] != flat_samples.shape[0]:
        raise RuntimeError(
            "Posterior samples and log-probability arrays are inconsistent: "
            f"samples={flat_samples.shape}, log_prob={flat_log_prob.shape}."
        )

    acceptance_fraction = float(np.mean(sampler.acceptance_fraction))
    imax = int(np.argmax(flat_log_prob))
    best_theta = flat_samples[imax]
    best_logp = float(flat_log_prob[imax])
    comp_best = log_likelihood_components_joint(best_theta)

    mode_tag = "quick" if QUICK_TEST else "mcmc"
    # Single-source outputs are written beside this source's SED CSV.
    outdir = Path(sed_path).expanduser().resolve().parent
    outdir.mkdir(parents=True, exist_ok=True)
    safe_source = SOURCE_NAME.replace("/", "_")

    contribution_df = build_residual_contribution_table(comp_best, HZ_DATA, SN_DATA, QSO_DATA, SED_DATA)
    contribution_csv = outdir / f"{safe_source}_joint_{mode_tag}_chi2_contributions.csv"
    if WRITE_SUPPLEMENTARY_FILES:
        contribution_df.to_csv(contribution_csv, index=False)

    joint_fit_statistics_df, sed_fit_statistics_df, fit_statistics_df = (
        build_map_fit_statistics_tables(
            comp_best,
            best_log_probability=best_logp,
            hz=HZ_DATA,
            sn=SN_DATA,
            qso=QSO_DATA,
            sed_data=SED_DATA,
        )
    )
    joint_fit_statistics_csv = (
        outdir / f"{safe_source}_joint_{mode_tag}_joint_fit_statistics.csv"
    )
    sed_fit_statistics_csv = (
        outdir / f"{safe_source}_joint_{mode_tag}_sed_fit_statistics.csv"
    )
    fit_statistics_csv = (
        outdir / f"{safe_source}_joint_{mode_tag}_fit_statistics_all.csv"
    )
    if WRITE_SUPPLEMENTARY_FILES:
        joint_fit_statistics_df.to_csv(joint_fit_statistics_csv, index=False)
    if WRITE_SUPPLEMENTARY_FILES:
        sed_fit_statistics_df.to_csv(sed_fit_statistics_csv, index=False)
    fit_statistics_df.to_csv(fit_statistics_csv, index=False)

    # Preserve the historical full chain-column order for downstream analysis.
    # t0, H0 and q0 are now genuine MCMC dimensions rather than constant columns.
    expanded_samples = np.vstack([
        expand_joint_theta_for_output(theta)
        for theta in flat_samples
    ])
    chain_df = pd.DataFrame(expanded_samples, columns=OUTPUT_PARAM_NAMES)
    chain_df["log_probability"] = flat_log_prob
    chain_file = outdir / f"{safe_source}_joint_{mode_tag}_chain.csv"
    chain_df.to_csv(chain_file, index=False)

    # Propagate the complete posterior through the requested SSC derived
    # physical quantities. Percentiles are therefore percentiles of each
    # nonlinear derived quantity, not quantities recomputed from parameter medians.
    sed_start = len(COSMO_PARAM_NAMES)
    sed_stop = sed_start + len(SED_PARAM_NAMES)
    posterior_sed_samples = flat_samples[:, sed_start:sed_stop]
    derived_posterior = compute_derived_physical_quantities_for_samples(
        posterior_sed_samples
    )
    derived_map = compute_derived_physical_quantities(
        best_theta[sed_start:sed_stop]
    )

    summary_rows = []
    for name in FIXED_PAGE_PARAM_NAMES:
        fixed_value = float(FIXED_PAGE_PARAMETERS[name])
        summary_rows.append({
            "parameter": name,
            "status": "fixed",
            "p16": fixed_value,
            "median": fixed_value,
            "p84": fixed_value,
            "err_minus": 0.0,
            "err_plus": 0.0,
            "MAP": fixed_value,
        })

    for j, name in enumerate(JOINT_PARAM_NAMES):
        p16, p50, p84 = np.percentile(
            flat_samples[:, j],
            [16, 50, 84],
        )
        summary_rows.append({
            "parameter": name,
            "status": "sampled",
            "p16": float(p16),
            "median": float(p50),
            "p84": float(p84),
            "err_minus": float(p50 - p16),
            "err_plus": float(p84 - p50),
            "MAP": float(best_theta[j]),
        })

    for name in DERIVED_PHYSICAL_QUANTITY_NAMES:
        values = np.asarray(
            derived_posterior[name],
            dtype=float,
        )
        p16, p50, p84 = np.percentile(
            values,
            [16, 50, 84],
        )
        summary_rows.append({
            "parameter": name,
            "status": "derived_physical_quantity",
            "p16": float(p16),
            "median": float(p50),
            "p84": float(p84),
            "err_minus": float(p50 - p16),
            "err_plus": float(p84 - p50),
            "MAP": float(derived_map[name]),
        })

    summary_df = pd.DataFrame(summary_rows)
    summary_csv = (
        outdir
        / f"{safe_source}_joint_{mode_tag}_fit_parameter_summary.csv"
    )
    summary_df.to_csv(summary_csv, index=False)

    # The fit_parameter_summary CSV is the sole parameter-summary export.

    plot_file = None
    sy_peak = {"valid": False}
    ss_peak = {"valid": False}
    if MAKE_SED_PLOT:
        plot_file, sy_peak, ss_peak = save_joint_sed_plot(best_theta, outdir, mode_tag)

    if MAKE_CORNER_PLOT:
        corner_file = outdir / f"{safe_source}_joint_{mode_tag}_corner.png"

        # Do not slice out any parameter dimension: the joint corner receives
        # the complete N_posterior x 18 production-posterior matrix.
        joint_corner_samples = flat_samples[:, :NDIM_JOINT]
        if joint_corner_samples.shape != flat_samples.shape:
            raise RuntimeError(
                "Unexpected posterior slicing before the joint corner plot: "
                f"full={flat_samples.shape}, corner={joint_corner_samples.shape}."
            )

        corner_parameter_manifest = outdir / (
            f"{safe_source}_joint_{mode_tag}_corner_parameters.csv"
        )
        if WRITE_SUPPLEMENTARY_FILES:
            pd.DataFrame({
                "corner_index": np.arange(NDIM_JOINT, dtype=int),
                "parameter": EXPECTED_ALL_SAMPLED_PARAM_NAMES,
                "status": ["sampled"] * NDIM_JOINT,
            }).to_csv(corner_parameter_manifest, index=False)

        print(
            f"Drawing joint corner from the complete {NDIM_JOINT}-dimensional posterior: "
            f"samples={joint_corner_samples.shape[0]}, dimensions={joint_corner_samples.shape[1]}; "
            "parameters=" + ", ".join(EXPECTED_ALL_SAMPLED_PARAM_NAMES),
            flush=True,
        )
        plot_joint_kde_corner(
            joint_corner_samples,
            EXPECTED_ALL_SAMPLED_PARAM_NAMES,
            corner_file,
            legend_label=f"Joint MCMC — all {joint_corner_samples.shape[1]} parameters",
        )

        # Exact standalone SSC corner content and style: use only the eight SED
        # parameters, in the same order as ssc_sed_emcee_mcmc_可视化.py.
        sed_corner_file = outdir / f"{safe_source}_joint_{mode_tag}_sed_corner.png"
        sed_offset = len(COSMO_PARAM_NAMES)
        plot_sed_kde_corner(
            flat_samples[:, sed_offset:sed_offset + len(SED_PARAM_NAMES)],
            SED_PARAM_NAMES,
            sed_corner_file,
            title=f"{SOURCE_NAME} SSC posterior",
        )

    relation_plot_files = save_joint_relation_plots(best_theta, flat_samples, outdir, mode_tag)

    results_file = outdir / f"{safe_source}_joint_{mode_tag}_results.txt"
    with open(results_file, "w", encoding="utf-8") as f:
        f.write(f"Free {COSMOLOGY_MODEL} Type-I + H(z) + SNe + quasar + SYN(SSA)+SSC×EBL SED + direct exact S21 EBL analysis\n")
        f.write("=" * 100 + "\n")
        f.write(f"Source: {SOURCE_NAME}\n")
        f.write(f"REDSHIFT = {REDSHIFT}\n")
        f.write("OBSERVED_SED_FIT_RANGE_RESTRICTED = False\n")
        f.write(f"N_SED_MEASURED_POINTS_FITTED = {len(SED_DATA['x_measure'])}\n")
        f.write(f"N_SED_UPPER_LIMITS_RETAINED = {len(SED_DATA['x_upper'])}\n")
        f.write(f"QUICK_TEST = {QUICK_TEST}\n")
        f.write("PAGE_PARAMETERS_SAMPLED = True\n")
        for fixed_name in FIXED_PAGE_PARAM_NAMES:
            f.write(
                f"FIXED_{fixed_name} = "
                f"{FIXED_PAGE_PARAMETERS[fixed_name]:.12g}\n"
            )
        f.write(
            "PROPAGATE_S21_PHYSICAL_UNCERTAINTY = "
            f"{PROPAGATE_S21_PHYSICAL_UNCERTAINTY}\n"
        )
        f.write(f"S21_UNCERTAINTY_MODE = {S21_UNCERTAINTY_MODE}\n")
        f.write("COMPLETENESS_MODEL = A_comp = 1 + delta_comp\n")
        f.write(
            "COMPLETENESS_PRIOR = Uniform"
            f"{COMPLETENESS_DELTA_BOUNDS}\n"
        )
        f.write(f"COMPLETENESS_DELTA_BOUNDS = {COMPLETENESS_DELTA_BOUNDS}\n")
        f.write(
            "USE_SYNCHROTRON_SELF_ABSORPTION = "
            f"{USE_SYNCHROTRON_SELF_ABSORPTION}\n"
        )
        f.write(f"USE_EBL_ATTENUATION = {USE_EBL_ATTENUATION}\n")
        f.write("EBL_EVALUATION_MODE = direct_exact_no_interpolation\n")
        f.write(f"EXACT_EBL_PROFILE = {EXACT_EBL_PROFILE}\n")
        f.write(f"EXACT_EBL_ENGINE = {EXACT_EBL_ENGINE}\n")
        f.write(f"EXACT_EBL_SETTINGS = {EXACT_EBL_SETTINGS}\n")
        f.write(f"EXACT_EBL_MIN_ENERGY_TEV = {EXACT_EBL_MIN_ENERGY_TEV}\n")
        f.write(f"EXACT_EBL_CACHE_SIZE = {EXACT_EBL_CACHE_SIZE}\n")
        f.write(f"EBL_TAU_SCALE = {EBL_TAU_SCALE}\n")
        f.write(f"Mean acceptance fraction = {acceptance_fraction:.6f}\n")
        f.write(f"MAP log posterior = {best_logp:.8e}\n")
        f.write("\nLikelihood components at MAP\n")
        f.write("-" * 100 + "\n")
        for k, v in comp_best.items():
            f.write(f"{k:<30s} {v}\n")
        f.write("\nResidual-only chi-square contributions at MAP\n")
        f.write("-" * 100 + "\n")
        f.write(f"{'dataset':<22s} {'chi2':>15s} {'n_data':>10s} {'chi2/N':>15s} {'fraction':>15s}\n")
        for _, row in contribution_df.iterrows():
            f.write(
                f"{str(row['dataset']):<22s} "
                f"{row['chi2']:15.8g} "
                f"{row['n_data']:10.0f} "
                f"{row['chi2_per_point']:15.8g} "
                f"{row['fraction_of_residual_chi2']:15.8g}\n"
            )
        f.write("\nNote: chi2_total_residual_only is a diagnostic sum of residual terms, not necessarily -2 ln L.\n")

        f.write("\nLikelihood and model-selection statistics at MAP\n")
        f.write("-" * 150 + "\n")
        write_fit_statistics_text_table(f, fit_statistics_df)
        f.write(
            "\nNotes:\n"
            "  1. reduced_chi_square_MAP = residual chi2 / (N-k).\n"
            "  2. AIC/AICc/BIC use the sampling log-likelihood, not the posterior.\n"
            "     H(z) and SNe omit fixed Gaussian normalization constants; quasars retain their lognorm.\n"
            "     All rows use the same joint MAP sample, not independent component fits.\n"
            "     Component N-k and information criteria are descriptive diagnostics.\n"
            "     Hz_only/SNe_only/QSO_only log_probability equals lnL (box priors contribute zero).\n"
            "  3. AIC_chi2_only_MAP and BIC_chi2_only_MAP in the CSV files are diagnostics only.\n"
            "  4. Use the SED_only row to compare M0/M1/M2 when their non-SED likelihood blocks are identical.\n"
            "  5. Use the joint_total row when comparing complete joint models.\n"
        )

        f.write("\nPosterior parameter summary\n")
        f.write("-" * 100 + "\n")
        f.write(f"{'parameter':<22s} {'status':<10s} {'median':>15s} {'err_minus':>15s} {'err_plus':>15s} {'MAP':>15s}\n")
        for row in summary_rows:
            f.write(
                f"{row['parameter']:<22s} {row['status']:<10s} "
                f"{row['median']:15.8g} {row['err_minus']:15.8g} "
                f"{row['err_plus']:15.8g} {row['MAP']:15.8g}\n"
            )
        if sy_peak.get("valid") and ss_peak.get("valid"):
            f.write("\nMAP component peak diagnostics\n")
            f.write("-" * 100 + "\n")
            f.write(f"nu_syn_peak_Hz = {sy_peak['nu_peak']:.8e}\n")
            f.write(f"F_peak_syn = {sy_peak['nuFnu_peak']:.8e} erg cm^-2 s^-1\n")
            f.write(f"nu_ssc_peak_Hz = {ss_peak['nu_peak']:.8e}\n")
            f.write(f"F_peak_ssc = {ss_peak['nuFnu_peak']:.8e} erg cm^-2 s^-1\n")
            f.write(f"F_peak_ssc_over_F_peak_syn = {ss_peak['nuFnu_peak'] / sy_peak['nuFnu_peak']:.8e}\n")
        f.write(f"\nSaved chain CSV: {chain_file}\n")
        f.write(f"Saved fit-parameter summary CSV: {summary_csv}\n")
        if WRITE_SUPPLEMENTARY_FILES:
            f.write(f"Saved chi-square contribution CSV: {contribution_csv}\n")
        if WRITE_SUPPLEMENTARY_FILES:
            f.write(f"Saved joint fit-statistics CSV: {joint_fit_statistics_csv}\n")
        if WRITE_SUPPLEMENTARY_FILES:
            f.write(f"Saved SED-only fit-statistics CSV: {sed_fit_statistics_csv}\n")
        f.write(f"Saved combined fit-statistics CSV: {fit_statistics_csv}\n")
        if plot_file is not None:
            f.write(f"Saved SED plot: {plot_file}\n")
        if relation_plot_files:
            f.write("\nSaved relation plots\n")
            f.write("-" * 100 + "\n")
            for label, path in relation_plot_files.items():
                f.write(f"{label:<24s} {path}\n")

    print("\nJoint MCMC complete.")
    print(f"Mean acceptance fraction = {acceptance_fraction:.3f}")
    print(f"MAP log posterior = {best_logp:.3f}")
    if comp_best.get("valid", False):
        print("MAP likelihood components:")
        for key in ["lnL_cosmo_total", "lnL_sed", "lnL_total", "minus2lnL_total", "D_L_sed_Gpc", "log10_R", "R_b_cm", "tau_max_sed", "transmission_min_sed"]:
            if key in comp_best:
                print(f"  {key:<28s} = {comp_best[key]}")

        print("\nResidual-only chi-square contributions at MAP:")
        print(f"  {'dataset':<22s} {'chi2':>12s} {'N':>8s} {'chi2/N':>12s} {'fraction':>12s}")
        for _, row in contribution_df.iterrows():
            print(
                f"  {str(row['dataset']):<22s} "
                f"{row['chi2']:12.4g} "
                f"{row['n_data']:8.0f} "
                f"{row['chi2_per_point']:12.4g} "
                f"{row['fraction_of_residual_chi2']:12.4g}"
            )
        print("  Note: total_residual_only is diagnostic and is not necessarily equal to -2 ln L.")

        print("\nLikelihood and model-selection statistics at MAP:")
        print(
            f"  {'scope':<14s} {'N':>7s} {'k':>5s} {'dof':>7s} "
            f"{'chi2':>14s} {'chi2/dof':>12s} {'lnL':>14s} "
            f"{'-2lnL':>14s} {'AIC':>14s} {'AICc':>14s} {'BIC':>14s}"
        )
        for _, row in fit_statistics_df.iterrows():
            print(
                f"  {str(row['scope']):<14s} "
                f"{int(row['N_data']):7d} "
                f"{int(row['N_free_parameters']):5d} "
                f"{int(row['degrees_of_freedom']):7d} "
                f"{float(row['chi_square_MAP']):14.7g} "
                f"{float(row['reduced_chi_square_MAP']):12.7g} "
                f"{float(row['log_likelihood_MAP']):14.7g} "
                f"{float(row['minus2_log_likelihood_MAP']):14.7g} "
                f"{float(row['AIC_MAP']):14.7g} "
                f"{float(row['AICc_MAP']):14.7g} "
                f"{float(row['BIC_MAP']):14.7g}"
            )
        print("  Use SED_only for M0/M1/M2 comparisons when the other likelihood blocks are unchanged.")
    if sy_peak.get("valid") and ss_peak.get("valid"):
        print("\nMAP component peak diagnostics:")
        print(f"  F_peak_syn = {sy_peak['nuFnu_peak']:.6e} erg cm^-2 s^-1")
        print(f"  F_peak_ssc = {ss_peak['nuFnu_peak']:.6e} erg cm^-2 s^-1")
        print(f"  F_peak_ssc / F_peak_syn = {ss_peak['nuFnu_peak'] / sy_peak['nuFnu_peak']:.6e}")
    print(f"\nSaved results: {results_file}")
    print(f"Saved chain: {chain_file}")
    print(f"Saved fit-parameter summary: {summary_csv}")
    if WRITE_SUPPLEMENTARY_FILES:
        print(f"Saved chi-square contributions: {contribution_csv}")
    if WRITE_SUPPLEMENTARY_FILES:
        print(f"Saved joint fit statistics: {joint_fit_statistics_csv}")
    if WRITE_SUPPLEMENTARY_FILES:
        print(f"Saved SED-only fit statistics: {sed_fit_statistics_csv}")
    print(f"Saved combined fit statistics: {fit_statistics_csv}")


# ============================================================
# 13. Batch launcher: up to 80 source-isolated exact-S21 fits
# ============================================================
# Each ThreadPoolExecutor worker supervises one independent Python subprocess.
# The subprocess runs this same file with source-specific SED path, redshift,
# source name, and class.  Internal MCMC multiprocessing is disabled in batch
# workers to avoid nested oversubscription.

# Batch execution is disabled: this script always fits the one source defined above.
RUN_BATCH_FROM_EXCEL = False
BATCH_WORKER_ENV = "PAGE_S21_BATCH_WORKER"
SOURCE_LIST_XLSX = Path(
    os.environ.get("SOURCE_LIST_XLSX", "high-red-shift-332.xlsx")
).expanduser()
SED_DATA_ROOT = Path(
    os.environ.get(
        "SED_DATA_ROOT",
        "/home/lthpc/idea_xiang/fangan2/High_z_sed_data",
    )
).expanduser()
try:
    JOINT_BATCH_MAX_WORKERS = int(
        os.environ.get(
            "JOINT_BATCH_MAX_WORKERS",
            os.environ.get("SSC_BATCH_MAX_WORKERS", "80"),
        )
    )
except ValueError:
    JOINT_BATCH_MAX_WORKERS = 80
JOINT_BATCH_MAX_WORKERS = max(1, JOINT_BATCH_MAX_WORKERS)
SKIP_EXISTING_COMPLETED_FITS = os.environ.get(
    "SKIP_EXISTING_COMPLETED_FITS", "1"
).strip().lower() not in {"0", "false", "no"}


def _batch_clean_text(value) -> str:
    if pd.isna(value):
        return ""
    return str(value).strip()


def _batch_pick_redshift_column(df: pd.DataFrame) -> str | None:
    for column in ["Best_Redshift", "Redshift", "redshift", "z", "Z"]:
        if column in df.columns:
            return column
    for column in df.columns:
        lowered = str(column).lower()
        if "redshift" in lowered or lowered == "z":
            return column
    return None


def _batch_pick_class_column(df: pd.DataFrame) -> str | None:
    for column in ["SOURCE_CLASS", "Source_Class", "Class", "class", "Type", "type"]:
        if column in df.columns:
            return column
    return None


def _batch_resolve_source_list_xlsx() -> Path:
    candidates = [
        SOURCE_LIST_XLSX,
        Path.cwd() / SOURCE_LIST_XLSX.name,
        Path(__file__).resolve().parent / SOURCE_LIST_XLSX.name,
        SED_DATA_ROOT.parent / SOURCE_LIST_XLSX.name,
    ]
    seen: set[Path] = set()
    for candidate in candidates:
        candidate = candidate.expanduser().resolve()
        if candidate in seen:
            continue
        seen.add(candidate)
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        f"Cannot find {SOURCE_LIST_XLSX.name}. Set SOURCE_LIST_XLSX=/path/to/file.xlsx "
        "or place it next to this script / SED_DATA_ROOT parent."
    )


def _joint_expected_output_files(
    source_folder: Path,
    safe_source: str,
) -> dict[str, Path]:
    mode_tag = "quick" if QUICK_TEST else "mcmc"
    outdir = source_folder
    products = {
        "results_file": outdir / f"{safe_source}_joint_{mode_tag}_results.txt",
        "chain_file": outdir / f"{safe_source}_joint_{mode_tag}_chain.csv",
        "summary_file": outdir / f"{safe_source}_joint_{mode_tag}_fit_parameter_summary.csv",
        "chi2_file": outdir / f"{safe_source}_joint_{mode_tag}_chi2_contributions.csv",
        "sed_plot_file": outdir / f"{safe_source}_joint_sed_ebl_plot_{mode_tag}.png",
        "attenuation_file": outdir / f"{safe_source}_joint_map_tau_transmission_{mode_tag}.csv",
        "corner_file": outdir / f"{safe_source}_joint_{mode_tag}_corner.png",
        "corner_pdf_file": outdir / f"{safe_source}_joint_{mode_tag}_corner.pdf",
        "corner_parameters_file": outdir / f"{safe_source}_joint_{mode_tag}_corner_parameters.csv",
        "sed_corner_file": outdir / f"{safe_source}_joint_{mode_tag}_sed_corner.png",
        "sed_corner_pdf_file": outdir / f"{safe_source}_joint_{mode_tag}_sed_corner.pdf",
        "hz_plot_file": outdir / f"{safe_source}_joint_{mode_tag}_01_Hz_fit.png",
        "sn_plot_file": outdir / f"{safe_source}_joint_{mode_tag}_02_SN_mu_fit.png",
        "qso_plot_file": outdir / f"{safe_source}_joint_{mode_tag}_03_quasar_logFX_pred_vs_obs.png",
        "qso_lum_plot_file": outdir / f"{safe_source}_joint_{mode_tag}_04_quasar_luminosity_relation_3d_1sigma_2sigma.png",
    }
    if not WRITE_SUPPLEMENTARY_FILES:
        for key in ("chi2_file", "attenuation_file", "corner_file",
                    "corner_parameters_file", "sed_corner_file"):
            products.pop(key)
        products["sed_plot_file"] = products["sed_plot_file"].with_suffix(".pdf")
    return products


def _joint_done_status(
    file_map: dict[str, Path],
) -> tuple[bool, list[str], list[str]]:
    required = list(file_map)
    if not MAKE_SED_PLOT:
        required = [
            key for key in required
            if key not in {"sed_plot_file", "attenuation_file"}
        ]
    if not MAKE_CORNER_PLOT:
        required = [
            key for key in required
            if key not in {
                "corner_file",
                "corner_pdf_file",
                "corner_parameters_file",
                "sed_corner_file",
                "sed_corner_pdf_file",
            }
        ]

    present: list[str] = []
    missing: list[str] = []
    for key in required:
        path = file_map[key]
        try:
            valid = path.exists() and path.is_file() and path.stat().st_size > 0
        except OSError:
            valid = False
        (present if valid else missing).append(key)
    return not missing, present, missing


def _set_abs_if_found(env: dict, key: str, filename: str) -> None:
    try:
        env[key] = find_existing_file(filename)
    except Exception:
        env[key] = os.environ.get(key, filename)


def _run_batch_from_excel() -> None:
    excel_path = _batch_resolve_source_list_xlsx()
    root = SED_DATA_ROOT.expanduser().resolve()
    if not root.exists():
        raise FileNotFoundError(f"SED_DATA_ROOT does not exist: {root}")

    source_table = pd.read_excel(excel_path)
    source_table.columns = source_table.columns.astype(str).str.strip()
    if "Source_Name" not in source_table.columns:
        raise ValueError(
            "Excel file must contain a 'Source_Name' column. "
            f"Available columns: {list(source_table.columns)}"
        )

    redshift_column = _batch_pick_redshift_column(source_table)
    class_column = _batch_pick_class_column(source_table)
    if redshift_column is None:
        raise ValueError(
            "Cannot identify a redshift column. Expected Best_Redshift, Redshift, or z."
        )

    print("\n" + "=" * 100, flush=True)
    print("Batch PAge + exact S21 joint SED fitting", flush=True)
    print("=" * 100, flush=True)
    print(f"Source list:       {excel_path}", flush=True)
    print(f"SED root:          {root}", flush=True)
    print(f"Sources in Excel:  {len(source_table)}", flush=True)
    print(f"Max concurrency:   {JOINT_BATCH_MAX_WORKERS}", flush=True)
    print(f"Quick test:        {QUICK_TEST}", flush=True)
    print(f"Automated prefit:  {RUN_AUTOMATED_NELDERMEAD_PREFIT}", flush=True)

    jobs: list[dict] = []
    summary_records: list[dict] = []

    for row_index, row in source_table.iterrows():
        source_name = _batch_clean_text(row.get("Source_Name"))
        if not source_name:
            summary_records.append({
                "row_index": int(row_index),
                "Source_Name": "",
                "status": "skipped_empty_source_name",
            })
            continue

        source_folder = root / source_name
        fit_csv = source_folder / f"{source_name}_fit_data.csv"
        safe_source = source_name.replace("/", "_")
        log_file = source_folder / f"{safe_source}_fixedPAge_run_progress.log"
        record = {
            "row_index": int(row_index),
            "Source_Name": source_name,
            "source_folder": str(source_folder),
            "fit_data_csv": str(fit_csv),
            "log_file": str(log_file),
        }

        redshift_value = pd.to_numeric(row.get(redshift_column), errors="coerce")
        if not np.isfinite(redshift_value) or float(redshift_value) <= 0.0:
            record.update({
                "status": "skipped_invalid_redshift",
                "redshift": row.get(redshift_column),
            })
            summary_records.append(record)
            print(
                f"[{row_index + 1}/{len(source_table)}] {source_name}: "
                f"skipped, invalid redshift={row.get(redshift_column)!r}",
                flush=True,
            )
            continue
        record["redshift"] = float(redshift_value)

        if not source_folder.exists():
            record["status"] = "skipped_missing_source_folder"
            summary_records.append(record)
            print(
                f"[{row_index + 1}/{len(source_table)}] {source_name}: "
                "skipped, source folder not found",
                flush=True,
            )
            continue
        if not fit_csv.exists():
            record["status"] = "skipped_missing_fit_data_csv"
            summary_records.append(record)
            print(
                f"[{row_index + 1}/{len(source_table)}] {source_name}: "
                "skipped, fit_data CSV not found",
                flush=True,
            )
            continue

        source_class = (
            _batch_clean_text(row.get(class_column))
            if class_column is not None else "BL Lac"
        ) or "BL Lac"
        record["source_class"] = source_class

        expected = _joint_expected_output_files(source_folder, safe_source)
        complete, present, missing = _joint_done_status(expected)
        if SKIP_EXISTING_COMPLETED_FITS and complete:
            record.update({
                "status": "skipped_existing_completed_joint_fit",
                "done_file_check": "all_expected_output_files_present",
                "return_code": "",
                "present_expected_output_files": ";".join(present),
                "missing_expected_output_files": "",
            })
            for key, path in expected.items():
                record[key] = str(path)
            summary_records.append(record)
            print(
                f"[{row_index + 1}/{len(source_table)}] {source_name}: "
                "skipped, all expected outputs already exist",
                flush=True,
            )
            continue
        if SKIP_EXISTING_COMPLETED_FITS and present:
            print(
                f"[{row_index + 1}/{len(source_table)}] {source_name}: "
                f"partial outputs found; rerunning (missing {', '.join(missing)})",
                flush=True,
            )

        jobs.append(record)

    def run_one(job: dict) -> dict:
        record = dict(job)
        source_name = record["Source_Name"]
        source_folder = Path(record["source_folder"])
        safe_source = source_name.replace("/", "_")
        log_file = Path(record["log_file"])

        env = os.environ.copy()
        env[BATCH_WORKER_ENV] = "1"
        env["RUN_BATCH_FROM_EXCEL"] = "1"
        env["SSC_SOURCE_NAME"] = source_name
        env["SSC_SOURCE_CLASS"] = record.get("source_class", "BL Lac")
        env["SSC_REDSHIFT"] = str(record["redshift"])
        env["SSC_SED_PATH"] = str(record["fit_data_csv"])
        env["SED_DATA_ROOT"] = str(root)
        env.setdefault("MPLBACKEND", "Agg")
        env["PYTHONUNBUFFERED"] = "1"
        env.setdefault("SHOW_INTERACTIVE_PREFIT_GUI", "0")
        env.setdefault("OMP_NUM_THREADS", "1")
        env.setdefault("MKL_NUM_THREADS", "1")
        env.setdefault("OPENBLAS_NUM_THREADS", "1")
        env.setdefault("NUMEXPR_NUM_THREADS", "1")
        env["JOINT_NPROCESSES"] = "1"

        _set_abs_if_found(env, "HZ_EXCEL_FILE", HZ_EXCEL_FILE)
        _set_abs_if_found(env, "SYSTEMATICS_FILE", SYSTEMATICS_FILE)
        _set_abs_if_found(env, "SN_FILE", SN_FILE)
        _set_abs_if_found(env, "SN_COV_FILE", SN_COV_FILE)
        _set_abs_if_found(env, "QUASAR_FILE", QUASAR_FILE)

        try:
            log_file.parent.mkdir(parents=True, exist_ok=True)
            run_started_wall = datetime.now().astimezone()
            run_started_perf = time.perf_counter()
            with open(log_file, "w", encoding="utf-8", buffering=1) as log_handle:
                log_handle.write("=" * 100 + "\n")
                log_handle.write("Per-source PAge + exact S21 MCMC progress log\n")
                log_handle.write("=" * 100 + "\n")
                log_handle.write(f"Mode:             free PAge/all parameters (18 sampled parameters)\n")
                log_handle.write(f"Source:           {source_name}\n")
                log_handle.write(f"Redshift:         {record['redshift']}\n")
                log_handle.write(f"SED input:        {record['fit_data_csv']}\n")
                log_handle.write(f"Working folder:   {source_folder}\n")
                log_handle.write(f"Python:           {sys.executable}\n")
                log_handle.write(f"Started:          {run_started_wall.isoformat(timespec='seconds')}\n")
                log_handle.write(f"Log file:         {log_file}\n")
                log_handle.write("-" * 100 + "\n")
                log_handle.flush()

                process = subprocess.run(
                    [sys.executable, "-u", str(Path(__file__).resolve())],
                    cwd=str(source_folder),
                    env=env,
                    stdout=log_handle,
                    stderr=subprocess.STDOUT,
                    text=True,
                )

                run_finished_wall = datetime.now().astimezone()
                run_elapsed = time.perf_counter() - run_started_perf
                log_handle.write("\n" + "-" * 100 + "\n")
                log_handle.write(f"Finished:         {run_finished_wall.isoformat(timespec='seconds')}\n")
                log_handle.write(f"Elapsed:          {_format_duration(run_elapsed)}\n")
                log_handle.write(f"Return code:      {process.returncode}\n")
                log_handle.write(
                    "Status:           "
                    + ("success" if process.returncode == 0 else "failed")
                    + "\n"
                )
                log_handle.write("=" * 100 + "\n")
                log_handle.flush()
        except Exception as exc:
            record.update({
                "status": "failed_to_launch",
                "error": repr(exc),
                "return_code": "",
            })
            return record

        expected = _joint_expected_output_files(source_folder, safe_source)
        complete, present, missing = _joint_done_status(expected)
        record.update({
            "return_code": int(process.returncode),
            "done_file_check": (
                "all_expected_output_files_present"
                if complete else "missing_expected_output_files"
            ),
            "present_expected_output_files": ";".join(present),
            "missing_expected_output_files": ";".join(missing),
        })
        for key, path in expected.items():
            if path.exists():
                record[key] = str(path)

        if process.returncode == 0 and complete:
            record["status"] = "success"
        elif process.returncode == 0:
            record["status"] = "success_incomplete_outputs"
        else:
            record["status"] = "failed"
        return record

    def print_finish(
        job: dict,
        record: dict,
        completed_count: int,
        active_count: int,
        total_jobs: int,
    ) -> None:
        prefix = (
            f"[{job['row_index'] + 1}/{len(source_table)}] "
            f"{job['Source_Name']}:"
        )
        status = record.get("status", "unknown")
        if status == "success":
            print(
                f"{prefix} success ({completed_count}/{total_jobs} completed, "
                f"active={active_count})",
                flush=True,
            )
        elif status == "success_incomplete_outputs":
            print(
                f"{prefix} worker returned 0 but outputs are incomplete: "
                f"{record.get('missing_expected_output_files', '')}",
                flush=True,
            )
        elif status == "failed_to_launch":
            print(f"{prefix} failed to launch: {record.get('error', '')}", flush=True)
        elif status == "failed":
            print(
                f"{prefix} failed with return code {record.get('return_code')}; "
                f"see {job.get('log_file')}",
                flush=True,
            )
        else:
            print(f"{prefix} {status}", flush=True)

    if jobs:
        max_workers = min(JOINT_BATCH_MAX_WORKERS, len(jobs))
        print("\n" + "-" * 100, flush=True)
        print(
            f"Launching {len(jobs)} source fits with up to {max_workers} "
            "concurrent workers. Finished workers are replenished immediately.",
            flush=True,
        )
        print("-" * 100, flush=True)

        next_job_index = 0
        completed = 0
        running: dict = {}
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            def submit_next() -> None:
                nonlocal next_job_index
                if next_job_index >= len(jobs):
                    return
                job = jobs[next_job_index]
                next_job_index += 1
                future = executor.submit(run_one, job)
                running[future] = job
                print(
                    f"[{job['row_index'] + 1}/{len(source_table)}] "
                    f"{job['Source_Name']}: fitting z={job['redshift']:.6g} "
                    f"(active={len(running)}/{max_workers}, "
                    f"queued={len(jobs) - next_job_index})",
                    flush=True,
                )

            for _ in range(max_workers):
                submit_next()

            while running:
                finished, _ = wait(running.keys(), return_when=FIRST_COMPLETED)
                for future in finished:
                    job = running.pop(future)
                    try:
                        record = future.result()
                    except Exception as exc:
                        record = dict(job)
                        record.update({
                            "status": "failed_unhandled_launcher_error",
                            "error": repr(exc),
                            "return_code": "",
                        })
                    summary_records.append(record)
                    completed += 1
                    submit_next()
                    print_finish(job, record, completed, len(running), len(jobs))
    else:
        print("\nNo source fits need to be launched after checkpoint checks.", flush=True)

    summary_path = root / "batch_PAge_S21_exact_joint_summary.csv"
    summary = pd.DataFrame(summary_records)
    summary.to_csv(summary_path, index=False, encoding="utf-8-sig")

    print("\n" + "=" * 100, flush=True)
    print("Batch PAge + exact S21 joint fitting complete", flush=True)
    print("=" * 100, flush=True)
    print(f"Summary CSV: {summary_path}", flush=True)
    if "status" in summary.columns:
        print(summary["status"].value_counts(dropna=False).to_string(), flush=True)


if __name__ == "__main__":
    print("=" * 100)
    print("Single-source fitting mode")
    print(f"Source:   {SOURCE_NAME}")
    print(f"Redshift: {REDSHIFT}")
    print(f"SED CSV:  {sed_path}")
    print(f"Automated Nelder-Mead passes: {AUTO_NM_N_RUNS}")
    print(f"Interactive prefit GUI: {SHOW_INTERACTIVE_PREFIT_GUI}")
    print(f"Matplotlib backend: {matplotlib.get_backend()}")
    print("=" * 100)
    main()
