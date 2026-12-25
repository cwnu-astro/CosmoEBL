"""Optional preparation plots; no pyplot state or interactive backend changes."""

from __future__ import annotations

from pathlib import Path

import numpy as np


def plot_sed(frame, source_name: str, output_path: Path, *, fitted: bool = False) -> None:
    """Plot a validated frame with the standalone script's style and error convention."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    if frame.empty:
        raise ValueError("No valid SED points to plot; use --no-plots to write only the CSV.")
    detections = frame[frame["err_flux"] > 0]
    limits = frame[frame["err_flux"] == 0]
    fig = Figure(figsize=(12, 10), dpi=100)
    FigureCanvasAgg(fig)
    ax = fig.subplots()
    if not detections.empty:
        ax.errorbar(
            x=detections["freq"],
            y=detections["flux"],
            yerr=detections["err_flux"],
            fmt="o",
            markersize=5,
            capsize=3,
            color="black",
            alpha=0.82,
            label=source_name,
        )
    if not limits.empty:
        ax.scatter(
            x=limits["freq"],
            y=limits["flux"],
            marker="v",
            color="green",
            s=35,
            alpha=0.85,
            label="Upper limits",
        )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"Frequency $\nu_\mathrm{observer\ frame}$ [Hz]", fontsize=14)
    ax.set_ylabel(r"$\nu F_\nu$ [erg cm$^{-2}$ s$^{-1}$]", fontsize=14)
    ax.set_title(f"SED of {source_name}" + (" from fit_data" if fitted else ""), fontsize=15)
    for column, setter in (("freq", ax.set_xlim), ("flux", ax.set_ylim)):
        lo, hi = np.log10(float(frame[column].min())), np.log10(float(frame[column].max()))
        setter(10 ** (lo - 0.35), 10 ** (hi + 0.35))
    ax.grid(True, which="both", linestyle="-", alpha=0.28)
    ax.legend(fontsize=11, loc="upper left")
    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    fig.clear()
