"""Single-source SED preparation, independent of cosmology and fitting."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory


@dataclass(frozen=True)
class SedPreparationResult:
    """Written files and counts, with separate input, plot and selected-row counts."""

    source_name: str
    input_csv: Path
    fit_csv: Path
    raw_plot: Path | None
    fit_plot: Path | None
    raw_rows: int
    raw_plot_points: int
    fit_rows: int
    detections: int
    upper_limits: int

    @property
    def files(self) -> tuple[Path, ...]:
        """The CSV followed by the two PNGs when plotting is enabled."""
        return tuple(p for p in (self.fit_csv, self.raw_plot, self.fit_plot) if p is not None)


def prepare_sed(
    input_csv: str | Path,
    source_name: str | None = None,
    output_directory: str | Path | None = None,
    *,
    overwrite: bool = False,
    plots: bool = True,
) -> SedPreparationResult:
    """Convert one raw SED CSV into a fit table and two diagnostic plots.

    Parameters
    ----------
    input_csv : str or Path
        A single local CSV, such as a Firmamento SED export. Required columns
        are freq. (Hz), flux and err_flux (nu F_nu, erg cm^-2 s^-1).
    source_name : str, optional
        Object name; defaults to the input file's parent directory name.
    output_directory : str or Path, optional
        Output directory; defaults to the input directory.
    overwrite : bool
        Replace existing outputs only when True. Never replace the input CSV.
    plots : bool
        Write the raw and selected SED PNGs (default True). False writes only
        the CSV and does not import matplotlib.

    Returns
    -------
    SedPreparationResult
        Absolute output paths and point counts. PNG filenames replace source
        name whitespace with underscores; the CSV preserves source name spaces.

    Notes
    -----
    Uses the author's single_source_sed.py rules: latest year per exact
    frequency at E >= 100 MeV, inverse-variance detection averages with scatter
    and a 5% error floor, and the largest upper limit separately. No redshift
    correction, EBL correction or model fitting is performed.

    The raw plot preserves the input-error convention: positive errors denote
    detections and zero errors upper limits; nonfinite/negative errors are not
    plotted. The selected plot uses the corrected errors in the output table.
    All requested files are staged before replacement so a selection or plot
    error leaves existing results intact. Install ``cosmoebl[prepare]`` for
    pandas and matplotlib; neither is required by the core EBL engine.
    """
    input_path = Path(input_csv).expanduser().resolve(strict=True)
    if not input_path.is_file():
        raise ValueError("Input must be one raw SED CSV file.")
    source_name = input_path.parent.name if source_name is None else source_name.strip()
    if (
        not source_name
        or source_name in (".", "..")
        or re.search(r'[\\/:*?"<>|\x00-\x1f]', source_name)
    ):
        raise ValueError("Source name must be nonempty and contain no invalid filename characters.")
    output_dir = (
        input_path.parent
        if output_directory is None
        else Path(output_directory).expanduser().resolve()
    )
    safe_name = re.sub(r"\s+", "_", source_name)
    names = [f"{source_name}_fit_data.csv"]
    if plots:
        names += [f"{safe_name}_SED.png", f"{safe_name}_fit_data_SED_plot.png"]
    targets = [output_dir / name for name in names]
    if any(p.resolve() == input_path for p in targets):
        raise ValueError("Input and output paths coincide; supply the raw SED CSV.")
    if any(p.is_dir() for p in targets):
        raise IsADirectoryError("An output filename already exists as a directory.")
    existing = [str(p) for p in targets if p.exists() or p.is_symlink()]
    if existing and not overwrite:
        raise FileExistsError(
            "Outputs already exist; choose another --out directory or use --overwrite:\n"
            + "\n".join(existing)
        )
    try:
        from cosmoebl.io.sed_preparation import plot_frame, read_input, select_fit_data
    except ImportError as exc:
        raise ImportError('SED preparation requires pip install "cosmoebl[prepare]".') from exc

    raw = read_input(input_path)
    fitted = select_fit_data(raw, source_name)
    raw_frame = plot_frame(raw)
    output_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".prepare-sed-", dir=output_dir) as temporary:
        staging = Path(temporary)
        fitted.to_csv(staging / names[0], index=False, encoding="utf-8-sig")
        if plots:
            from cosmoebl.pipeline._sed_plot import plot_sed

            try:
                plot_sed(raw_frame, source_name, staging / names[1])
                plot_sed(plot_frame(fitted), source_name, staging / names[2], fitted=True)
            except ImportError as exc:
                raise ImportError(
                    'SED plotting requires pip install "cosmoebl[prepare]"; '
                    "use --no-plots for CSV only."
                ) from exc
        for name, target in zip(names, targets, strict=True):
            (staging / name).replace(target)
    upper = int(fitted["is_upper"].sum())
    return SedPreparationResult(
        source_name=source_name,
        input_csv=input_path,
        fit_csv=targets[0],
        raw_plot=targets[1] if plots else None,
        fit_plot=targets[2] if plots else None,
        raw_rows=len(raw),
        raw_plot_points=len(raw_frame),
        fit_rows=len(fitted),
        detections=len(fitted) - upper,
        upper_limits=upper,
    )
