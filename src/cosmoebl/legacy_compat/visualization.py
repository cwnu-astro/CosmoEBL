"""Persistence and presentation helpers for the legacy-fit initialisation window."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from pathlib import Path

from cosmoebl.inference.priors import _canonical_parameter_mapping, _canonical_parameter_name
from cosmoebl.legacy_compat.config import load_legacy_fit_config

__all__ = ["save_visual_initial_parameters"]


def _restore_hidden_initials(values, initial, names, selected):
    """Keep unselected GUI coordinates at configured initial values, even after repair."""
    import numpy as np

    result = np.array(values, dtype=float, copy=True)
    for index, name in enumerate(names):
        if name not in selected:
            result[index] = initial[index]
    return result


def save_visual_initial_parameters(
    path: str | Path,
    *,
    base_configuration: str | Path,
    values: Mapping[str, float],
    visible_parameters: Sequence[str],
) -> Path:
    """Save the displayed initial values into a reusable legacy-fit YAML file.

    The runner provides a complete resolved configuration as the base. Updating
    that document instead of writing a small fragment preserves the data paths,
    priors, sampler profile, and every other choice made for this run.
    """
    import yaml

    path = Path(path)
    base_configuration = Path(base_configuration)
    document = yaml.safe_load(base_configuration.read_text(encoding="utf-8")) or {}
    if not isinstance(document, dict):
        raise ValueError("The base legacy-fit configuration must be a YAML mapping.")

    visible = tuple(_canonical_parameter_name(name) for name in visible_parameters)
    values = _canonical_parameter_mapping(values)
    configuration = load_legacy_fit_config(base_configuration)
    allowed = configuration.resolved_priors.names
    if "cosmology" in document:
        # A template can contain both model blocks; save only its active model,
        # just like the fully resolved base supplied by the runner.
        document = yaml.safe_load(configuration.to_yaml())
    unknown = [name for name in (*visible, *values) if name not in allowed]
    if unknown:
        raise ValueError(
            f"Cannot save unsupported visualization parameter(s) {sorted(set(unknown))}."
        )

    parameters = document.setdefault("parameters", {})
    if not isinstance(parameters, dict):
        raise ValueError("The base legacy-fit parameters section must be a YAML mapping.")
    parameters = _canonical_parameter_mapping(parameters)
    document["parameters"] = parameters
    for name, value in values.items():
        numeric = float(value)
        if not math.isfinite(numeric):
            raise ValueError(f"Cannot save non-finite initial value for {name}.")
        entry = parameters.setdefault(name, {})
        if not isinstance(entry, dict):
            raise ValueError(f"The base entry parameters.{name} must be a YAML mapping.")
        entry["init"] = numeric

    document["visualization"] = {
        "enabled": True,
        "parameters": list(visible),
        "save_file": path.name,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        yaml.safe_dump(document, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
        newline="\n",
    )
    return path


class _PrefitView:
    """Presentation-only layout; the driver retains every fit/save callback."""

    def __init__(self, fig, ax, sliders, names, buttons, model, info, source, redshift):
        from matplotlib.lines import Line2D
        from matplotlib.patches import Patch
        from matplotlib.text import Text

        self.fig, self.ax = fig, ax
        # These widget axes are placed explicitly; global tight_layout settings
        # from scientific plots must not move them during a redraw.
        fig.set_layout_engine("none")
        self.sliders, self.buttons, self.info = sliders, buttons, info
        self._intrinsic_key = None
        self._intrinsic = None
        self._fill = None
        self._busy = False
        self._status_message = "Adjust sliders, fit, then save or start the run."
        self.accent, self.ink = "#0d7390", "#172b3a"
        self.muted, self.border = "#5c7386", "#c5d4df"
        self.orange, self.background = "#c68115", "#eaf1f5"
        fig.set_facecolor(self.background)
        fig.set_size_inches(14, 8.2, forward=True)
        ax.set_facecolor("white")
        ax.set_title("")
        ax.set_ylabel(r"$\nu F_\nu\; /\; (\mathrm{erg}\,\mathrm{cm}^{-2}\,\mathrm{s}^{-1})$")
        ax.set_xlabel(r"$E\; /\; \mathrm{eV}$")
        ax.tick_params(colors=self.muted, which="both")
        for spine in ax.spines.values():
            spine.set_color(self.border)
        ax.grid(True, which="major", color=self.border, alpha=0.4)
        ax.grid(False, which="minor")
        ax.set_axisbelow(True)
        model.set(color=self.accent, linewidth=2, label="Syn+SSC + EBL", zorder=3)
        # Keep the observations and their errors; only their appearance changes.
        for line in ax.lines:
            if line is not model:
                line.set_color(self.ink)
                line.set_markersize(4)
        for collection in ax.collections:
            collection.set_color(self.muted)
        intrinsic_style = {"linestyle": (0, (3, 2)), "linewidth": 1.5, "color": self.muted}
        (self.intrinsic_line,) = ax.plot([], [], **intrinsic_style, zorder=2)
        if ax.get_legend() is not None:
            ax.get_legend().remove()
        self.legend_ax = fig.add_axes([0, 0, 1, 1], frameon=False)
        self.legend_ax.set_axis_off()
        self.legend_handles = [
            Line2D([], [], color=self.accent, lw=2, label="Syn+SSC + EBL"),
            Line2D([], [], **intrinsic_style, label="Intrinsic Syn+SSC"),
            Patch(facecolor="#f3e5ce", edgecolor=self.orange, label="EBL absorption"),
            Line2D([], [], color=self.ink, marker="o", ls="", label="Measured"),
            Line2D([], [], color=self.muted, marker="v", ls="", label="Upper limits"),
        ]
        self.heading = fig.text(
            0, 0, f"{source}   z = {redshift:g}", weight="bold", color=self.ink, va="top"
        )
        self.subtitle = fig.text(
            0,
            0,
            "Synchrotron + SSC · cosmology-dependent EBL attenuation",
            color=self.muted,
            va="top",
        )
        self.controls_heading = fig.text(
            0, 0, "Initial parameters", color=self.accent, weight="bold", va="top"
        )
        self.footer = fig.text(
            0, 0, "Adjust sliders, fit, then save or start the run.", color=self.muted, va="center"
        )
        info.set(
            position=(0.5, 0.045),
            ha="center",
            va="bottom",
            color=self.ink,
            linespacing=1.5,
            zorder=5,
        )
        info.set_bbox(
            dict(boxstyle="round,pad=0.6", facecolor="white", edgecolor=self.border, alpha=0.96)
        )
        for slider, name in zip(sliders, names, strict=True):
            if name == "log10_R":
                slider.label.set_text(r"$\log_{10} R$")
            color = self.orange if name == "delta_comp" else self.accent
            slider.poly.set_facecolor(color)
            slider.track.set_facecolor("#c7d3db")
            slider.vline.set_visible(False)
            slider.valfmt = "%.3f"
            slider.valtext.set_text(f"{slider.val:.3f}")
            slider.valtext.set(color=color if name == "delta_comp" else self.ink, weight="bold")
            slider.label.set_color(self.ink)
            slider._handle.set(markerfacecolor="white", markeredgecolor=color, markeredgewidth=1.6)
        for i, button in enumerate(buttons):
            button.color = self.accent if i in (0, 3) else "#f6f9fb"
            button.hovercolor = "#14637a" if i in (0, 3) else "#dce9ef"
            button.ax.set_facecolor(button.color)
            button.label.set_color("white" if i in (0, 3) else self.ink)
            for spine in button.ax.spines.values():
                spine.set_color(self.border)
        # The reference loads agnpy's publication rcParams. UI text must not
        # inherit its large fixed sizes or external LaTeX requirement.
        for artist in fig.findobj(Text):
            artist.set_fontfamily("DejaVu Sans")
            artist.set_usetex(False)
            artist.set_math_fontfamily("dejavusans")
        self.legend = None
        self.resize_id = fig.canvas.mpl_connect("resize_event", self.layout)
        self.draw_id = fig.canvas.mpl_connect("draw_event", self._fit_status)
        self.layout()

    def preview_status(self, pending, *, fitting=False):
        if pending and not fitting:
            self._status_message = "Adjust sliders, fit, then save or start the run."
        message = (
            "Preparing action; waiting for the current preview calculation..."
            if fitting
            else "Updating model... curve and statistics show the previous parameters."
            if pending
            else self._status_message
        )
        if message != self.footer.get_text():
            self.footer.set_text(message)
            self.fig.canvas.draw_idle()

    def set_status(self, message):
        import textwrap

        self._status_message = textwrap.shorten(
            message.replace("\n", " · "), width=120, placeholder="…"
        )
        self.footer.set_text(self._status_message)
        self.fig.canvas.draw_idle()

    def update_spectrum(self, energy, observed, parameters, intrinsic):
        """Add the unabsorbed curve without feeding it into the fit."""
        import numpy as np

        key = tuple(float(value) for value in parameters)
        try:
            if key != self._intrinsic_key:
                values = np.asarray(intrinsic(), dtype=float)
                self._intrinsic, self._intrinsic_key = values, key
            values = self._intrinsic
            valid = np.isfinite(values) & np.isfinite(observed) & (values > 0) & (observed > 0)
            self.intrinsic_line.set_data(energy, values)
            if self._fill is not None:
                self._fill.remove()
            self._fill = self.ax.fill_between(
                energy,
                observed,
                values,
                where=valid,
                color=self.orange,
                alpha=0.16,
                linewidth=0,
                zorder=1,
            )
        except Exception:
            # A plotting-only comparison must never prevent the original fit.
            self.intrinsic_line.set_data([], [])
            if self._fill is not None:
                self._fill.remove()
                self._fill = None

    def layout(self, _event=None):
        """Scale one of two non-overlapping layouts in logical display pixels."""
        width, height = self.fig.bbox.width, self.fig.bbox.height
        if width <= 0 or height <= 0:
            return
        wide = width / height >= 1.35
        design_w, design_h = (1400, 820) if wide else (800, 1100)
        scale = min(width / design_w, height / design_h)
        ox, oy = (width - design_w * scale) / 2, (height - design_h * scale) / 2
        points = scale * 72 / self.fig.dpi

        def rect(x, y, w, h):
            return [
                (ox + x * scale) / width,
                (oy + y * scale) / height,
                w * scale / width,
                h * scale / height,
            ]

        def place(text, x, y, size):
            text.set_position(rect(x, y, 0, 0)[:2])
            text.set_fontsize(size * points)

        place(self.heading, 40, design_h - 24, 23)
        place(self.subtitle, 40, design_h - 60, 15)
        if wide:
            plot = (85, 245, 730, 460)
            legend = (65, 145, 760, 40)
            control_x, control_top, row_step, track_w = 1000, 696, 50, 260
            place(self.controls_heading, 890, 745, 17)
        else:
            plot = (90, 660, 660, 320)
            legend = (65, 560, 690, 42)
            control_x, control_top, row_step, track_w = 255, 515, 31, 370
            place(self.controls_heading, 80, 555, 17)
        self.ax.set_position(rect(*plot))
        self.legend_ax.set_position(rect(*legend))
        for slider in self.sliders:
            slider.ax.set_facecolor(self.background)
        # Distribute a configured subset across the same parameter area.
        step = row_step * 10 / max(len(self.sliders), 1)
        density = min(1.0, step / 27)
        for i, slider in enumerate(self.sliders):
            slider.ax.set_position(rect(control_x, control_top - i * step, track_w, 14 * density))
            slider.label.set_fontsize(19 * points * density)
            slider.valtext.set_fontsize(17 * points * density)
            slider._handle.set_markersize(11 * points * density)
        for axis in (self.ax.xaxis, self.ax.yaxis):
            axis.label.set_fontsize(16 * points)
            axis.labelpad = 9 * points
            for tick in axis.get_ticklabels():
                tick.set_fontsize(14 * points)
        self.ax.tick_params(which="major", pad=5 * points, length=4 * points)
        self.ax.tick_params(which="minor", pad=5 * points, length=2 * points)
        self._status_fontsize = 17 * points
        self.info.set_fontsize(self._status_fontsize)
        if self.legend is not None:
            self.legend.remove()
        self.legend = self.legend_ax.legend(
            handles=self.legend_handles,
            loc="center",
            ncol=5,
            frameon=False,
            prop={"family": "DejaVu Sans", "size": 13 * points},
            handlelength=1.5,
            columnspacing=1.3,
            handletextpad=0.5,
            labelcolor=self.muted,
        )
        # Scale the dash lengths with the legend so its sample ends in a full dash.
        self.legend.get_lines()[1].set_linewidth(1.5 * points)
        if wide:
            for i, button in enumerate(self.buttons):
                button.ax.set_position(rect(40 + i * 335, 84, 315, 46))
                button.label.set_fontsize(16 * points)
        else:
            for i, button in enumerate(self.buttons):
                row, col = divmod(i, 2)
                button.ax.set_position(rect(40 + col * 370, 119 - row * 55, 350, 43))
                button.label.set_fontsize(14 * points)
        place(self.footer, 40, 35, 14)
        self.fig.canvas.draw_idle()

    def _fit_status(self, event):
        """Constrain multi-line status messages to the plot's metric card."""
        if self._busy:
            return
        self._busy = True
        try:
            import textwrap

            raw = self.info.get_text()
            # Save/error messages can contain arbitrary paths; keep math intact.
            wrapped = "\n".join(
                line if "$" in line else textwrap.fill(line, width=48) for line in raw.splitlines()
            )
            changed = wrapped != self.info.get_text()
            if changed:
                self.info.set_text(wrapped)
            old_size = self.info.get_fontsize()
            self.info.set_fontsize(self._status_fontsize)
            bounds = self.info.get_window_extent(event.renderer)
            available_w, available_h = self.ax.bbox.width * 0.86, self.ax.bbox.height * 0.45
            factor = min(1, available_w / max(bounds.width, 1), available_h / max(bounds.height, 1))
            size = self._status_fontsize * factor
            self.info.set_fontsize(size)
            if changed or abs(size - old_size) > 0.01:
                self.fig.canvas.draw_idle()
        finally:
            self._busy = False


def _style_prefit_window(fig, ax, sliders, names, buttons, model, info, *, source, redshift):
    return _PrefitView(fig, ax, sliders, names, buttons, model, info, source, redshift)


class _LatestPreview:
    """One numerical worker, one replaceable request; all rendering stays on the UI thread."""

    def __init__(self, canvas, compute, display, status):
        from concurrent.futures import ThreadPoolExecutor

        self.compute, self.display, self.status = compute, display, status
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="cosmoebl-preview")
        self._future = None
        self._pending = None
        self._revision = 0
        self._depth = 0
        self._closed = False
        self._timer = canvas.new_timer(interval=40)
        self._timer_running = False
        self._timer.add_callback(self._tick)

    def request(self, state):
        if self._closed or self._depth:
            return
        self._revision += 1
        self._pending = self._revision, state
        self.status(True)
        if not self._timer_running:
            self._timer_running = True
            self._timer.start()

    def _tick(self):
        if self._closed or self._depth:
            return
        if self._future is not None and self._future.done():
            revision, state = self._running
            try:
                result, error = self._future.result(), None
            except Exception as exc:
                result, error = None, exc
            self._future = None
            if revision == self._revision:
                self.display(state, result, error)
        if self._future is None and self._pending is not None:
            self._running = self._pending
            self._pending = None
            self._future = self._executor.submit(self.compute, self._running[1])
        if self._future is None and self._pending is None:
            self.status(False)
            self._timer.stop()
            self._timer_running = False

    def _discard_and_wait(self):
        self._timer.stop()
        self._timer_running = False
        self._revision += 1
        self._pending = None
        if self._future is not None:
            self._future.cancel()
            try:
                self._future.result()
            except Exception:
                pass  # Obsolete preview errors must not affect the optimizer.
            self._future = None

    def render_now(self, state):
        """Initial/reset/post-fit preview, on the caller thread and never concurrently."""
        if self._closed:
            return
        self._discard_and_wait()
        try:
            result, error = self.compute(state), None
        except Exception as exc:
            result, error = None, exc
        self.display(state, result, error)
        self.status(False)

    def exclusive(self, callback, event):
        """Drain preview work before entering an unchanged fit/save/start callback."""
        if self._closed or self._depth:
            return
        self._depth += 1
        pending = self._pending or (self._running if self._future is not None else None)
        try:
            self.status(True, fitting=True)
            self._discard_and_wait()
            revision = self._revision
            return callback(event)
        finally:
            self._depth -= 1
            if not self._closed:
                if pending is not None and self._revision == revision:
                    # Saving does not render a new curve; resume the latest
                    # preview instead of leaving old graphics under new values.
                    self.request(pending[1])
                else:
                    self.status(False)

    def close(self):
        if self._closed:
            return
        self._closed = True
        self._discard_and_wait()
        self._executor.shutdown(wait=True, cancel_futures=True)


class _SliderPainter:
    """Redraw slider handles/values without rerendering logarithmic axes on every motion."""

    def __init__(self, canvas, sliders):
        self.canvas, self.sliders = canvas, sliders
        self._background = None
        self._enabled = canvas.supports_blit
        self._closed = False
        self._artists = [artist for s in sliders for artist in (s.poly, s._handle, s.valtext)]
        self._drawon = [s.drawon for s in sliders]
        for slider in sliders:
            slider.drawon = False
        for artist in self._artists:
            artist.set_animated(self._enabled)
        self._callbacks = [s.on_changed(self.paint) for s in sliders]
        self._draw_id = canvas.mpl_connect("draw_event", self._capture)
        self._resize_id = canvas.mpl_connect("resize_event", self._invalidate)

    def _invalidate(self, _event):
        self._background = None

    def _capture(self, _event):
        if self._enabled and not self._closed:
            self._background = self.canvas.copy_from_bbox(self.canvas.figure.bbox)
            self.paint()

    def paint(self, _value=None):
        if self._closed:
            return
        if not self._enabled or self._background is None:
            self.canvas.draw_idle()
            return
        self.canvas.restore_region(self._background)
        for artist in self._artists:
            artist.axes.draw_artist(artist)
        self.canvas.blit(self.canvas.figure.bbox)

    def close(self):
        if self._closed:
            return
        self._closed = True
        self.canvas.mpl_disconnect(self._draw_id)
        self.canvas.mpl_disconnect(self._resize_id)
        for slider, callback, drawon in zip(
            self.sliders, self._callbacks, self._drawon, strict=True
        ):
            slider.disconnect(callback)
            slider.drawon = drawon
        for artist in self._artists:
            artist.set_animated(False)
        self._background = None


def _format_prefit_metrics(chi2, loglike, n_data, n_parameters, *, chi2_high=math.nan):
    """Display full-band SED likelihood/BIC/reduced chi-square and >10 GeV chi-square.

    Counts exclude upper limits and parameters fixed in the window, including
    only selected parameters affecting the SED (also cosmology when selected).
    BIC uses the likelihood, not the posterior, at the displayed parameters.
    A NaN high-energy value means there are no detections above the threshold.
    """

    def value(number, precision):
        return f"{number:.{precision}f}" if math.isfinite(number) else r"\mathrm{invalid}"

    dof = n_data - n_parameters
    reduced_chi2 = chi2 / dof if dof > 0 else math.nan
    bic = n_parameters * math.log(n_data) - 2 * loglike if n_data > 0 else math.nan
    return "\n".join(
        [
            rf"$\ln\mathcal{{L}}_{{\rm SED}}={value(loglike, 2)}$",
            r"$\chi^2_{>10\,\mathrm{GeV}}="
            + (r"\mathrm{N/A}$" if math.isnan(chi2_high) else value(chi2_high, 2) + "$"),
            rf"$\chi^2_{{\rm red,SED}}={value(reduced_chi2, 2)}$",
            rf"$\mathrm{{BIC}}_{{\rm SED}}={value(bic, 2)}$",
        ]
    )


def _choose_fit_start(current, selected, candidates, valid):
    """Recover a feasible start by changing only the configured fit coordinates."""
    if valid(current):
        return dict(current), False
    for candidate in candidates:
        if candidate is None:
            continue
        trial = dict(current)
        trial.update({name: candidate[name] for name in selected})
        if valid(trial):
            return trial, True
    return None, False
