"""Apply CosmoEBL's changes to a copy of the author's reference driver.

`src/cosmoebl/legacy_compat/reference/PAge_SED_EBL_visualization_on.py` is the
author's script, and everything CosmoEBL adds to it is here rather than only in
its history. When a newer copy of the script arrives, drop it in and run this:

    .venv/Scripts/python.exe tools/patch_reference_driver.py \\
        src/cosmoebl/legacy_compat/reference/PAge_SED_EBL_visualization_on.py

    .venv/Scripts/python.exe tools/patch_reference_driver.py --check <path>

`--check` reports whether a file is already patched and exits non-zero if not,
which is what `tests/test_legacy_reference_patches.py` asserts.

Every anchor must match exactly once. A newer script that moved one of them
fails loudly here instead of being patched in the wrong place, and the message
says which anchor and how many times it matched. Running it twice is a no-op.

The six changes, and why each is where it is:

1. The override loader and two apply points. `legacy-fit --config` resolves a
   YAML file into a JSON document and names it in COSMOEBL_LEGACY_OVERRIDES;
   these copy its values over the script's constants. The first sits after the
   eight background tables and before RELATION_CONFIGS is built from them; the
   second after the SSC tables and the `if QUICK_TEST:` block, and before the
   joint vectors are assembled -- which is also why the plotting switches the
   science branch reassigns can be set from a configuration at all. Anything
   derived from a table that changed is rebuilt there. With the variable unset
   the document is empty and nothing moves.

2. GUI_NM_XATOL / GUI_NM_FATOL. The two Nelder--Mead tolerances were literals
   at the two call sites while maxiter, maxfev and adaptive were already
   configurable; this makes them constants with the same defaults.

3. EXACT_EBL_ENGINE and the dispatch in the two exact-EBL entry points.
   "packaged" runs cosmoebl.ebl, which pushes the central photon field and the
   15 S21 error responses through the integral together instead of one at a
   time. "legacy" is the original call, unchanged, in the else branch.

4. EXACT_EBL_ENGINE written to results.txt and the console, so which engine
   produced a set of numbers is answerable afterwards.

5. The interactive initialisation controls: YAML-selected sliders and fit
   coordinates, plus reset, save, and save-and-start buttons. The original fit
   and close buttons remain unchanged. The packaged presentation helper handles
   responsive layout and the plotting-only intrinsic/attenuated comparison.

6. Three upper prior bounds: s 4 -> 5, delta_D 70 -> 80, log10_R 19 -> 20. The
   driver uses its own constants when `legacy-fit` runs without `--config`, so
   they have to move together with the packaged `priors_legacy.yaml`.

None of it changes a physical or numerical formula, and
`s21_page_tau_exact_core.py` is not touched at all.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

MARKER = "_apply_cosmoebl_overrides"

# --- 1. the override loader, before the first table it can replace ---------

LOADER = '''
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


'''

APPLY_BACKGROUND = """_apply_cosmoebl_overrides("background", globals())

"""

APPLY_MODEL = """# The override document is applied here, after every table it may replace and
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

"""

# --- 3. the engine switch ---------------------------------------------------

ENGINE = '''# Which implementation evaluates the exact S21 chain.  Both integrate the same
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


'''

CENTRAL_BEFORE = """    result = compute_central_tau_for_page(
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
"""

CENTRAL_AFTER = """    if EXACT_EBL_ENGINE == "packaged":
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
"""

UNCERTAINTY_BEFORE = """    result = compute_tau_with_s21_uncertainty_for_page(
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
"""

UNCERTAINTY_AFTER = """    if EXACT_EBL_ENGINE == "packaged":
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
"""

# --- 5. configurable interactive initialisation ----------------------------

GUI_DESCRIPTION_BEFORE = (
    "    The nine SSC parameters, including ``log10_R``, and ``delta_comp`` are exposed\n"
    "    as sliders and optimized together by the GUI Nelder--Mead button. The PAge and\n"
    "    cosmology/quasar portions of the joint initial vector remain unchanged.\n"
    "    Closing the window returns the displayed SSC and completeness values as the\n"
    "    joint-MCMC initial centre.\n"
    '    """\n'
    '    print("\\nOpening interactive prefit GUI. Adjust sliders, then close the '
    'window to continue.")\n'
    '    print("The GUI changes the nine SSC parameters (including log10_R) and '
    'delta_comp in the joint MCMC initial centre.")\n'
)

GUI_DESCRIPTION_AFTER = (
    "    The YAML configuration chooses which SSC/completeness parameters are exposed\n"
    "    as sliders and which of those the GUI Nelder--Mead button optimizes. The PAge\n"
    "    and cosmology/quasar portions of the joint initial vector remain unchanged.\n"
    "    Closing the window returns the displayed SSC and completeness values as the\n"
    "    joint-MCMC initial centre.\n"
    '    """\n'
    '    print("\\nOpening interactive prefit GUI. Adjust sliders, then close the '
    'window to continue.")\n'
    '    print("The GUI changes the YAML-selected SSC/completeness parameters in the '
    'joint MCMC initial centre.")\n'
)

GUI_CONSTANTS_BEFORE = """GUI_DIRECT_REBUILD_MODEL = True
GUI_NM_FIT_ALL_PARAMETERS = True
GUI_NM_FIT_PARAMETER_NAMES = [
    "log10_k",
    "p1",
    "r",
    "log10_gamma_b",
    "log10_gamma_min",
    "log10_gamma_max",
    "delta_D",
    "log10_B",
    "log10_R",
    "delta_comp",
]
"""

GUI_CONSTANTS_AFTER = """GUI_DIRECT_REBUILD_MODEL = True
_GUI_ALL_PARAMETER_NAMES = [
    "log10_k",
    "p1",
    "r",
    "log10_gamma_b",
    "log10_gamma_min",
    "log10_gamma_max",
    "delta_D",
    "log10_B",
    "log10_R",
    "delta_comp",
]
GUI_PARAMETER_NAMES = json.loads(
    os.environ.get("GUI_PARAMETER_NAMES", json.dumps(_GUI_ALL_PARAMETER_NAMES))
)
GUI_NM_FIT_PARAMETER_NAMES = json.loads(
    os.environ.get("GUI_NM_FIT_PARAMETER_NAMES", json.dumps(GUI_PARAMETER_NAMES))
)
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
"""

AUTOMATED_GUI_SELECTION_BEFORE = """    if GUI_NM_FIT_ALL_PARAMETERS:
        selected_names = list(prefit_param_names)
    else:
        selected_names = [
            name for name in GUI_NM_FIT_PARAMETER_NAMES
            if name in prefit_param_names
        ]
        if not selected_names:
            selected_names = list(prefit_param_names)
"""

AUTOMATED_GUI_SELECTION_AFTER = """    # The non-interactive prefit keeps its reference behavior
    # and always fits all ten SED/completeness coordinates. GUI selection applies
    # only to the later interactive window.
    selected_names = list(prefit_param_names)
"""

GUI_VALUES_BEFORE = """    gui_param_names = list(SED_PARAM_NAMES) + ["delta_comp"]
    gui_lower = np.concatenate([SED_LOWER, COMPLETENESS_LOWER])
    gui_upper = np.concatenate([SED_UPPER, COMPLETENESS_UPPER])
    gui_initial = np.concatenate([
        np.asarray(sed_initial, dtype=float),
        np.array([delta_comp_initial], dtype=float),
    ])
"""

GUI_VALUES_AFTER = """    all_gui_param_names = list(SED_PARAM_NAMES) + ["delta_comp"]
    all_gui_lower = np.concatenate([SED_LOWER, COMPLETENESS_LOWER])
    all_gui_upper = np.concatenate([SED_UPPER, COMPLETENESS_UPPER])
    all_gui_initial = np.concatenate([
        np.asarray(sed_initial, dtype=float),
        np.array([delta_comp_initial], dtype=float),
    ])
    lower_by_name = dict(zip(all_gui_param_names, all_gui_lower))
    upper_by_name = dict(zip(all_gui_param_names, all_gui_upper))
    initial_by_name = dict(zip(all_gui_param_names, all_gui_initial))
    gui_param_names = list(GUI_PARAMETER_NAMES)
    gui_lower = np.asarray([lower_by_name[name] for name in gui_param_names], dtype=float)
    gui_upper = np.asarray([upper_by_name[name] for name in gui_param_names], dtype=float)
    gui_initial = np.asarray([initial_by_name[name] for name in gui_param_names], dtype=float)
"""

GUI_BUTTONS_BEFORE = """    ax_fit = fig.add_axes([0.81, 0.32, 0.16, 0.075])
    btn_fit = Button(ax_fit, "Do Nelder-Mead fit")

    ax_close = fig.add_axes([0.81, 0.21, 0.16, 0.075])
    btn_close = Button(ax_close, "Close window")
"""

GUI_BUTTONS_AFTER = """    ax_fit = fig.add_axes([0.80, 0.40, 0.18, 0.06])
    btn_fit = Button(ax_fit, "Do Nelder-Mead fit")

    ax_reset = fig.add_axes([0.80, 0.32, 0.18, 0.06])
    btn_reset = Button(ax_reset, "Reset initial values")

    ax_save = fig.add_axes([0.80, 0.24, 0.18, 0.06])
    btn_save = Button(ax_save, "Save initial parameters")

    ax_start = fig.add_axes([0.80, 0.16, 0.18, 0.06])
    btn_start = Button(ax_start, "Save and start run")

    ax_close = fig.add_axes([0.80, 0.08, 0.18, 0.06])
    btn_close = Button(ax_close, "Close window")
"""

GUI_ACCESSORS_BEFORE = """    def slider_all_values() -> np.ndarray:
        return np.asarray([slider.val for slider in sliders], dtype=float)

    def slider_theta() -> np.ndarray:
        return slider_all_values()[:len(SED_PARAM_NAMES)]

    def slider_delta_comp() -> float:
        return float(slider_all_values()[-1])

    def slider_values_dict() -> dict:
        return {
            name: float(slider.val)
            for slider, name in zip(sliders, gui_param_names)
        }
"""

GUI_ACCESSORS_AFTER = """    def slider_values_dict() -> dict:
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
"""

GUI_FIT_SELECTION_BEFORE = """        if GUI_NM_FIT_ALL_PARAMETERS:
            selected_names = list(gui_param_names)
        else:
            selected_names = [
                name for name in GUI_NM_FIT_PARAMETER_NAMES
                if name in gui_param_names
            ]
            if len(selected_names) == 0:
                selected_names = list(gui_param_names)

        selected_indices = [gui_param_names.index(name) for name in selected_names]
"""

GUI_FIT_SELECTION_AFTER = """        selected_names = list(GUI_NM_FIT_PARAMETER_NAMES)
"""

GUI_UNIT_BEFORE = """            for index in selected_indices:
                width = float(gui_upper[index] - gui_lower[index])
                out.append((float(vals[gui_param_names[index]]) - float(gui_lower[index])) / width)
"""

GUI_UNIT_AFTER = """            for name in selected_names:
                width = float(upper_by_name[name] - lower_by_name[name])
                out.append((float(vals[name]) - float(lower_by_name[name])) / width)
"""

GUI_FROM_UNIT_BEFORE = """            for ui, index in zip(uvec, selected_indices):
                width = float(gui_upper[index] - gui_lower[index])
                vals[gui_param_names[index]] = float(gui_lower[index]) + float(ui) * width
"""

GUI_FROM_UNIT_AFTER = """            for ui, name in zip(uvec, selected_names):
                width = float(upper_by_name[name] - lower_by_name[name])
                vals[name] = float(lower_by_name[name]) + float(ui) * width
"""

GUI_SET_SLIDERS_BEFORE = """            for name, value in best_vals.items():
                index = gui_param_names.index(name)
                sliders[index].set_val(float(np.clip(value, gui_lower[index], gui_upper[index])))
"""

GUI_SET_SLIDERS_AFTER = """            for name in gui_param_names:
                value = best_vals[name]
                index = gui_param_names.index(name)
                sliders[index].set_val(float(np.clip(value, gui_lower[index], gui_upper[index])))
"""

GUI_CLOSE_BEFORE = """    def on_close_clicked(_event) -> None:
        result_state["sed_theta"] = slider_theta()
        result_state["delta_comp"] = slider_delta_comp()
        plt.close(fig)

    callback_ids = []
    for slider in sliders:
        callback_ids.append(slider.on_changed(on_slider_changed))
    callback_ids.append(btn_fit.on_clicked(on_fit_clicked))
    callback_ids.append(btn_close.on_clicked(on_close_clicked))

    fig._ssc_prefit_widgets = {
        "sliders": sliders,
        "buttons": [btn_fit, btn_close],
        "callback_ids": callback_ids,
    }
"""

GUI_CLOSE_AFTER = """    def accept_current_values() -> None:
        result_state["sed_theta"] = slider_theta()
        result_state["delta_comp"] = slider_delta_comp()

    def save_current_values() -> None:
        from cosmoebl.legacy_compat.visualization import save_visual_initial_parameters

        saved = save_visual_initial_parameters(
            GUI_INITIAL_PARAMETERS_PATH,
            base_configuration=GUI_BASE_CONFIGURATION_PATH,
            values=slider_values_dict(),
            visible_parameters=GUI_PARAMETER_NAMES,
            nelder_mead_parameters=GUI_NM_FIT_PARAMETER_NAMES,
        )
        print(f"Interactive initial parameters saved to: {saved}")
        info_text.set_text(f"Initial parameters saved\\n{saved.name}")
        fig.canvas.draw_idle()

    def on_reset_clicked(_event) -> None:
        updating["lock"] = True
        for index, name in enumerate(gui_param_names):
            sliders[index].set_val(float(initial_by_name[name]))
        updating["lock"] = False
        update_model()
        info_text.set_text("Initial slider values restored")
        fig.canvas.draw_idle()

    def on_save_clicked(_event) -> None:
        try:
            save_current_values()
        except Exception as exc:
            warnings.warn(f"Saving interactive initial parameters failed: {exc}")
            info_text.set_text(f"Save failed\\n{type(exc).__name__}: {exc}")
            fig.canvas.draw_idle()

    def on_start_clicked(_event) -> None:
        try:
            save_current_values()
        except Exception as exc:
            warnings.warn(f"Saving interactive initial parameters failed: {exc}")
            info_text.set_text(f"Save failed; run not started\\n{type(exc).__name__}: {exc}")
            fig.canvas.draw_idle()
            return
        accept_current_values()
        plt.close(fig)

    def on_close_clicked(_event) -> None:
        accept_current_values()
        plt.close(fig)

    callback_ids = []
    for slider in sliders:
        callback_ids.append(slider.on_changed(on_slider_changed))
    callback_ids.append(btn_fit.on_clicked(on_fit_clicked))
    callback_ids.append(btn_reset.on_clicked(on_reset_clicked))
    callback_ids.append(btn_save.on_clicked(on_save_clicked))
    callback_ids.append(btn_start.on_clicked(on_start_clicked))
    callback_ids.append(btn_close.on_clicked(on_close_clicked))

    fig._ssc_prefit_widgets = {
        "sliders": sliders,
        "buttons": [btn_fit, btn_reset, btn_save, btn_start, btn_close],
        "callback_ids": callback_ids,
    }
"""


# Background display scheduling; numerical optimization stays in the driver.
GUI_PREVIEW_BEFORE = r"""    def update_model(_event=None) -> None:
        if updating["lock"]:
            return
        sed_theta = slider_theta()
        delta_comp = slider_delta_comp()
        try:
            y_model = evaluate_observed_sed_with_ebl(
                sed_theta, page_gui, e_gui, delta_comp=delta_comp
            )
            valid = np.isfinite(y_model) & (y_model > 0)
            if np.any(valid):
                model_line.set_data(e_gui, y_model)
                view.update_spectrum(
                    e_gui, y_model, sed_theta,
                    lambda: evaluate_sed_with_page(sed_theta, page_gui, e_gui),
                )
                apply_sed_log_autoscale(
                    ax,
                    x_arrays=[x_measure, x_upper],
                    y_arrays=[y_measure, y_measure + total_err, y_measure - total_err, y_upper],
                )
            chi2_now, loglike_now, _logpost_now = sed_metrics(sed_theta, delta_comp)
            info_text.set_text(
                rf"$\ln\mathcal{{L}}={loglike_now:.2f}$" "\n"
                rf"$\chi^2_\nu={chi2_now/dof:.2f}$" "\n"
                rf"$\delta_{{\rm comp}}={delta_comp:.3f}$"
            )
            result_state["sed_theta"] = np.array(sed_theta, dtype=float, copy=True)
            result_state["delta_comp"] = float(delta_comp)
        except Exception as exc:
            info_text.set_text(f"model failed\n{type(exc).__name__}")
        fig.canvas.draw_idle()
        try:
            fig.canvas.flush_events()
        except Exception:
            pass

    def on_slider_changed(_val) -> None:
        update_model()

"""

GUI_PREVIEW_AFTER = r"""    def compute_preview(state):
        # Worker-side numerical work only. No widgets or Matplotlib objects.
        sed_theta, delta_comp = state
        y_model = evaluate_observed_sed_with_ebl(
            sed_theta, page_gui, e_gui, delta_comp=delta_comp
        )
        intrinsic = evaluate_sed_with_page(sed_theta, page_gui, e_gui)
        metrics = sed_metrics(sed_theta, delta_comp)
        return y_model, intrinsic, metrics

    def display_preview(state, payload, error):
        # Called on the GUI thread, and only for the newest slider state.
        if error is not None:
            info_text.set_text(f"model failed\n{type(error).__name__}")
        else:
            sed_theta, delta_comp = state
            y_model, intrinsic, (chi2_now, loglike_now, _logpost_now) = payload
            valid = np.isfinite(y_model) & (y_model > 0)
            if np.any(valid):
                model_line.set_data(e_gui, y_model)
                view.update_spectrum(e_gui, y_model, sed_theta, lambda: intrinsic)
            info_text.set_text(
                rf"$\ln\mathcal{{L}}={loglike_now:.2f}$" "\n"
                rf"$\chi^2_\nu={chi2_now/dof:.2f}$" "\n"
                rf"$\delta_{{\rm comp}}={delta_comp:.3f}$"
            )
            result_state["sed_theta"] = np.array(sed_theta, dtype=float, copy=True)
            result_state["delta_comp"] = float(delta_comp)
        fig.canvas.draw_idle()

    def preview_state():
        return np.array(slider_theta(), dtype=float, copy=True), float(slider_delta_comp())

    def update_model(_event=None) -> None:
        if not updating["lock"]:
            preview.render_now(preview_state())

    def on_slider_changed(_val) -> None:
        if not updating["lock"]:
            preview.request(preview_state())

"""

GUI_PREVIEW_SETUP_BEFORE = r"""    fig._ssc_prefit_widgets['view'] = view
    update_model()
    plt.show(block=True)
"""

GUI_PREVIEW_SETUP_AFTER = (
    "    from cosmoebl.legacy_compat.visualization import _LatestPreview, _SliderPainter\n"
    r"""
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
"""
)

GUI_FIT_CALLBACK_BEFORE = r"""    callback_ids.append(btn_fit.on_clicked(on_fit_clicked))
"""

GUI_FIT_CALLBACK_AFTER = r"""    callback_ids.append(btn_fit.on_clicked(
        lambda event: preview.exclusive(on_fit_clicked, event)
    ))
"""

GUI_RESET_CALLBACK_BEFORE = r"""    callback_ids.append(btn_reset.on_clicked(on_reset_clicked))
"""

GUI_RESET_CALLBACK_AFTER = r"""    callback_ids.append(btn_reset.on_clicked(
        lambda event: preview.exclusive(on_reset_clicked, event)
    ))
"""

GUI_SAVE_CALLBACK_BEFORE = r"""    callback_ids.append(btn_save.on_clicked(on_save_clicked))
"""

GUI_SAVE_CALLBACK_AFTER = r"""    callback_ids.append(btn_save.on_clicked(
        lambda event: preview.exclusive(on_save_clicked, event)
    ))
"""

GUI_START_CALLBACK_BEFORE = r"""    callback_ids.append(btn_start.on_clicked(on_start_clicked))
"""

GUI_START_CALLBACK_AFTER = r"""    callback_ids.append(btn_start.on_clicked(
        lambda event: preview.exclusive(on_start_clicked, event)
    ))
"""

GUI_CLOSE_CALLBACK_BEFORE = r"""    callback_ids.append(btn_close.on_clicked(on_close_clicked))
"""

GUI_CLOSE_CALLBACK_AFTER = r"""    callback_ids.append(btn_close.on_clicked(
        lambda event: preview.exclusive(on_close_clicked, event)
    ))
"""


# Reject penalty plateaus and keep the metric card separate from action status.
GUI_VALIDITY_0_BEFORE = "    def compute_preview(state):\n"
GUI_VALIDITY_0_AFTER = (
    '    last_valid_values = {"values": None}\n\n    def compute_preview(state):\n'
)
GUI_VALIDITY_1_BEFORE = (
    '            result_state["sed_theta"] = np.array(sed_theta, dtype=float, copy=True)\n'
    '            result_state["delta_comp"] = float(delta_comp)\n'
)
GUI_VALIDITY_1_AFTER = (
    '            result_state["sed_theta"] = np.array(sed_theta, dtype=float, copy=True)\n'
    '            result_state["delta_comp"] = float(delta_comp)\n'
    "            if np.all(np.isfinite([chi2_now, loglike_now, _logpost_now])):\n"
    "                values = dict(zip(SED_PARAM_NAMES, sed_theta))\n"
    '                values["delta_comp"] = delta_comp\n'
    '                last_valid_values["values"] = values\n'
    "            else:\n"
    '                view.set_status("Invalid model at observed energi'
    'es; adjust parameters or fit from a valid start.")\n'
)
GUI_VALIDITY_2_BEFORE = (
    "        x0 = np.clip(to_unit(vals0), 1.0e-6, 1.0 - 1.0e-6)\n"
    "        objective_0 = objective(x0)\n"
)
GUI_VALIDITY_2_AFTER = (
    "        def valid_start(values):\n"
    "            sed = np.asarray([values[name] for name in SED_PARAM_NAMES], dtype=float)\n"
    '            return bool(np.all(np.isfinite(sed_metrics(sed, values["delta_comp"]))))\n'
    "\n"
    "        from cosmoebl.legacy_compat.visualization import _choose_fit_start\n"
    "\n"
    "        start, recovered = _choose_fit_start(\n"
    "            vals0, selected_names,\n"
    '            [last_valid_values["values"], initial_by_name], valid_start,\n'
    "        )\n"
    "        if start is None:\n"
    "            update_model()\n"
    '            view.set_status("Fit not started: no valid initial po'
    'int. Reset or adjust the selected parameters.")\n'
    '            print("Interactive fit not started: no valid initial '
    'point for the selected parameters.")\n'
    "            return\n"
    "        vals0 = start\n"
    "        x0 = np.clip(to_unit(vals0), 1.0e-6, 1.0 - 1.0e-6)\n"
    "        if not valid_start(from_unit(x0)):\n"
    "            update_model()\n"
    '            view.set_status("Fit not started: the interior starti'
    'ng point is invalid. Adjust initial parameters.")\n'
    "            return\n"
    "        objective_0 = objective(x0)\n"
    "        if recovered:\n"
    '            print("Current sliders give an invalid likelihood; re'
    'starting from valid saved initial values.")\n'
)
GUI_VALIDITY_3_BEFORE = "            objective_1 = objective(best_u)\n"
GUI_VALIDITY_3_AFTER = (
    "            objective_1 = objective(best_u)\n"
    "            valid_result = valid_start(best_vals)\n"
    "            improved = valid_result and np.isfinite(objective_1) "
    "and objective_1 <= objective_0\n"
    "            if not improved:\n"
    "                best_u = x0\n"
    "                best_vals = from_unit(x0)\n"
    "                objective_1 = objective_0\n"
)
GUI_VALIDITY_4_BEFORE = (
    "            info_text.set_text(\n"
    '                "Fast Nelder-Mead done\\n"\n'
    '                f"success={result.success}\\n"\n'
    '                rf"$-2\\ln P={objective_1:.2f}$" "\\n"\n'
    "                rf\"$\\delta_{{\\rm comp}}={best_vals['delta_comp']:.3f}$\"\n"
    "            )"
)
GUI_VALIDITY_4_AFTER = (
    "            if not improved:\n"
    '                status = "Nelder-Mead returned no valid improveme'
    'nt; retained the valid starting point."\n'
    "            elif result.success:\n"
    '                status = "Nelder-Mead converged."\n'
    "            else:\n"
    '                status = f"Nelder-Mead stopped; valid result retained. {result.message}"\n'
    "            if recovered:\n"
    '                status = "Recovered valid start. " + status\n'
    "            view.set_status(status)"
)
GUI_VALIDITY_5_BEFORE = (
    "info_text.set_text(\n"
    '            "Running fast Nelder-Mead...\\n"\n'
    '            f"Fitting {len(selected_names)} selected parameters\\n"\n'
    '            rf"$-2\\ln P={objective_0:.2f}$"\n'
    "        )"
)
GUI_VALIDITY_5_AFTER = (
    'view.set_status(f"Running Nelder-Mead on {len(selected_names)} parameters"\n'
    '                            + (" from a recovered valid start." if recovered else "."))'
)
GUI_VALIDITY_6_BEFORE = 'info_text.set_text(f"Initial parameters saved\\n{saved.name}")'
GUI_VALIDITY_6_AFTER = 'view.set_status(f"Initial parameters saved\\n{saved.name}")'
GUI_VALIDITY_7_BEFORE = 'info_text.set_text("Initial slider values restored")'
GUI_VALIDITY_7_AFTER = 'view.set_status("Initial slider values restored")'
GUI_VALIDITY_8_BEFORE = 'info_text.set_text(f"model failed\\n{type(error).__name__}")'
GUI_VALIDITY_8_AFTER = 'view.set_status(f"model failed\\n{type(error).__name__}")'
GUI_VALIDITY_9_BEFORE = 'info_text.set_text(f"Nelder-Mead failed\\n{type(exc).__name__}")'
GUI_VALIDITY_9_AFTER = 'view.set_status(f"Nelder-Mead failed\\n{type(exc).__name__}")'
GUI_VALIDITY_10_BEFORE = 'info_text.set_text(f"Save failed\\n{type(exc).__name__}: {exc}")'
GUI_VALIDITY_10_AFTER = 'view.set_status(f"Save failed\\n{type(exc).__name__}: {exc}")'
GUI_VALIDITY_11_BEFORE = (
    'info_text.set_text(f"Save failed; run not started\\n{type(exc).__name__}: {exc}")'
)
GUI_VALIDITY_11_AFTER = (
    'view.set_status(f"Save failed; run not started\\n{type(exc).__name__}: {exc}")'
)
GUI_VALIDITY_12_BEFORE = (
    "            info_text.set_text(\n"
    '                rf"$\\ln\\mathcal{{L}}={loglike_now:.2f}$" "\\n"\n'
    '                rf"$\\chi^2_\\nu={chi2_now/dof:.2f}$" "\\n"\n'
    '                rf"$\\delta_{{\\rm comp}}={delta_comp:.3f}$"\n'
    "            )"
)
GUI_VALIDITY_12_AFTER = (
    "            from cosmoebl.legacy_compat.visualization import _format_prefit_metrics\n"
    "\n"
    "            info_text.set_text(_format_prefit_metrics(chi2_now, loglike_now, delta_comp, dof))"
)
GUI_VALIDITY_13_BEFORE = '            view.set_status(f"model failed\\n{type(error).__name__}")'
GUI_VALIDITY_13_AFTER = (
    '            view.set_status(f"model failed\\n{type(error).__name__}")\n'
    "            from cosmoebl.legacy_compat.visualization import _format_prefit_metrics\n"
    "\n"
    "            info_text.set_text(_format_prefit_metrics(np.inf, -np.inf, state[1], dof))"
)

#: (anchor, replacement, expected number of matches). Insertions repeat the
#: anchor inside the replacement; substitutions do not.
EDITS: list[tuple[str, str, int]] = [
    # 1. loader before the first table, then the two apply points
    ("COSMO_QSO_INIT = {\n", LOADER + "COSMO_QSO_INIT = {\n", 1),
    ("RELATION_CONFIGS = {\n", APPLY_BACKGROUND + "RELATION_CONFIGS = {\n", 1),
    (
        "JOINT_PARAM_NAMES = COSMO_PARAM_NAMES + SED_PARAM_NAMES + COMPLETENESS_PARAM_NAMES\n",
        APPLY_MODEL
        + "JOINT_PARAM_NAMES = COSMO_PARAM_NAMES + SED_PARAM_NAMES + COMPLETENESS_PARAM_NAMES\n",
        1,
    ),
    # 2. the two Nelder-Mead tolerances
    (
        'GUI_NM_ADAPTIVE = os.environ.get("GUI_NM_ADAPTIVE", "1").strip().lower() '
        'not in {"0", "false", "no"}\n',
        'GUI_NM_ADAPTIVE = os.environ.get("GUI_NM_ADAPTIVE", "1").strip().lower() '
        'not in {"0", "false", "no"}\n'
        'GUI_NM_XATOL = float(os.environ.get("GUI_NM_XATOL", "1.0e-3"))\n'
        'GUI_NM_FATOL = float(os.environ.get("GUI_NM_FATOL", "1.0e-2"))\n',
        1,
    ),
    (
        '                    "xatol": 1.0e-3,\n                    "fatol": 1.0e-2,\n',
        '                    "xatol": GUI_NM_XATOL,\n                    "fatol": GUI_NM_FATOL,\n',
        2,
    ),
    # 3. the engine constant and the two dispatches
    (
        "EXACT_EBL_SETTINGS = EXACT_EBL_PROFILES[EXACT_EBL_PROFILE]\n",
        "EXACT_EBL_SETTINGS = EXACT_EBL_PROFILES[EXACT_EBL_PROFILE]\n\n" + ENGINE,
        1,
    ),
    (CENTRAL_BEFORE, CENTRAL_AFTER, 1),
    (UNCERTAINTY_BEFORE, UNCERTAINTY_AFTER, 1),
    # 4. record which engine produced the numbers
    (
        '        f.write(f"EXACT_EBL_PROFILE = {EXACT_EBL_PROFILE}\\n")\n',
        '        f.write(f"EXACT_EBL_PROFILE = {EXACT_EBL_PROFILE}\\n")\n'
        '        f.write(f"EXACT_EBL_ENGINE = {EXACT_EBL_ENGINE}\\n")\n',
        1,
    ),
    (
        '        print(f"  exact profile = {EXACT_EBL_PROFILE}")\n',
        '        print(f"  exact profile = {EXACT_EBL_PROFILE}")\n'
        '        print(f"  exact engine = {EXACT_EBL_ENGINE}")\n',
        1,
    ),
    # 5. selectable GUI coordinates and save/reset/start controls
    (GUI_DESCRIPTION_BEFORE, GUI_DESCRIPTION_AFTER, 1),
    (GUI_CONSTANTS_BEFORE, GUI_CONSTANTS_AFTER, 1),
    (AUTOMATED_GUI_SELECTION_BEFORE, AUTOMATED_GUI_SELECTION_AFTER, 1),
    (GUI_VALUES_BEFORE, GUI_VALUES_AFTER, 1),
    (
        "    dof = max(len(y_measure) - npars, 1)\n",
        "    dof = max(len(y_measure) - len(all_gui_param_names), 1)\n",
        1,
    ),
    (GUI_BUTTONS_BEFORE, GUI_BUTTONS_AFTER, 1),
    (GUI_ACCESSORS_BEFORE, GUI_ACCESSORS_AFTER, 1),
    (GUI_FIT_SELECTION_BEFORE, GUI_FIT_SELECTION_AFTER, 1),
    (GUI_UNIT_BEFORE, GUI_UNIT_AFTER, 1),
    (GUI_FROM_UNIT_BEFORE, GUI_FROM_UNIT_AFTER, 1),
    (GUI_SET_SLIDERS_BEFORE, GUI_SET_SLIDERS_AFTER, 1),
    (GUI_CLOSE_BEFORE, GUI_CLOSE_AFTER, 1),
    # Presentation only: use the packaged responsive view, keeping all callbacks.
    (
        "    update_model()\n    plt.show(block=True)\n",
        "    from cosmoebl.legacy_compat.visualization import _style_prefit_window\n\n"
        "    view = _style_prefit_window(\n"
        "        fig, ax, sliders, gui_param_names,\n"
        "        [btn_fit, btn_reset, btn_save, btn_start, btn_close],\n"
        "        model_line, info_text, source=SOURCE_NAME, redshift=REDSHIFT,\n"
        "    )\n"
        "    fig._ssc_prefit_widgets['view'] = view\n"
        "    update_model()\n    plt.show(block=True)\n",
        1,
    ),
    (
        "                model_line.set_data(e_gui, y_model)\n",
        "                model_line.set_data(e_gui, y_model)\n"
        "                view.update_spectrum(\n"
        "                    e_gui, y_model, sed_theta,\n"
        "                    lambda: evaluate_sed_with_page(sed_theta, page_gui, e_gui),\n"
        "                )\n",
        1,
    ),
    (
        "            f\"free: {', '.join(selected_names)}\\n\"\n",
        '            f"Fitting {len(selected_names)} selected parameters\\n"\n',
        1,
    ),
    # Real newlines between raw math strings, before the first canvas draw.
    (
        '        rf"$\\ln\\mathcal{{L}}={loglike:.2f}$\\n$\\c'
        "hi^2_\\nu={chi2/dof:.2f}$\\n$\\delta_{{\\rm comp}}={"
        'delta_comp_initial:.3f}$",',
        '        rf"$\\ln\\mathcal{{L}}={loglike:.2f}$" "\\n'
        '" rf"$\\chi^2_\\nu={chi2/dof:.2f}$" "\\n" rf"$\\delt'
        'a_{{\\rm comp}}={delta_comp_initial:.3f}$",',
        1,
    ),
    (
        '                rf"$\\ln\\mathcal{{L}}={loglike_now:.2f}$\\n"',
        '                rf"$\\ln\\mathcal{{L}}={loglike_now:.2f}$" "\\n"',
        1,
    ),
    (
        '                rf"$\\chi^2_\\nu={chi2_now/dof:.2f}$\\n"',
        '                rf"$\\chi^2_\\nu={chi2_now/dof:.2f}$" "\\n"',
        1,
    ),
    (
        '                rf"$-2\\ln P={objective_1:.2f}$\\n"',
        '                rf"$-2\\ln P={objective_1:.2f}$" "\\n"',
        1,
    ),
    # Coalesce background previews; optimizer callbacks remain exclusive.
    (GUI_PREVIEW_BEFORE, GUI_PREVIEW_AFTER, 1),
    (GUI_PREVIEW_SETUP_BEFORE, GUI_PREVIEW_SETUP_AFTER, 1),
    (GUI_FIT_CALLBACK_BEFORE, GUI_FIT_CALLBACK_AFTER, 1),
    (GUI_RESET_CALLBACK_BEFORE, GUI_RESET_CALLBACK_AFTER, 1),
    (GUI_SAVE_CALLBACK_BEFORE, GUI_SAVE_CALLBACK_AFTER, 1),
    (GUI_START_CALLBACK_BEFORE, GUI_START_CALLBACK_AFTER, 1),
    (GUI_CLOSE_CALLBACK_BEFORE, GUI_CLOSE_CALLBACK_AFTER, 1),
    # GUI-only fit validity and persistent three-line metrics.
    (GUI_VALIDITY_0_BEFORE, GUI_VALIDITY_0_AFTER, 1),
    (GUI_VALIDITY_1_BEFORE, GUI_VALIDITY_1_AFTER, 1),
    (GUI_VALIDITY_2_BEFORE, GUI_VALIDITY_2_AFTER, 1),
    (GUI_VALIDITY_3_BEFORE, GUI_VALIDITY_3_AFTER, 1),
    (GUI_VALIDITY_4_BEFORE, GUI_VALIDITY_4_AFTER, 1),
    (GUI_VALIDITY_5_BEFORE, GUI_VALIDITY_5_AFTER, 1),
    (GUI_VALIDITY_6_BEFORE, GUI_VALIDITY_6_AFTER, 1),
    (GUI_VALIDITY_7_BEFORE, GUI_VALIDITY_7_AFTER, 1),
    (GUI_VALIDITY_8_BEFORE, GUI_VALIDITY_8_AFTER, 1),
    (GUI_VALIDITY_9_BEFORE, GUI_VALIDITY_9_AFTER, 1),
    (GUI_VALIDITY_10_BEFORE, GUI_VALIDITY_10_AFTER, 1),
    (GUI_VALIDITY_11_BEFORE, GUI_VALIDITY_11_AFTER, 1),
    (GUI_VALIDITY_12_BEFORE, GUI_VALIDITY_12_AFTER, 1),
    (GUI_VALIDITY_13_BEFORE, GUI_VALIDITY_13_AFTER, 1),
    # Four-line SED statistics, including likelihood-based BIC.
    (
        "    dof = max(len(y_measure) - len(all_gui_param_names), 1)\n",
        "    from cosmoebl.legacy_compat.visualization import _format_prefit_metrics\n\n"
        "    n_sed_data = len(y_measure)\n"
        "    n_sed_parameters = len(all_gui_param_names)\n",
        1,
    ),
    (
        '        rf"$\\ln\\mathcal{{L}}={loglike:.2f}$" "\\n" '
        'rf"$\\chi^2_\\nu={chi2/dof:.2f}$" "\\n" '
        'rf"$\\delta_{{\\rm comp}}={delta_comp_initial:.3f}$",\n',
        "        _format_prefit_metrics(chi2, loglike, n_sed_data, n_sed_parameters),\n",
        1,
    ),
    (
        "_format_prefit_metrics(np.inf, -np.inf, state[1], dof)",
        "_format_prefit_metrics(np.inf, -np.inf, n_sed_data, n_sed_parameters)",
        1,
    ),
    (
        "_format_prefit_metrics(chi2_now, loglike_now, delta_comp, dof)",
        "_format_prefit_metrics(chi2_now, loglike_now, n_sed_data, n_sed_parameters)",
        1,
    ),
]


# Canonical LPPL index; only agnpy adapter slots retain their API name.
EDITS += [
    (
        "\n            k, p1, p2_internal, gamma_b, gamma_min, gamma_max = args[:6]\n",
        "\n            k, s, p2_internal, gamma_b, gamma_min, gamma_max = args[:6]\n",
        1,
    ),
    ("\n            p1 = self.p1\n", "\n            s = self.p1\n", 1),
    ("\n            -p1_val,\n", "\n            -s_val,\n", 2),
    ("\n            -(p1_val + r * log_y),\n", "\n            -(s_val + r * log_y),\n", 1),
    ("\n            -(p1_val + r_val * log_y),\n", "\n            -(s_val + r_val * log_y),\n", 1),
    ("\n            p1_val,\n", "\n            s_val,\n", 1),
    (
        "\n            p1_val + 2.0 * r_val * log_y,\n",
        "\n            s_val + 2.0 * r_val * log_y,\n",
        1,
    ),
    (
        '\n            - chunk[:, indices["p1"]][:, None] * log_y\n',
        '\n            - chunk[:, indices["s"]][:, None] * log_y\n',
        1,
    ),
    ('\n            "p1": r"$p_1$",\n', '\n            "s": r"$s$",\n', 1),
    ("\n        2.558,   # p1\n", "\n        2.558,   # s\n", 1),
    (
        "\n        p1_val = float(self._plain_value(p1))\n",
        "\n        s_val = float(self._plain_value(s))\n",
        1,
    ),
    ("\n        p1,\n", "\n        s,\n", 1),
    (
        "\n        LPPL branch, d ln(n) / d ln(gamma) = -p1 - 2 r log10(gamma/gamma_b).\n",
        "\n        LPPL branch, d ln(n) / d ln(gamma) = -s - 2 r log10(gamma/gamma_b).\n",
        1,
    ),
    (
        "\n        p1_val = float(BrokenPowerLawLogParabola._plain_value(p1))\n",
        "\n        s_val = float(BrokenPowerLawLogParabola._plain_value(s))\n",
        1,
    ),
    ('\n        "p1": r"$p_1$",\n', '\n        "s": r"$s$",\n', 1),
    ('\n        p1=vals["p1"],\n', '\n        p1=vals["s"],\n', 1),
    ('\n        - float(vals["p1"]) * log_y\n', '\n        - float(vals["s"]) * log_y\n', 1),
    ('\n    "p1",\n', '\n    "s",\n', 3),
    ('\n    "p1": (1.0, 4.0),\n', '\n    "s": (1.0, 4.0),\n', 1),
    (
        "\n    # below gamma_b: n_e = k (gamma/gamma_b)^(-p1)\n",
        "\n    # below gamma_b: n_e = k (gamma/gamma_b)^(-s)\n",
        1,
    ),
    (
        "\n    # above gamma_b: n_e = k 10^[-p1 log_y - r log_y^2]\n",
        "\n    # above gamma_b: n_e = k 10^[-s log_y - r log_y^2]\n",
        1,
    ),
]


# One parameter list drives the visible sliders and their optimization.
EDITS += [
    (
        "GUI_NM_FIT_PARAMETER_NAMES = json.loads(\n    os.environ.get("
        '"GUI_NM_FIT_PARAMETER_NAMES", json.dumps(GUI_PARAMETER_NAMES'
        "))\n)",
        "GUI_NM_FIT_PARAMETER_NAMES = list(GUI_PARAMETER_NAMES)",
        1,
    ),
    (
        "        selected_names = list(GUI_NM_FIT_PARAMETER_NAMES)\n",
        "        selected_names = list(gui_param_names)\n",
        1,
    ),
    (
        "            visible_parameters=GUI_PARAMETER_NAMES,\n        "
        "    nelder_mead_parameters=GUI_NM_FIT_PARAMETER_NAMES,\n",
        "            visible_parameters=GUI_PARAMETER_NAMES,\n",
        1,
    ),
    (
        "    n_sed_parameters = len(all_gui_param_names)\n",
        "    n_sed_parameters = len(gui_param_names)\n",
        1,
    ),
    (
        "    initial_theta = repair_joint_theta(np.asarray(initial_th"
        "eta, dtype=float))\n    cosmo_theta, sed_initial = split_join"
        "t_theta(initial_theta)\n",
        "    from cosmoebl.legacy_compat.visualization import _restor"
        "e_hidden_initials\n\n    initial_theta = _restore_hidden_initi"
        "als(\n        repair_joint_theta(np.asarray(initial_theta, dt"
        "ype=float)),\n        JOINT_INIT, JOINT_PARAM_NAMES, GUI_PARA"
        "METER_NAMES,\n    )\n    cosmo_theta, sed_initial = split_join"
        "t_theta(initial_theta)\n",
        1,
    ),
    (
        "    joint_final = repair_joint_theta(\n        np.concatenate"
        "([cosmo_theta, sed_final, [delta_comp_final]])\n    )\n",
        "    joint_final = _restore_hidden_initials(\n        repair_j"
        "oint_theta(np.concatenate([cosmo_theta, sed_final, [delta_co"
        "mp_final]])),\n        JOINT_INIT, JOINT_PARAM_NAMES, GUI_PAR"
        "AMETER_NAMES,\n    )\n",
        1,
    ),
    (
        "    as sliders and which of those the GUI Nelder--Mead button optimizes. The PAge\n",
        "    as sliders and fits those same parameters. Hidden values"
        " retain their YAML\n    initial values. The PAge\n",
        1,
    ),
]


# The desktop window exposes four actions; native title-bar closing remains available.
EDITS += [
    (
        "    ax_close = fig.add_axes([0.80, 0.08, 0.18, 0.06])\n"
        '    btn_close = Button(ax_close, "Close window")\n'
        "\n"
        '    updating = {"lock": False}',
        '    updating = {"lock": False}',
        1,
    ),
    (
        "    def on_close_clicked(_event) -> None:\n"
        "        accept_current_values()\n"
        "        plt.close(fig)\n"
        "\n"
        "    callback_ids = []",
        "    callback_ids = []",
        1,
    ),
    (
        "    callback_ids.append(btn_close.on_clicked(\n"
        "        lambda event: preview.exclusive(on_close_clicked, event)\n"
        "    ))\n"
        "\n"
        "    fig._ssc_prefit_widgets = {",
        "\n    fig._ssc_prefit_widgets = {",
        1,
    ),
    (
        "[btn_fit, btn_reset, btn_save, btn_start, btn_close]",
        "[btn_fit, btn_reset, btn_save, btn_start]",
        2,
    ),
]


# Opt-in cosmology/QSO sliders use the existing full joint likelihood.
EDITS += [
    (
        "    and cosmology/quasar portions of the joint initial vector remain unchang"
        "ed.\n"
        "    Closing the window returns the displayed SSC and completeness values as "
        "the\n",
        "    expansion and cosmology/quasar parameters can also be selected; their fi"
        "t\n"
        "    uses the complete joint likelihood. Closing returns the displayed values"
        " as the\n",
        1,
    ),
    (
        '    print("The GUI changes the YAML-selected SSC/completeness parameters in '
        'the joint MCMC initial centre.")',
        '    print("The GUI changes only the YAML-selected parameters in the joint MC'
        'MC initial centre.")',
        1,
    ),
    (
        "    lower_by_name = dict(zip(all_gui_param_names, all_gui_lower))",
        "    joint_fit = any(name in JOINT_PARAM_NAMES[:len(cosmo_theta)] for name in"
        " GUI_PARAMETER_NAMES)\n"
        "    if joint_fit:\n"
        "        all_gui_param_names = list(JOINT_PARAM_NAMES)\n"
        "        all_gui_lower = JOINT_LOWER\n"
        "        all_gui_upper = JOINT_UPPER\n"
        "        all_gui_initial = initial_theta.copy()\n"
        "    lower_by_name = dict(zip(all_gui_param_names, all_gui_lower))",
        1,
    ),
    (
        "    chi2, loglike, _logpost = sed_metrics(sed_initial, delta_comp_initial)\n"
        "    from cosmoebl.legacy_compat.visualization import _format_prefit_metrics\n"
        "\n"
        "    n_sed_data = len(y_measure)\n"
        "    n_sed_parameters = len(gui_param_names)\n",
        "    def theta_from_values(values):\n"
        "        theta = initial_theta.copy()\n"
        "        for index, name in enumerate(JOINT_PARAM_NAMES):\n"
        "            if name in values:\n"
        "                theta[index] = values[name]\n"
        "        return theta\n"
        "\n"
        "    def page_from_values(values):\n"
        "        if not joint_fit:\n"
        "            return page_gui\n"
        "        cosmo, _sed = split_joint_theta(theta_from_values(values))\n"
        "        params = unpack_free_cosmo_theta(cosmo)\n"
        '        return PAge(params["t0"], params["H0"], params["q0"])\n'
        "\n"
        "    def fit_metrics(values):\n"
        "        if not joint_fit:\n"
        "            sed = np.asarray([values[name] for name in SED_PARAM_NAMES], dty"
        "pe=float)\n"
        '            return sed_metrics(sed, values["delta_comp"])\n'
        "        try:\n"
        "            components = log_likelihood_components_joint(theta_from_values(v"
        "alues))\n"
        '            if not components.get("valid", False):\n'
        "                return np.inf, -np.inf, -np.inf\n"
        "            return (\n"
        '                float(components["chi2_total_residual_only"]),\n'
        '                float(components["lnL_total"]),\n'
        '                float(components["log_posterior_total"]),\n'
        "            )\n"
        "        except Exception:\n"
        "            return np.inf, -np.inf, -np.inf\n"
        "\n"
        "    chi2, loglike, _logpost = fit_metrics(initial_by_name)\n"
        "    from cosmoebl.legacy_compat.visualization import _format_prefit_metrics\n"
        "\n"
        "    n_sed_data = len(y_measure)\n"
        "    if joint_fit:\n"
        "        n_sed_data += len(HZ_DATA)\n"
        '        n_sed_data += int(SN_DATA.attrs.get("sn_cache", {}).get("n_sn", len('
        "SN_DATA)))\n"
        '        if COSMO_CONFIG["uses_qso"]:\n'
        '            n_sed_data += int(QSO_DATA.attrs.get("qso_cache", {}).get("n_qso'
        '", len(QSO_DATA)))\n'
        "    n_sed_parameters = len(gui_param_names)\n",
        1,
    ),
    (
        "    def nice_label(name: str) -> str:\n        return {\n",
        "    def nice_label(name: str) -> str:\n"
        "        return {\n"
        '            "t0": r"$t_0$",\n'
        '            "H0": r"$H_0$",\n'
        '            "q0": r"$q_0$",\n'
        '            "MB": r"$M_B$",\n'
        '            "delta": r"$\\delta$",\n'
        '            "beta": r"$\\beta$",\n'
        '            "gamma": r"$\\gamma$",\n'
        '            "alpha": r"$\\alpha$",\n',
        1,
    ),
    (
        '    result_state = {\n        "sed_theta": np.array(sed_initial, dtype=float, copy=True),',
        "    result_state = {\n"
        '        "joint_theta": initial_theta.copy(),\n'
        '        "sed_theta": np.array(sed_initial, dtype=float, copy=True),',
        1,
    ),
    (
        "        sed_theta, delta_comp = state\n"
        "        y_model = evaluate_observed_sed_with_ebl(\n"
        "            sed_theta, page_gui, e_gui, delta_comp=delta_comp\n"
        "        )\n"
        "        intrinsic = evaluate_sed_with_page(sed_theta, page_gui, e_gui)\n"
        "        metrics = sed_metrics(sed_theta, delta_comp)\n",
        "        sed_theta = np.asarray([state[name] for name in SED_PARAM_NAMES], dt"
        "ype=float)\n"
        '        delta_comp = state["delta_comp"]\n'
        "        page = page_from_values(state)\n"
        "        y_model = evaluate_observed_sed_with_ebl(\n"
        "            sed_theta, page, e_gui, delta_comp=delta_comp\n"
        "        )\n"
        "        intrinsic = evaluate_sed_with_page(sed_theta, page, e_gui)\n"
        "        metrics = fit_metrics(state)\n",
        1,
    ),
    (
        "            sed_theta, delta_comp = state\n"
        "            y_model, intrinsic, (chi2_now, loglike_now, _logpost_now) = payl"
        "oad",
        "            sed_theta = np.asarray([state[name] for name in SED_PARAM_NAMES]"
        ", dtype=float)\n"
        '            delta_comp = state["delta_comp"]\n'
        "            y_model, intrinsic, (chi2_now, loglike_now, _logpost_now) = payl"
        "oad",
        1,
    ),
    (
        "                view.update_spectrum(e_gui, y_model, sed_theta, lambda: intrinsic)",
        "                view.update_spectrum(e_gui, y_model, theta_from_values(state"
        ")[:-1], lambda: intrinsic)",
        1,
    ),
    (
        "                values = dict(zip(SED_PARAM_NAMES, sed_theta))\n"
        '                values["delta_comp"] = delta_comp\n'
        '                last_valid_values["values"] = values',
        '                last_valid_values["values"] = dict(state)',
        1,
    ),
    (
        "    def preview_state():\n"
        "        return np.array(slider_theta(), dtype=float, copy=True), float(slide"
        "r_delta_comp())",
        "    def preview_state():\n        return slider_values_dict()",
        1,
    ),
    (
        "            _chi2_value, _lnlike_value, logpost_value = sed_metrics(\n"
        "                sed_theta,\n"
        "                delta_comp,\n"
        "            )",
        "            if joint_fit:\n"
        "                _chi2_value, _lnlike_value, logpost_value = fit_metrics(vals"
        ")\n"
        "                objective_value = -2.0 * logpost_value\n"
        "                return objective_value if np.isfinite(objective_value) else "
        "1.0e90\n"
        "            _chi2_value, _lnlike_value, logpost_value = sed_metrics(\n"
        "                sed_theta,\n"
        "                delta_comp,\n"
        "            )",
        1,
    ),
    (
        "        def valid_start(values):\n"
        "            sed = np.asarray([values[name] for name in SED_PARAM_NAMES], dty"
        "pe=float)\n"
        '            return bool(np.all(np.isfinite(sed_metrics(sed, values["delta_co'
        'mp"]))))',
        "        def valid_start(values):\n"
        "            return bool(np.all(np.isfinite(fit_metrics(values))))",
        1,
    ),
    (
        "    def accept_current_values() -> None:\n"
        '        result_state["sed_theta"] = slider_theta()',
        "    def accept_current_values() -> None:\n"
        '        result_state["joint_theta"] = theta_from_values(slider_values_dict()'
        ")\n"
        '        result_state["sed_theta"] = slider_theta()',
        1,
    ),
    (
        "    from cosmoebl.legacy_compat.visualization import _LatestPreview, _Slider"
        "Painter\n"
        "\n"
        "    preview = _LatestPreview",
        "    if joint_fit:\n"
        '        view.subtitle.set_text("Synchrotron + SSC + EBL · joint H(z), SNe, q'
        'uasar and SED statistics")\n'
        '        view.set_status("Joint Nelder-Mead uses all four data sets; unlisted'
        ' parameters stay at YAML initial values.")\n'
        "    from cosmoebl.legacy_compat.visualization import _LatestPreview, _Slider"
        "Painter\n"
        "\n"
        "    preview = _LatestPreview",
        1,
    ),
    (
        "        repair_joint_theta(np.concatenate([cosmo_theta, sed_final, [delta_comp_final]])),",
        '        repair_joint_theta(result_state["joint_theta"]),',
        1,
    ),
    (
        '    print("\\nInteractive prefit finished. Current SSC and delta_comp values '
        'will be used in the joint MCMC initial centre:")\n'
        "    for name, value in zip(SED_PARAM_NAMES, sed_final):\n"
        '        print(f"  {name:<40s} val={value:.6g}")\n'
        "    print(f\"  {'delta_comp':<40s} val={delta_comp_final:.6g}\")",
        '    print("\\nInteractive prefit finished. Current values will be used in the'
        ' joint MCMC initial centre:")\n'
        "    for name, value in zip(JOINT_PARAM_NAMES, joint_final):\n"
        '        print(f"  {name:<40s} val={value:.6g}")',
        1,
    ),
]


# Permit the complete joint block while preserving the historical default selection.
EDITS += [
    (
        '_GUI_ALL_PARAMETER_NAMES = [\n    "log10_k",',
        "_GUI_ALL_PARAMETER_NAMES = [\n"
        '    "t0", "H0", "q0", "MB", "delta", "beta", "gamma", "alpha",\n'
        '    "log10_k",',
        1,
    ),
    (
        "json.dumps(_GUI_ALL_PARAMETER_NAMES))",
        "json.dumps(_GUI_ALL_PARAMETER_NAMES[8:]))",
        1,
    ),
]


# Use a linear redshift axis in both panels of the joint SNe Hubble diagram.
# The model grid, posterior bands and residuals are unchanged.
EDITS += [
    (
        '    ax.set_xscale("log")\n    ax.set_xlim(left=z_sn_min_plot)',
        '    ax.set_xscale("linear")\n    ax.set_xlim(left=-0.1)',
        1,
    ),
    (
        '    axr.set_xscale("log")\n    axr.set_xlim(left=z_sn_min_plot)',
        '    axr.set_xscale("linear")\n    axr.set_xlim(left=-0.1)',
        1,
    ),
]


# Optional supplementary exports; likelihoods and retained tables stay unchanged.
EDITS += [
    (
        'MAKE_SED_PLOT = os.environ.get("MAKE_SED_PLOT", "1").strip().lower() not in {"'
        '0", "false", "no"}',
        'MAKE_SED_PLOT = os.environ.get("MAKE_SED_PLOT", "1").strip().lower() not in {"'
        '0", "false", "no"}\n'
        'WRITE_SUPPLEMENTARY_FILES = os.environ.get("WRITE_SUPPLEMENTARY_FILES", "1").s'
        'trip().lower() not in {"0", "false", "no"}',
        1,
    ),
    (
        "    contribution_df.to_csv(contribution_csv, index=False)",
        "    if WRITE_SUPPLEMENTARY_FILES:\n"
        "        contribution_df.to_csv(contribution_csv, index=False)",
        1,
    ),
    (
        "    sed_fit_statistics_df.to_csv(sed_fit_statistics_csv, index=False)",
        "    if WRITE_SUPPLEMENTARY_FILES:\n"
        "        sed_fit_statistics_df.to_csv(sed_fit_statistics_csv, index=False)",
        1,
    ),
    (
        "    attenuation_file = outdir / f\"{SOURCE_NAME.replace('/', '_')}_joint_map_ta"
        'u_transmission_{mode_tag}.csv"\n'
        "    pd.DataFrame(\n"
        "        {\n"
        '            "energy_eV": E_plot,\n'
        '            "energy_TeV": E_plot / 1.0e12,\n'
        '            "delta_comp": np.full_like(E_plot, delta_comp, dtype=float),\n'
        '            "A_comp": np.full_like(\n'
        "                E_plot, completeness_amplitude(delta_comp), dtype=float\n"
        "            ),\n"
        '            "tau": tau_plot,\n'
        '            "sigma_tau_S21_physical": sigma_tau_plot,\n'
        '            "transmission_exp_minus_tau": transmission_plot,\n'
        '            "ebl_flux_uncertainty_1sigma_linear": observed_flux * sigma_tau_pl'
        "ot,\n"
        '            "intrinsic_syn_flux": syn_flux,\n'
        '            "intrinsic_ssc_flux": ssc_flux,\n'
        '            "intrinsic_total_flux": intrinsic_flux,\n'
        '            "ebl_absorbed_total_flux": observed_flux,\n'
        "        }\n"
        "    ).to_csv(attenuation_file, index=False)\n"
        '    print(f"Saved MAP optical-depth and SED curves to: {attenuation_file}")',
        "    if WRITE_SUPPLEMENTARY_FILES:\n"
        "        attenuation_file = outdir / f\"{SOURCE_NAME.replace('/', '_')}_joint_ma"
        'p_tau_transmission_{mode_tag}.csv"\n'
        "        pd.DataFrame(\n"
        "            {\n"
        '                "energy_eV": E_plot,\n'
        '                "energy_TeV": E_plot / 1.0e12,\n'
        '                "delta_comp": np.full_like(E_plot, delta_comp, dtype=float),\n'
        '                "A_comp": np.full_like(\n'
        "                    E_plot, completeness_amplitude(delta_comp), dtype=float\n"
        "                ),\n"
        '                "tau": tau_plot,\n'
        '                "sigma_tau_S21_physical": sigma_tau_plot,\n'
        '                "transmission_exp_minus_tau": transmission_plot,\n'
        '                "ebl_flux_uncertainty_1sigma_linear": observed_flux * sigma_ta'
        "u_plot,\n"
        '                "intrinsic_syn_flux": syn_flux,\n'
        '                "intrinsic_ssc_flux": ssc_flux,\n'
        '                "intrinsic_total_flux": intrinsic_flux,\n'
        '                "ebl_absorbed_total_flux": observed_flux,\n'
        "            }\n"
        "        ).to_csv(attenuation_file, index=False)\n"
        '        print(f"Saved MAP optical-depth and SED curves to: {attenuation_file}"'
        ")",
        1,
    ),
    (
        "        pd.DataFrame({\n"
        '            "corner_index": np.arange(NDIM_JOINT, dtype=int),\n'
        '            "parameter": EXPECTED_ALL_SAMPLED_PARAM_NAMES,\n'
        '            "status": ["sampled"] * NDIM_JOINT,\n'
        "        }).to_csv(corner_parameter_manifest, index=False)",
        "        if WRITE_SUPPLEMENTARY_FILES:\n"
        "            pd.DataFrame({\n"
        '                "corner_index": np.arange(NDIM_JOINT, dtype=int),\n'
        '                "parameter": EXPECTED_ALL_SAMPLED_PARAM_NAMES,\n'
        '                "status": ["sampled"] * NDIM_JOINT,\n'
        "            }).to_csv(corner_parameter_manifest, index=False)",
        1,
    ),
    (
        '        f.write(f"Saved chi-square contribution CSV: {contribution_csv}\\n")',
        "        if WRITE_SUPPLEMENTARY_FILES:\n"
        '            f.write(f"Saved chi-square contribution CSV: {contribution_csv}\\n"'
        ")",
        1,
    ),
    (
        '        f.write(f"Saved SED-only fit-statistics CSV: {sed_fit_statistics_csv}\\n")',
        "        if WRITE_SUPPLEMENTARY_FILES:\n"
        '            f.write(f"Saved SED-only fit-statistics CSV: {sed_fit_statistics_c'
        'sv}\\n")',
        1,
    ),
    (
        '    print(f"Saved chi-square contributions: {contribution_csv}")',
        "    if WRITE_SUPPLEMENTARY_FILES:\n"
        '        print(f"Saved chi-square contributions: {contribution_csv}")',
        1,
    ),
    (
        '    print(f"Saved SED-only fit statistics: {sed_fit_statistics_csv}")',
        "    if WRITE_SUPPLEMENTARY_FILES:\n"
        '        print(f"Saved SED-only fit statistics: {sed_fit_statistics_csv}")',
        1,
    ),
    (
        '    fig.savefig(plot_file, dpi=150, bbox_inches="tight")',
        "    if WRITE_SUPPLEMENTARY_FILES:\n"
        '        fig.savefig(plot_file, dpi=150, bbox_inches="tight")',
        1,
    ),
    (
        '    print(f"Saved reference-style SED plot to: {plot_file}")',
        "    if WRITE_SUPPLEMENTARY_FILES:\n"
        '        print(f"Saved reference-style SED plot to: {plot_file}")',
        1,
    ),
    (
        "    return plot_file, sy_peak, ss_peak",
        "    return (plot_file if WRITE_SUPPLEMENTARY_FILES else plot_pdf_file), sy_peak, ss_peak",
        1,
    ),
    (
        '    for path in [filename, filename.with_suffix(".pdf")]:',
        "    for path in ([filename] if WRITE_SUPPLEMENTARY_FILES else []) + [filename."
        'with_suffix(".pdf")]:',
        1,
    ),
    (
        "    for path in [filename, pdf_file]:",
        "    for path in ([filename] if WRITE_SUPPLEMENTARY_FILES else []) + [pdf_file]:",
        1,
    ),
    (
        "    # Save the identical SED figure in both raster PNG and vector PDF formats."
        "\n"
        "    # Keep ``plot_file`` as the PNG path so all existing return values and\n"
        "    # downstream logic remain unchanged.",
        "    # Always save the SED PDF; the duplicate PNG is optional.",
        1,
    ),
    (
        "    outdir = source_folder\n    return {",
        "    outdir = source_folder\n    products = {",
        1,
    ),
    (
        "\n\n\ndef _joint_done_status(",
        "\n"
        "    if not WRITE_SUPPLEMENTARY_FILES:\n"
        '        for key in ("chi2_file", "attenuation_file", "corner_file",\n'
        '                    "corner_parameters_file", "sed_corner_file"):\n'
        "            products.pop(key)\n"
        '        products["sed_plot_file"] = products["sed_plot_file"].with_suffix(".pd'
        'f")\n'
        "    return products\n"
        "\n"
        "\n"
        "def _joint_done_status(",
        1,
    ),
]


# Corner panels show full coordinates without overlapping additive offsets.
EDITS += [
    (
        "    ax.xaxis.set_major_locator(MaxNLocator(nbins=3, prune=None))\n"
        "    if not diagonal:\n"
        "        ax.yaxis.set_major_locator(MaxNLocator(nbins=3, prune=None))",
        '    ax.ticklabel_format(axis="both", style="plain", useOffset=False)\n'
        "    axes = (ax.xaxis,) if diagonal else (ax.xaxis, ax.yaxis)\n"
        "    for axis in axes:\n"
        "        lo, hi = axis.get_view_interval()\n"
        "        width = hi - lo\n"
        "        decimals = int(1 - np.floor(np.log10(width)))\n"
        "        ticks = np.round([lo + 0.25 * width, hi - 0.25 * width], decimals)\n"
        "        axis.set_ticks(ticks)",
        1,
    ),
]


# Keep equation numbering out of the quasar flux plot axis labels.
EDITS += [
    (
        r'"Predicted $\log F_X$ from Eq. (10)"',
        r'"Predicted $\log F_X$"',
        2,
    ),
]


# The combined statistics table already includes the joint statistics row.
EDITS += [
    (
        "    joint_fit_statistics_df.to_csv(joint_fit_statistics_csv, index=False)",
        "    if WRITE_SUPPLEMENTARY_FILES:\n"
        "        joint_fit_statistics_df.to_csv(joint_fit_statistics_csv, index=False)",
        1,
    ),
    (
        '        f.write(f"Saved joint fit-statistics CSV: {joint_fit_statistics_csv}\\n")',
        "        if WRITE_SUPPLEMENTARY_FILES:\n"
        '            f.write(f"Saved joint fit-statistics CSV: {joint_fit_statistics_csv}\\n")',
        1,
    ),
    (
        '    print(f"Saved joint fit statistics: {joint_fit_statistics_csv}")',
        "    if WRITE_SUPPLEMENTARY_FILES:\n"
        '        print(f"Saved joint fit statistics: {joint_fit_statistics_csv}")',
        1,
    ),
]


# Report each cosmological relation at the same retained joint MAP point.
# Keep the sampling likelihood and the two existing statistics rows unchanged.
EDITS += [
    (
        '            "  2. AIC/AICc/BIC use the full normalized log-likelihood, '
        'not the posterior.\\n"',
        '            "  2. AIC/AICc/BIC use the sampling log-likelihood, not the posterior.\\n"\n'
        '            "     H(z) and SNe omit fixed Gaussian normalization constants; '
        'quasars retain their lognorm.\\n"\n'
        '            "     All rows use the same joint MAP sample, '
        'not independent component fits.\\n"\n'
        '            "     Component N-k and information criteria '
        'are descriptive diagnostics.\\n"\n'
        '            "     Hz_only/SNe_only/QSO_only log_probability equals lnL '
        '(box priors contribute zero).\\n"',
        1,
    ),
    (
        "    AIC, AICc, and BIC use the full normalized log-likelihood.  The\n",
        "    AIC, AICc, and BIC use the sampling log-likelihood convention.\n"
        "    H(z) and SNe omit parameter-independent Gaussian constants. The\n",
        1,
    ),
    (
        '''    """Build joint and SED-only MAP model-assessment tables.

    The SED-only row is the primary table for comparing M0, M1, and M2 when
    their cosmology, SNe, and quasar likelihood blocks are unchanged.  The
    joint row assesses the complete joint likelihood.
    """''',
        '''    """Build joint, SED and per-relation diagnostics at the joint MAP.

    Component rows are evaluated at the retained joint MAP sample, not at
    independently optimized component maxima. Their N-k and information
    criteria are descriptive diagnostics, not independent-fit estimates.
    H(z) and SNe retain the sampling convention lnL = -chi2/2 (fixed Gaussian
    constants omitted); quasars retain their parameter-dependent lognorm.
    The cosmology/relation box priors contribute zero inside their bounds,
    so component log_probability equals lnL. The completeness prior is
    included only in the existing SED and joint rows, without double counting.
    """''',
        1,
    ),
    (
        """    combined_df = pd.concat(
        [
            joint_df.assign(scope="joint_total"),
            sed_df.assign(scope="SED_only"),
        ],
        ignore_index=True,
    )""",
        """    # Count only sampled parameters entering each relation; shared PAge
    # parameters occur in several rows, so component k values are not additive.
    relation_specs = (
        ("Hz_only", n_hz, ("t0", "H0", "q0"),
         float(comp.get("chi2_hz_total32", np.nan)),
         -0.5 * float(comp.get("chi2_hz_total32", np.nan))),
        ("SNe_only", n_sn, ("t0", "H0", "q0", "MB"),
         float(comp.get("chi2_sn", np.nan)),
         -0.5 * float(comp.get("chi2_sn", np.nan))),
        ("QSO_only", n_qso, ("t0", "H0", "q0", "delta", "beta", "gamma", "alpha"),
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
    )""",
        1,
    ),
]


# The GUI always reports SED diagnostics, independently of its fit objective.
EDITS += [
    (
        "    chi2_sed = float(np.sum(residual**2 / total_variance))\n",
        "    chi2_sed = float(np.sum(residual**2 / total_variance))\n"
        "    # Observed photon energies are in eV; upper limits are not detections.\n"
        '    high_energy = np.asarray(sed_data["x_measure"], dtype=float) > 1.0e10\n'
        "    chi2_sed_gt10gev = (\n"
        "        float(np.sum(residual[high_energy]**2 / total_variance[high_energy]))\n"
        "        if np.any(high_energy) else np.nan\n"
        "    )\n",
        1,
    ),
    (
        '        "chi2_sed": chi2_sed,\n',
        '        "chi2_sed": chi2_sed,\n        "chi2_sed_gt10gev": chi2_sed_gt10gev,\n',
        1,
    ),
    (
        "    chi2, loglike, _logpost = fit_metrics(initial_by_name)\n",
        """    def display_metrics(values):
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
""",
        1,
    ),
    (
        """    n_sed_data = len(y_measure)
    if joint_fit:
        n_sed_data += len(HZ_DATA)
        n_sed_data += int(SN_DATA.attrs.get("sn_cache", {}).get("n_sn", len(SN_DATA)))
        if COSMO_CONFIG["uses_qso"]:
            n_sed_data += int(QSO_DATA.attrs.get("qso_cache", {}).get("n_qso", len(QSO_DATA)))
    n_sed_parameters = len(gui_param_names)
""",
        """    n_sed_data = len(y_measure)
    sed_parameter_names = set(SED_PARAM_NAMES) | {"delta_comp", "t0", "H0", "q0"}
    n_sed_parameters = sum(name in sed_parameter_names for name in gui_param_names)
""",
        1,
    ),
    (
        "        _format_prefit_metrics(chi2, loglike, n_sed_data, n_sed_parameters),\n",
        "        _format_prefit_metrics(\n"
        "            chi2, loglike, n_sed_data, n_sed_parameters, chi2_high=chi2_high\n"
        "        ),\n",
        1,
    ),
    (
        "        metrics = fit_metrics(state)\n",
        "        metrics = display_metrics(state)\n",
        1,
    ),
    (
        "            y_model, intrinsic, (chi2_now, loglike_now, _logpost_now) = payload\n",
        "            y_model, intrinsic, "
        "(chi2_now, loglike_now, _logpost_now, chi2_high) = payload\n",
        1,
    ),
    (
        "            info_text.set_text(_format_prefit_metrics("
        "chi2_now, loglike_now, n_sed_data, n_sed_parameters))",
        "            info_text.set_text(_format_prefit_metrics(\n"
        "                chi2_now, loglike_now, n_sed_data, n_sed_parameters, chi2_high=chi2_high\n"
        "            ))",
        1,
    ),
    (
        "            info_text.set_text(_format_prefit_metrics("
        "np.inf, -np.inf, n_sed_data, n_sed_parameters))",
        "            info_text.set_text(_format_prefit_metrics(\n"
        "                np.inf, -np.inf, n_sed_data, n_sed_parameters, chi2_high=np.inf\n"
        "            ))",
        1,
    ),
]


# Persist the same high-energy SED diagnostic at the retained joint MAP point.
EDITS += [
    (
        '    "log_probability_MAP",\n]\n',
        '    "log_probability_MAP",\n    "chi_square_SED_gt10GeV_MAP",\n]\n',
        1,
    ),
    (
        "    log_probability_map: float,\n) -> dict:",
        "    log_probability_map: float,\n"
        "    chi_square_sed_gt10gev_map: float = np.nan,\n) -> dict:",
        1,
    ),
    (
        '        "log_probability_MAP": log_probability_map,\n',
        '        "log_probability_MAP": log_probability_map,\n'
        '        "chi_square_SED_gt10GeV_MAP": float(chi_square_sed_gt10gev_map),\n',
        1,
    ),
    (
        "        log_probability_map=sed_log_probability,\n",
        "        log_probability_map=sed_log_probability,\n"
        '        chi_square_sed_gt10gev_map=float(comp.get("chi2_sed_gt10gev", np.nan)),\n',
        1,
    ),
]


# Use the paper's gamma_0 throughout; agnpy retains its external storage/keyword.
EDITS += [
    (
        '\n    "log10_gamma_b",\n',
        '\n    "log10_gamma_0",\n',
        3,
    ),
    (
        "\n        4.253,   # log10_gamma_b\n",
        "\n        4.253,   # log10_gamma_0\n",
        1,
    ),
    (
        '\n    "log10_gamma_b": (2.0, 7.0),\n',
        '\n    "log10_gamma_0": (2.0, 7.0),\n',
        1,
    ),
    (
        "\n            k, s, p2_internal, gamma_b, gamma_min, gamma_max = args[:6]\n",
        "\n            k, s, p2_internal, gamma_0, gamma_min, gamma_max = args[:6]\n",
        1,
    ),
    (
        "\n            gamma_b = self.gamma_b\n",
        "\n            gamma_0 = self.gamma_b\n",
        1,
    ),
    (
        "\n        gamma_b_val = float(self._plain_value(gamma_b))\n",
        "\n        gamma_0_val = float(self._plain_value(gamma_0))\n",
        1,
    ),
    (
        "\n        y = np.maximum(gamma_val / gamma_b_val, 1e-300)\n",
        "\n        y = np.maximum(gamma_val / gamma_0_val, 1e-300)\n",
        1,
    ),
    (
        "\n            gamma_val <= gamma_b_val,\n",
        "\n            gamma_val <= gamma_0_val,\n",
        3,
    ),
    (
        "\n        gamma_b,\n",
        "\n        gamma_0,\n",
        1,
    ),
    (
        "\n        LPPL branch, d ln(n) / d ln(gamma) = -s - 2 r log10(gamma/gamma_b).\n",
        "\n        LPPL branch, d ln(n) / d ln(gamma) = -s - 2 r log10(gamma/gamma_0).\n",
        1,
    ),
    (
        "\n        gamma_b_val = float(\n",
        "\n        gamma_0_val = float(\n",
        1,
    ),
    (
        "\n            BrokenPowerLawLogParabola._plain_value(gamma_b)\n",
        "\n            BrokenPowerLawLogParabola._plain_value(gamma_0)\n",
        1,
    ),
    (
        "\n        y = np.maximum(safe_gamma / gamma_b_val, 1.0e-300)\n",
        "\n        y = np.maximum(safe_gamma / gamma_0_val, 1.0e-300)\n",
        1,
    ),
    (
        '\n        "log10_gamma_b": r"$\\log_{10}\\gamma_b$",\n',
        '\n        "log10_gamma_0": r"$\\log_{10}\\gamma_0$",\n',
        1,
    ),
    (
        '\n        gamma_b=10.0 ** vals["log10_gamma_b"],\n',
        '\n        gamma_b=10.0 ** vals["log10_gamma_0"],\n',
        1,
    ),
    (
        '\n    log_gamma_b = float(vals["log10_gamma_b"])\n',
        '\n    log_gamma_0 = float(vals["log10_gamma_0"])\n',
        1,
    ),
    (
        "\n    log_y = log_gamma - log_gamma_b\n",
        "\n    log_y = log_gamma - log_gamma_0\n",
        1,
    ),
    (
        "\n    # below gamma_b: n_e = k (gamma/gamma_b)^(-s)\n",
        "\n    # below gamma_0: n_e = k (gamma/gamma_0)^(-s)\n",
        1,
    ),
    (
        "\n    # above gamma_b: n_e = k 10^[-s log_y - r log_y^2]\n",
        "\n    # above gamma_0: n_e = k 10^[-s log_y - r log_y^2]\n",
        1,
    ),
    (
        '\n            - chunk[:, indices["log10_gamma_b"]][:, None]\n',
        '\n            - chunk[:, indices["log10_gamma_0"]][:, None]\n',
        1,
    ),
    (
        '\n    if not (vals["log10_gamma_min"] < vals["log10_gamma_b"] < va'
        'ls["log10_gamma_max"]):\n',
        '\n    if not (vals["log10_gamma_min"] < vals["log10_gamma_0"] < va'
        'ls["log10_gamma_max"]):\n',
        1,
    ),
    (
        '\n    i_b = offset + SED_PARAM_NAMES.index("log10_gamma_b")\n',
        '\n    i_b = offset + SED_PARAM_NAMES.index("log10_gamma_0")\n',
        1,
    ),
    (
        '\n            gb = SED_INIT[SED_PARAM_NAMES.index("log10_gamma_b")]\n',
        '\n            gb = SED_INIT[SED_PARAM_NAMES.index("log10_gamma_0")]\n',
        1,
    ),
    (
        '\n            "log10_gamma_b": r"$\\log_{10}\\gamma_b$",\n',
        '\n            "log10_gamma_0": r"$\\log_{10}\\gamma_0$",\n',
        1,
    ),
    (
        '\n            if not (vals["log10_gamma_min"] < vals["log10_gamma_'
        'b"] < vals["log10_gamma_max"]):\n',
        '\n            if not (vals["log10_gamma_min"] < vals["log10_gamma_'
        '0"] < vals["log10_gamma_max"]):\n',
        1,
    ),
    (
        '\n                    abs(vals["log10_gamma_min"] - vals["log10_gamma_b"])\n',
        '\n                    abs(vals["log10_gamma_min"] - vals["log10_gamma_0"])\n',
        1,
    ),
    (
        '\n                    + abs(vals["log10_gamma_b"] - vals["log10_gamma_max"])\n',
        '\n                    + abs(vals["log10_gamma_0"] - vals["log10_gamma_max"])\n',
        1,
    ),
]


# Keep one parameter summary, regardless of the supplementary-output setting.
EDITS += [
    (
        """    # Backward-compatible alias for existing downstream scripts. Both files
    # contain identical fixed, sampled, and derived-physical-quantity rows.
    legacy_summary_csv = (
        outdir
        / f"{safe_source}_joint_{mode_tag}_parameter_summary.csv"
    )
    summary_df.to_csv(legacy_summary_csv, index=False)
""",
        "    # The fit_parameter_summary CSV is the sole parameter-summary export.\n",
        1,
    ),
    (
        '        f.write(f"Saved fit-parameter summary CSV: {summary_csv}\\n")\n'
        '        f.write(f"Saved backward-compatible summary CSV: {legacy_summary_csv}\\n")',
        '        f.write(f"Saved fit-parameter summary CSV: {summary_csv}\\n")',
        1,
    ),
    (
        '    print(f"Saved fit-parameter summary: {summary_csv}")\n'
        '    print(f"Saved backward-compatible parameter summary: {legacy_summary_csv}")',
        '    print(f"Saved fit-parameter summary: {summary_csv}")',
        1,
    ),
]


# Match the legend to the actual joint posterior dimensions.
EDITS += [
    (
        '            legend_label="Joint MCMC — all 17 parameters",',
        '            legend_label=f"Joint MCMC — all {joint_corner_samples.shape[1]} parameters",',
        1,
    ),
]


# Model selection: preserve PAge by default; LCDM has two cosmology coordinates.
EDITS += [
    (
        '_apply_cosmoebl_overrides("background", globals())',
        "# Select the sampled expansion history before building any paramet"
        "er arrays.\n"
        'COSMOLOGY_MODEL = os.environ.get("COSMOEBL_MODEL", "PAge")\n'
        'if COSMOLOGY_MODEL not in {"PAge", "LCDM"}:\n'
        '    raise ValueError("COSMOEBL_MODEL must be PAge or LCDM.")\n'
        'COSMOLOGY_PARAM_NAMES = ["t0", "H0", "q0"] if COSMOLOGY_MODEL == "'
        'PAge" else ["H0", "Om0"]\n'
        'if COSMOLOGY_MODEL == "LCDM":\n'
        "    from cosmoebl.legacy_compat.lcdm import FlatLCDM, LcdmOpacity\n"
        "    from cosmoebl.legacy_compat.parameters import load_legacy_prio"
        "rs\n"
        '    _model_priors = load_legacy_priors(model="LCDM")\n'
        "    QSO_PARAM_NAMES = list(_model_priors.names[:-10])\n"
        "    COSMO_QSO_INIT = {name: _model_priors[name].initial for name i"
        "n QSO_PARAM_NAMES}\n"
        "    COSMO_QSO_PRIOR_RANGES = {\n"
        "        name: (_model_priors[name].lower, _model_priors[name].uppe"
        "r) for name in QSO_PARAM_NAMES\n"
        "    }\n"
        "    COSMO_QSO_SCATTER = {name: _model_priors[name].walker_scatter "
        "for name in QSO_PARAM_NAMES}\n"
        "\n"
        "\n"
        "def _make_cosmology(parameters):\n"
        '    if COSMOLOGY_MODEL == "LCDM":\n'
        '        return FlatLCDM(parameters["H0"], parameters["Om0"])\n'
        '    return PAge(parameters["t0"], parameters["H0"], parameters["q0'
        '"])\n'
        "\n"
        "\n"
        '_apply_cosmoebl_overrides("background", globals())',
        1,
    ),
    (
        'PAge(p["t0"], p["H0"], p["q0"])',
        "_make_cosmology(p)",
        6,
    ),
    (
        'PAge(sp["t0"], sp["H0"], sp["q0"])',
        "_make_cosmology(sp)",
        4,
    ),
    (
        "PAge(\n"
        '            cosmo_pars["t0"],\n'
        '            cosmo_pars["H0"],\n'
        '            cosmo_pars["q0"],\n'
        "        )",
        "_make_cosmology(cosmo_pars)",
        1,
    ),
    (
        'PAge(final_pars["t0"], final_pars["H0"], final_pars["q0"])',
        "_make_cosmology(final_pars)",
        1,
    ),
    (
        'PAge(p_cosmo["t0"], p_cosmo["H0"], p_cosmo["q0"])',
        "_make_cosmology(p_cosmo)",
        1,
    ),
    (
        'PAge(params["t0"], params["H0"], params["q0"])',
        "_make_cosmology(params)",
        1,
    ),
    (
        'PAge(p_med["t0"], p_med["H0"], p_med["q0"])',
        "_make_cosmology(p_med)",
        1,
    ),
    (
        "PAge(\n"
        '            p_initial["t0"],\n'
        '            p_initial["H0"],\n'
        '            p_initial["q0"],\n'
        "        )",
        "_make_cosmology(p_initial)",
        1,
    ),
    (
        "    t0, H0, q0, MB = np.asarray(params4, dtype=float)",
        '    values = dict(zip([*COSMOLOGY_PARAM_NAMES, "MB"], np.asarray(p'
        "arams4, dtype=float)))\n"
        '    MB = values["MB"]',
        1,
    ),
    (
        "page = PAge(t0, H0, q0)",
        "page = _make_cosmology(values)",
        1,
    ),
    (
        '[p["t0"], p["H0"], p["q0"], p["MB"]]',
        '[p[name] for name in [*COSMOLOGY_PARAM_NAMES, "MB"]]',
        2,
    ),
    (
        "GUI_PARAMETER_NAMES = json.loads(",
        'if COSMOLOGY_MODEL == "LCDM":\n'
        "    _GUI_ALL_PARAMETER_NAMES = QSO_PARAM_NAMES + _GUI_ALL_PARAMETE"
        "R_NAMES[8:]\n"
        "GUI_PARAMETER_NAMES = json.loads(",
        1,
    ),
    (
        "if COSMO_PARAM_NAMES != EXPECTED_FREE_COSMO_PARAM_NAMES:",
        'if COSMOLOGY_MODEL == "LCDM":\n'
        "    EXPECTED_FREE_COSMO_PARAM_NAMES = list(QSO_PARAM_NAMES)\n"
        "if COSMO_PARAM_NAMES != EXPECTED_FREE_COSMO_PARAM_NAMES:",
        1,
    ),
    (
        "\nif JOINT_PARAM_NAMES != EXPECTED_ALL_SAMPLED_PARAM_NAMES:",
        "\n"
        'if COSMOLOGY_MODEL == "LCDM":\n'
        "    EXPECTED_ALL_SAMPLED_PARAM_NAMES = list(QSO_PARAM_NAMES) + SED"
        "_PARAM_NAMES + COMPLETENESS_PARAM_NAMES\n"
        "    _LCDM_OPACITY = LcdmOpacity(globals())\n"
        "if JOINT_PARAM_NAMES != EXPECTED_ALL_SAMPLED_PARAM_NAMES:",
        1,
    ),
    (
        "if NDIM_JOINT != 18:",
        'if NDIM_JOINT != (18 if COSMOLOGY_MODEL == "PAge" else 17):',
        1,
    ),
    (
        'f"Expected 18 sampled parameters for all-parameter mode, got {NDIM_JOINT}: "',
        'f"Unexpected number of sampled parameters for {COSMOLOGY_MODEL}: {NDIM_JOINT}: "',
        1,
    ),
    (
        "    compute_central_tau_for_page.  Lower energies receive tau=0 be"
        "cause they are\n"
        "    below the EBL attenuation range used in this analysis.  No int"
        "erpolation in\n"
        "    (t0, H0, q0, E) is performed.\n"
        '    """\n',
        "    compute_central_tau_for_page.  Lower energies receive tau=0 be"
        "cause they are\n"
        "    below the EBL attenuation range used in this analysis.  No int"
        "erpolation in\n"
        "    (t0, H0, q0, E) is performed.\n"
        '    """\n'
        '    if COSMOLOGY_MODEL == "LCDM":\n'
        "        return _LCDM_OPACITY.evaluate(page, energy_tev, source_red"
        "shift, uncertainty=False)\n",
        1,
    ),
    (
        "    every PAge sample.  ``reference_fractional`` computes that exa"
        "ct response\n"
        "    once per energy grid and transports sigma_tau/tau to nearby PA"
        "ge samples,\n"
        "    while still evaluating the central tau exactly at every sample"
        ".\n"
        '    """\n',
        "    every PAge sample.  ``reference_fractional`` computes that exa"
        "ct response\n"
        "    once per energy grid and transports sigma_tau/tau to nearby PA"
        "ge samples,\n"
        "    while still evaluating the central tau exactly at every sample"
        ".\n"
        '    """\n'
        '    if COSMOLOGY_MODEL == "LCDM":\n'
        "        return _LCDM_OPACITY.evaluate(page, energy_tev, source_red"
        "shift, uncertainty=True)\n",
        1,
    ),
    (
        '("t0", "H0", "q0", "MB")',
        '(*COSMOLOGY_PARAM_NAMES, "MB")',
        1,
    ),
    (
        '("t0", "H0", "q0", "delta", "beta", "gamma", "alpha")',
        '(*COSMOLOGY_PARAM_NAMES, "delta", "beta", "gamma", "alpha")',
        1,
    ),
    (
        '("t0", "H0", "q0")',
        "tuple(COSMOLOGY_PARAM_NAMES)",
        1,
    ),
    (
        '{"delta_comp", "t0", "H0", "q0"}',
        '{"delta_comp", *COSMOLOGY_PARAM_NAMES}',
        1,
    ),
    (
        'for p in ["t0", "H0", "q0", "MB", "delta", "beta", "gamma", "alpha"]:',
        "for p in QSO_PARAM_NAMES:",
        2,
    ),
    (
        '["t0", "H0", "q0", "MB", "delta", "beta", "gamma", "alpha", "-2 ln Lmax", "AIC", "BIC"]',
        '[*QSO_PARAM_NAMES, "-2 ln Lmax", "AIC", "BIC"]',
        1,
    ),
    (
        'digits = {"t0": 3,',
        'digits = {"Om0": 4, "t0": 3,',
        1,
    ),
    (
        '"q0": r"$q_0$",',
        '"q0": r"$q_0$",\n        "Om0": r"$\\Omega_m$",',
        2,
    ),
    (
        '"PAge median fit"',
        'f"{COSMOLOGY_MODEL} median fit"',
        4,
    ),
    (
        '"H(z) fit: joint PAge + SSC"',
        'f"H(z) fit: joint {COSMOLOGY_MODEL} + SSC"',
        1,
    ),
    (
        '"SNe Ia Hubble diagram: joint PAge + SSC"',
        'f"SNe Ia Hubble diagram: joint {COSMOLOGY_MODEL} + SSC"',
        1,
    ),
    (
        '"Quasar flux relation: joint PAge + SSC"',
        'f"Quasar flux relation: joint {COSMOLOGY_MODEL} + SSC"',
        1,
    ),
    (
        '"Quasar redshift-corrected luminosity relation: joint PAge + SSC"',
        'f"Quasar redshift-corrected luminosity relation: joint {COSMOLOGY_MODEL} + SSC"',
        1,
    ),
    (
        '"Free PAge Type-I + H(z) + SNe + quasar + SYN(SSA)+SSC\xd7EBL SED + d'
        'irect exact S21 EBL analysis\\n"',
        'f"Free {COSMOLOGY_MODEL} Type-I + H(z) + SNe + quasar + SYN(SSA)+S'
        'SC\xd7EBL SED + direct exact S21 EBL analysis\\n"',
        1,
    ),
]


EDITS += [
    ("json.dumps(_GUI_ALL_PARAMETER_NAMES[8:])", "json.dumps(_GUI_ALL_PARAMETER_NAMES[-10:])", 1),
]


EDITS += [
    (
        'print("\\nAll PAge, cosmology/quasar, SSC, and completeness parameters are sampled.")',
        'print(f"\\nAll {COSMOLOGY_MODEL}, cosmology/quasar, SSC, and compl'
        'eteness parameters are sampled.")',
        1,
    ),
    (
        '"The joint corner plot must use all 18 sampled parameters in the "',
        'f"The joint corner plot must use all {NDIM_JOINT} sampled parameters in the "',
        1,
    ),
    (
        '"The production posterior does not contain the complete 18-dimensional "',
        'f"The production posterior does not contain the complete {NDIM_JOINT}-dimensional "',
        1,
    ),
    (
        '"Drawing joint corner from the complete 18-dimensional posterior: "',
        'f"Drawing joint corner from the complete {NDIM_JOINT}-dimensional posterior: "',
        1,
    ),
]


# Identify the selected cosmology in the interactive window.
EDITS += [
    (
        "    from cosmoebl.legacy_compat.visualization import _LatestPreview, _SliderPainter\n",
        '    cosmology_label = "\\u039bCDM" if COSMOLOGY_MODEL == "LCDM" else "PAge"\n'
        '    view.subtitle.set_text(f"Current Cosmological Model: {cosmology_label}")\n'
        '    fig.canvas.manager.set_window_title(f"{cosmology_label} | {SOURCE_NAME}")\n'
        "    from cosmoebl.legacy_compat.visualization import _LatestPreview, _SliderPainter\n",
        1,
    ),
]


# The three upper bounds the packaged priors_legacy.yaml has.
EDITS += [
    ('    "s": (1.0, 4.0),\n', '    "s": (1.0, 5.0),\n', 1),
    ('    "delta_D": (5.0, 70.0),\n', '    "delta_D": (5.0, 80.0),\n', 1),
    ('    "log10_R": (14.0, 19.0),\n', '    "log10_R": (14.0, 20.0),\n', 1),
]


def apply_patches(text: str) -> str:
    for anchor, replacement, expected in EDITS:
        found = text.count(anchor)
        if found != expected:
            raise SystemExit(
                f"anchor matched {found} times, expected {expected}. The reference driver has "
                f"changed around this text and the patch cannot be placed safely:\n\n"
                f"{anchor[:300]}"
            )
        text = text.replace(anchor, replacement)
    return text


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("driver", type=Path, help="the reference driver to patch")
    parser.add_argument(
        "--check",
        action="store_true",
        help="report whether it is already patched, change nothing, exit 1 if not",
    )
    args = parser.parse_args(argv)

    text = args.driver.read_text(encoding="utf-8")
    patched = MARKER in text

    if args.check:
        print(f"{args.driver}: {'patched' if patched else 'NOT patched'}")
        if patched:
            missing = [
                name
                for name, needle in (
                    ("override loader", MARKER),
                    ("background apply point", '_apply_cosmoebl_overrides("background"'),
                    ("model apply point", '_apply_cosmoebl_overrides("model"'),
                    ("Nelder-Mead tolerances", "GUI_NM_XATOL"),
                    ("engine constant", "EXACT_EBL_ENGINE ="),
                    ("engine dispatch", 'if EXACT_EBL_ENGINE == "packaged":'),
                    ("reference central call", "compute_central_tau_for_page("),
                    ("reference uncertainty call", "compute_tau_with_s21_uncertainty_for_page("),
                    ("engine in the report", 'f.write(f"EXACT_EBL_ENGINE'),
                    ("configurable GUI parameters", "GUI_PARAMETER_NAMES = json.loads"),
                    ("GUI save button", 'Button(ax_save, "Save initial parameters")'),
                    ("GUI start button", 'Button(ax_start, "Save and start run")'),
                    ("responsive GUI view", "view = _style_prefit_window("),
                    ("background GUI preview", "preview = _LatestPreview("),
                    ("LPPL index s", '"s": r"$s$"'),
                    ("upper bound of s", '"s": (1.0, 5.0),'),
                    ("upper bound of delta_D", '"delta_D": (5.0, 80.0),'),
                    ("upper bound of log10_R", '"log10_R": (14.0, 20.0),'),
                )
                if needle not in text
            ]
            if missing:
                print("  incomplete, missing: " + ", ".join(missing))
                return 1
            print("  all six changes present")
        return 0 if patched else 1

    if patched:
        print(f"{args.driver}: already patched, nothing to do")
        return 0

    args.driver.write_text(apply_patches(text), encoding="utf-8", newline="\n")
    print(f"{args.driver}: patched")
    return 0


if __name__ == "__main__":
    sys.exit(main())
