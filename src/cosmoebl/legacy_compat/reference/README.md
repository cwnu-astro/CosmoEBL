# Reference engines and patched driver

`legacy/` remains read-only. `s21_page_tau_exact_core.py` here is byte-identical
with that baseline. Changes to the runnable driver are recorded in
`tools/patch_reference_driver.py`; do not edit the generated driver directly.
The default model is PAge. Selecting LCDM changes the cosmology coordinates,
background adapter and opacity engine while retaining the shared fitting flow.

`s21_lcdm_tau_exact_core.py` is an unmodified copy of the author-supplied
`PAge_VS_ACDM/S2-ΛCDM/s21_lcdm_tau_exact_core.py`, received 2026-10-25.
SHA-256: `3025d14351fa041eb613653c255e582488e982df3b435a12203a1baeaad514b8`.
The companion `S2-ΛCDM+SED+EBL.py` (not bundled) has SHA-256
`d31372f15070bbfd0820d3a3b804a85b60ea3ab1e97328c054ca85c858ac66e6`.
Its two-parameter background distance convention is ported in `../lcdm.py`;
its cosmology defaults are in `../../data/defaults/priors_lcdm.yaml`.

The regression tests compare central opacity and S21 uncertainty against this
LCDM core. Both reference cores are excluded from the website calculator and
API reference, like the driver.
