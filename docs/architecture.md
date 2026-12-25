# Architecture

This document is the migration target. It records what each module owns, which
direction dependencies are allowed to flow, and which legacy code each piece
replaces.

## Dependency rule

```
io  ◀──  cosmology  ◀──  ebl  ◀──  likelihood  ◀──  inference  ◀──  pipeline
                          ▲          ▲
                          └── sed ───┘
```

Arrows point from *depended-upon* to *depending*. Nothing to the left may
import anything to its right. In particular:

- `cosmology` and `ebl` must never import `agnpy`, `emcee`, `pandas` or
  `matplotlib`. That is what keeps `pip install cosmoebl` a two-dependency
  install and lets the engine be validated on its own.
- `sed` is the only place `agnpy` appears.
- `inference` is the only place `emcee` appears.
- Scientific engine modules do not plot. The optional single-source SED
  preparation pipeline owns its two diagnostic plots in `pipeline/_sed_plot.py`;
  it imports matplotlib only when plotting and uses Agg figures without changing
  the application's interactive backend. `matplotlib` is never imported at module scope.

## Module map

### `cosmoebl.cosmology`

| module | owns |
|---|---|
| `base.py` | ✅ The `Cosmology` protocol and the `FlatCosmology` base. **The load-bearing interface of the whole package.** |
| `page.py` | ✅ PAge (`t0`, `H0`, `q0`). One implementation, immutable, hashable. |
| `lcdm.py` | ✅ Flat ΛCDM, including `s21_fiducial()`. |

Replaced: `class PAge` in `PAge_SED_EBL_visualization_on.py` **and** the
module-level `page_*` functions plus `configure_page_parameters()` in
`s21_page_tau_exact_core.py`.

What the merge found:

- **The two versions agreed to 0.3 ppm**, so this was a maintenance hazard, not
  a wrong number. But they differed in a way nobody had written down: the
  visualisation script hard-coded `Gyr_per_H0 = 977.792` against the exact
  977.7922216807891, so the SED branch and the EBL branch ran marginally
  different cosmologies. `constants.py` now derives it.
- **Global mutable state is gone.** `configure_page_parameters()` rewrote 13
  module-level globals per sample and was safe only because every MCMC worker
  happened to be a separate process. Instances are now frozen — `__slots__` all
  the way up, no `__dict__`, `__setattr__`/`__delattr__` closed — and hashable,
  so they work as cache keys for the opacity emulator.
- **Grid resolutions were chosen by measurement, not inherited.** The legacy
  values (20,000 vs 200,000 inversion nodes; 8,000 piecewise vs 120,001 uniform
  distance nodes) had no stated justification. Spacing the distance grid
  uniformly in √z instead of z resolves the low-redshift end where the
  integrand actually varies: **8,001 √z nodes beat 120,001 uniform nodes**
  (4.3e-8 vs 4.3e-7). Defaults are 50,000 and 20,001, giving ~1e-8 on H(z),
  D_C and D_L from z = 1e-4 to 8.5, at 2.8 ms per instance.
- **Out-of-range queries raise.** The legacy code clipped to the top of its
  grid, so a query past the end returned a plausible-looking boundary value.
- **The parameter-independent parts of the lookups are shared.** Building an
  instance cost 1.89 ms, of which 0.94 ms was recomputing `geomspace` and
  `x^(2/3)` — bit-identical every time. Caching them brings it to **0.99 ms**
  and changes no result. This surfaced only once the opacity emulator existed:
  at 112 µs a lookup, building the cosmology had become the dominant cost of a
  likelihood call, at 17× the opacity it feeds. The remaining 0.54 ms is the
  exponential, which genuinely depends on the parameters.

### `cosmoebl.ebl`

| module | owns |
|---|---|
| `luminosity_density.py` | ✅ The rescaling factor `S_b = (D_L^new/D_L^fid)² · (ΔV^fid/ΔV^new)` on the 15 published bins, spread onto the smooth grid by a hat basis. |
| `spectrum.py` | ✅ The line-of-sight integral giving `λI_λ(λ, z_obs)`, with per-wavelength support limits. |
| `photon_field.py` | ✅ `λI_λ → n_EBL(ε, z)`, including the `(1+z)³` to proper density. |
| `opacity.py` | ✅ `τ_γγ(E, z)` on a shared grid; Breit–Wheeler cross-section. |
| `uncertainty.py` | ✅ Per-redshift-bin linear response of τ to `j_ν` errors; quadrature sum to `σ_τ`. |
| `emulator.py` | ✅ `(t₀, H₀, q₀) → τ, σ_τ` interpolation that measures its own error against the exact chain. |

Replaces: most of `s21_page_tau_exact_core.py`.

**Validation so far.** Run under the cosmology S21 assumed, the rescaling is
the identity, so recomputing their EBL from their luminosity density must give
back their published curve. It does, sitting **1–4% below** it — growing with
observer redshift and levelling off near −3.7%, the expected size of
truncating the integral at the table's own z = 6 limit plus log-linear
interpolation of a curved `j_ν`. That single comparison validates the packaged
tables, the cosmology, the time integral and the unit conversions at once, and
is now a regression test.

Against the legacy engine on the same PAge parameters the ported chain agrees
to **1e-8** with an identical NaN mask, at 4× the speed (0.13 s vs 0.53 s for
three observer redshifts).

One trap worth recording: the published redshift grid has no column at 1.5 or
2.5. Comparing there picks the nearest column and manufactures a 15%
discrepancy that is purely an artefact of the comparison.

**The shared-grid change — done, and it was worth more than estimated.**
The τ integral is cumulative in redshift, so one pass to `z_max` already yields
τ at every redshift below it. The legacy engine still built its grid up to one
source's redshift and repeated everything per source. Measured on 332 sources
spread over z = 1.4–3.5, 60 energies, `standard` settings:

| | measured |
|---|---|
| legacy, per source | 9.71 s/source → **53.7 min** for 332 |
| ported, one shared grid | **20.3 s** total (61 ms/source) |
| | **159× faster** |

It is also slightly *more* accurate, not less. Against a converged reference
at τ > 0.01, the shared grid (421 nodes) reaches 5.6e-4 where the per-source
grid (61 nodes) reaches 8.5e-4 — the difference between the two is the coarse
grid's own truncation error. Where τ ~ 1e-8 the relative difference can reach
10%, which is meaningless: `exp(-1e-8)` is 1 either way.

**The uncertainty stack — done, and it was the expensive half.** The 15 S21
error responses were the legacy engine's dominant cost: 53.66 s for one
likelihood call at its *cheapest* settings, against 3.48 s for the central
curve alone. But the sixteen fields share everything expensive — the same
integration paths, and a cross-section that does not depend on `j_ν` at all.
Carried as a stack through one `RegularGridInterpolator` and one contraction
against the cross-section, they cost about what the central curve costs alone:

| | measured |
|---|---|
| legacy, τ + σ_τ, one source, `quick` | 52.43 s |
| ported | **1.36 s** |
| | **38×**, agreeing to 8.4e-9 |

**The emulator — done, and it measures its own error.** The legacy docstring
says an emulator was deliberately removed in favour of exactness, which is
understandable: an unquantified interpolation error inside a likelihood is
indefensible. The resolution is not to choose. `OpacityEmulator.validate()`
runs the exact chain at points the grid never saw and reports the error, so
the approximation is a measured quantity. The grid holds `τ(E, z)` on the
shared line-of-sight grid rather than per-source values — far smaller, and it
serves any source redshift below `z_max`.

| box | nodes | method | τ median | τ max |
|---|---|---|---|---|
| posterior scale | 3³ | linear | 2.0e-4 | 1.1e-3 |
| posterior scale | 4³ | cubic | 3.3e-6 | 2.1e-5 |
| **full prior box** | 4³ | cubic | 4.4e-4 | **1.5e-3** |

The S21 observational uncertainty carried through the same calculation is
`σ_τ/τ` of 7–14%, so four nodes per axis puts the interpolation error one to
four orders of magnitude below what is already there — across the whole prior
box, not just near a posterior.

### What this adds up to

Per likelihood call, at the settings the legacy code used by default, the
**opacity component**:

| | measured |
|---|---|
| legacy engine (τ + σ_τ) | 53.66 s |
| ported exact chain | 1.36 s |
| emulator lookup | **112 µs** |

A `science` chain is 64 walkers × 2800 steps = 179,200 likelihood calls. The
opacity alone would be 111 days of single-core time per source with the
legacy engine and 20 seconds with the emulator. The one-time build is minutes
to tens of minutes depending on node count and accuracy.

**But the opacity is no longer where the time goes.** Measured on the example
source (74 detections), one full SED likelihood call with the emulated
opacity:

| component | measured (median) |
|---|---|
| `PageCosmology` construction | 0.46 ms |
| H(z) + SNe + quasar terms together | 0.62 ms |
| opacity, emulated (4³ cubic, 60 energies, z-interpolated) | 0.17 ms |
| **agnpy Syn + SSC forward model** | **197 ms** |
| SED likelihood, total | 200 ms |

These are what `tools/bench.py` prints; run it to regenerate them. An earlier
pass measured 242 ms for agnpy while an emulator build was running on the same
machine — absolute timings here move by ±20–30% with load, the ratios do not.

So a `science` chain is **about 10 hours per source per core**, and 332
sources are about 140 core-days. The legacy code paid the same ~200 ms on top
of its 53.66 s, so the end-to-end speed-up of a full call is ~270×, not the
480,000× of the opacity component in isolation. Earlier notes that quoted
"20 seconds per source" were describing the opacity alone.

cProfile over five calls: 1.07 s of 1.35 s is inside
`astropy.units.Quantity.__array_ufunc__`, almost all of it under
`agnpy/compton/kernels.py:isotropic_kernel`; synchrotron is ~20 ms per call.
About 79% of the forward model is unit bookkeeping rather than arithmetic.
That is the next optimisation target — a units-free SSC kernel or an SSC
emulator — and it changes the forward model's numerics, so it needs its own
validation against agnpy before it replaces anything.

What is done now is the axis that costs nothing in accuracy:
`fit_catalogue(..., workers=N)` runs sources in separate processes. The
forward model is per source, so this scales close to linearly with cores.

### `cosmoebl.sed`

| module | owns |
|---|---|
| `electron.py` | ✅ The LPPL electron distribution and its analytic SSA integrand. |
| `model.py` | ✅ `SscParameters`, the astropy adapter, blob construction, the Syn+SSC forward model, and `exp(-(1+d_comp)tau)`. |
| `derived.py` | ✅ `U_B`, `U_e`, `U_e/U_B`, `n_e`, `U_p`, `P_B`, `P_e`, `P_p`, `P_jet`. |

Replaces: `BrokenPowerLawLogParabola`, `build_blob_from_sed_theta`,
`evaluate_sed_with_page`, `compute_derived_physical_quantities*`.

Against the legacy forward model at the same parameters the ported SED agrees
to **3.5e-7** — and that residual is fully accounted for. It is exactly twice
the 1.8e-7 difference in `D_L` left by the `Gyr_per_H0` constant this package
derives instead of hard-coding, because `F` goes as `D_L^-2`. The regression
test asserts that closure, so any *other* discrepancy fails rather than hiding
inside a loose tolerance. The derived energetics involve no distance and agree
to 1e-12.

Three things the port changes rather than carries over:

- **The SSA override is load-bearing and now has a test proving it.** agnpy's
  `BrokenPowerLaw` integrand treats the upper branch as a power law of index
  `p2`, which here is `1 + r` — not a spectral index at all. Below the break
  the two agree exactly; above it the inherited form overstates the integrand,
  by a factor of 1e7 at `gamma_max`. Nothing raises if the override is
  dropped; the absorption coefficient is simply wrong. The integrand is also
  checked against numerical differentiation, which depends on neither agnpy
  nor the legacy code.
- **One electron distribution, not two.** `compute_derived_physical_quantities`
  carried its own reimplementation of the log-parabolic density. `derived.py`
  integrates the distribution object itself.
- **The proton assumption is a named argument.** A leptonic SED constrains
  electrons and says nothing about protons, yet at the SSC initial values in
  `configs/priors.yaml` the assumed one-cold-proton-per-electron term is **93% of
  `P_jet`**. `protons_per_electron` makes that visible and variable.

The cosmology reaches the SED through one number, `D_L`. agnpy asks astropy
for it, and astropy wants a cosmology object; the legacy script attached a
method to its `PAge` class. `AstropyCosmologyAdapter` wraps any `Cosmology`
instead, so astropy stays out of a layer meant to need only numpy and scipy.

⚠️ **`legacy/PAge_SED_EBL_visualization_on.py` imports `sherpa.data.Data1D`
and never uses it.** The name appears nowhere else in its 7,140 lines, yet the
import makes a large, Windows-hostile package a hard requirement for running
any of it. The regression test injects a stub rather than installing sherpa.

### `cosmoebl.likelihood`

| module | owns |
|---|---|
| `base.py` | ✅ `LogLikelihood`, the `Likelihood` protocol, `JointLikelihood`. |
| `io.py` | ✅ Catalogue lookup and covariance inversion with measured conditioning. |
| `hz.py` | ✅ 32 cosmic chronometers, Moresco subset correlated. |
| `sn.py` | ✅ Pantheon+ with the full covariance and the two-redshift convention. |
| `qso.py` | ✅ Lusso 2020 quasars, D'Agostini likelihood. |
| `sed.py` | The BL Lac term, which also needs an opacity source. |

Replaces: `log_likelihood_hz_sn`, `log_likelihood_quasar`,
`log_likelihood_sed`, `log_probability_joint` and the module-level
`HZ_DATA`/`SN_DATA`/`QSO_DATA`/`SED_DATA` globals.

Making these composable is what turns "the script for one paper" into a tool.
In the original code the four datasets were welded into one function reading
four module-level globals, so "drop the quasars" or "use ΛCDM instead of PAge"
meant editing the likelihood. Here they are arguments, and a test asserts it.

Against the legacy functions at the reference parameters, every χ² agrees to
**1e-7 or better** — the residual left by the intentional `Gyr_per_H0`
correction propagating through H(z) and D_L. The quasar log-normalisation
involves no cosmology and agrees **exactly**, which is a useful corroboration
that the residual really is the distance constant and nothing else.

Three things stated in code rather than left in the algebra:

- **The H(z) split is asserted, not assumed.** Which points get the Moresco
  covariance is decided by a `Reference` column; a parsing change would move
  points between error treatments silently, so the 15/17 counts are checked on
  load. The choice of which systematic components to include (`diag`, `imf`,
  `spsooo` — not `slib` or `sps`) is a named default rather than a constant.
- **Supernovae use two redshifts.** `zHD` integrates the expansion history;
  `zHEL` sets the `(1+z)` prefactor. A test asserts they differ, because using
  one for both is a small error that nothing else would reveal.
- **The quasar Gaussian normalisation is not constant.** It depends on the
  fitted scatter `δ`, so dropping it would let the fit buy likelihood by
  inflating the scatter. A test pins the trade-off in both directions.

### `cosmoebl.inference`

| module | owns |
|---|---|
| `priors.py` | ✅ Priors read from YAML. **Single source of truth** — the prior table is generated from it, so the two cannot drift. |
| `sampler.py` | ✅ emcee wrapper, sampling profiles, and the gate on reporting. |
| `convergence.py` | ✅ Integrated autocorrelation time, ESS, split-R-hat, and the initialisation-width check. |

**`convergence.py` is a gate, not a report.** The joint sampling path in the
legacy code had no convergence check at all — it printed an acceptance
fraction and nothing else. `PosteriorSamples.parameter_table()` now raises
unless the diagnostics pass; the chain and the diagnostics are still written,
because those are what a reader needs to see *why* it was refused.

### What the gate showed on the real data

Running the research code's quick-test settings — 38 walkers, 2 burn-in + 4
production steps — against H(z) + SNe + quasars:

| | width/scatter | R-hat | ESS |
|---|---|---|---|
| all 8 parameters | **0.63 – 1.23** | 3.8 – 6.7 | 152 |

Every "posterior" half-width in that table is the ball the walkers started in.

Running 800 burn-in + 4000 production steps on the same data:

| | tau_int | steps/tau | R-hat | posterior half-width | scatter | ratio |
|---|---|---|---|---|---|---|
| H0 | 86.6 | 46.2 | 1.024 | **2.707** | 0.08 | **33.8x** |
| q0 | 74.1 | 54.0 | 1.021 | 0.0595 | 0.006 | 9.9x |
| MB | 84.2 | 47.5 | 1.025 | 0.0853 | 0.006 | 14.2x |

**The posterior half-width on H0 from these three datasets is 2.7**, which is
essentially the Wang et al. reference value of 2.8.

That longer chain is still refused: R-hat sits at 1.02–1.035 against the 1.01
threshold and the chain is 46–57 autocorrelation times long against the 50
required. The refusal names which parameter fails which check and by how much,
so it can be acted on.

### `cosmoebl.pipeline`

| module | owns |
|---|---|
| `single.py` | ✅ One source end to end from a scheme configuration. |
| `batch.py` | ✅ A catalogue of them, with checkpoint/resume and a summary. |
| `sed_prepare.py` | ✅ `prepare_sed`: one raw SED CSV to a fit table and two PNGs, preserving the author's standalone selection rules. |
| `_sed_plot.py` | ✅ Optional raw/selected SED diagnostic figures. |
| `cli.py` | ✅ `prepare-sed`, `tau`, `emulator`, `fit`, `batch`, and legacy/data commands. |

The legacy scheduler (`_run_batch_from_excel`, 324 lines) launched one Python
subprocess per source, passing the source identity through environment
variables because the module read them at import time — a full interpreter
start, an agnpy import and a rebuild of every lookup table per source, to work
around global state that no longer exists. Here a source is a function call,
and one process shares the catalogues, the reference tables and the emulator.

**The summary counts tables, not runs.** A source whose chain was refused is
recorded distinctly from one that crashed, and a batch that produces no tables
at all says so prominently. "332 sources ran" and "332 sources produced a
parameter table" are different statements, and only the second is a result.

**No implicit fast mode.** Legacy defaults `QUICK_TEST` to `"1"`, giving
2 burn-in + 4 production steps unless an environment variable says otherwise.
The fitting CLI must require an explicit `--profile {smoke,standard,science}` with no
default, and `smoke` must stamp every output file and refuse to write
publication tables.

### `cosmoebl.io`

| module | owns |
|---|---|
| `tables.py` | ✅ Loading the packaged `.npz` reference tables with checksum verification. |
| `sed_preparation.py` | ✅ Optional pandas loader and selection rules for raw per-source SED CSVs. Selection honours `flag`, `is_upper`, and nonpositive errors. |
| `provenance.py` | ✅ Stamping outputs with git commit (flagged `-dirty` when the tree has uncommitted edits), dependency versions and table checksums. |

## Data — done

The four S21 tables used to live inside `s21_page_tau_exact_core.py` as
`r"""..."""` literals — 428 KB, 84% of that file. They are now
`src/cosmoebl/data/s21/*.npz` (212 KB) with per-array SHA-256 checksums in
`manifest.json`, verified on every load by `cosmoebl.io.tables`.

They sit inside the package, not in `data/` at the repository root, because
the engine cannot run without them and `importlib.resources` has to find them
after an install. `data/raw/` holds the third-party observational catalogues,
which are neither committed nor shipped.

`tools/extract_s21_tables.py` performed the extraction and stays in the repo:
`--verify-against-legacy` re-runs the original `read_s21_table_from_text` on
the original file and asserts bit equality. All four tables passed. Parsing is
float64 throughout, so the round trip is exact and the tests compare with
`assert_array_equal`, not `allclose`.

`OFFICIAL_EBL_DATA` was already in the code specifically to validate the
computed curve, but only ever fed a comparison figure inside `main()`. It is
now `s21_official_ebl.npz`, loaded by `load_official_ebl()` and reserved as
the regression fixture for `tests/test_opacity.py`.

## Test baseline

| test | asserts |
|---|---|
| `test_page.py` | ✅ Differentiating `a(x)` returns the input `q0`; `a(1)=1`; `H(1)=H0`; the legacy relations are re-executed from the legacy source and matched; PAge tracks ΛCDM to 2% for matched parameters. |
| `test_ebl_spectrum.py` | ✅ λI_λ reproduces S21's published curve to 1–4% under their own cosmology; matches the legacy engine to 1e-8. |
| `test_opacity.py` | ✅ Breit–Wheeler peaks at 0.256 σ_T where textbooks put it, checked without reference to any implementation; τ matches the legacy engine to 1e-8; the shared grid agrees with per-source integration to 1e-3. |
| `test_emulator.py` | Interpolation error stays below the declared bound across the prior volume. |
| `test_recovery.py` | Synthetic data with known parameters is recovered by the sampler. Directly guards against the non-convergence failure above. |

## Porting order

1. ~~`io.tables` + packaged `.npz` — get the data out of the source files.~~ **done**
2. ~~`cosmology` — one PAge, immutable, tested against both legacy versions.~~ **done**
3. ~~`ebl` with the shared grid — validated against the published curve and
   against the legacy engine.~~ **done**
4. ~~`ebl.emulator`.~~ **done**
5. ~~`sed`~~, ~~`inference.convergence`~~, ~~`likelihood` (H(z), SNe,
   quasars)~~ **done**; next the SED likelihood, then the rest of `inference`.
6. ~~`pipeline` — revive the batch scheduler.~~ **done**

Steps 1–3 are the ones that unblock science: they make a full-sample run go
from infeasible to overnight, without changing any physics.


### Model selection in `legacy-fit`

The `model` configuration selects PAge (`t0`, `H0`, `q0`) or flat LCDM
(`H0`, `Om0`). The optional `cosmology.PAge` and `cosmology.LCDM` blocks
keep both sets in a switching template; resolved YAML contains only the
selected model's parameters. The driver builds all sampled arrays, GUI
coordinates and relation parameter counts from that selection.

`legacy_compat.lcdm` preserves the supplied LCDM driver's background distance
grid and provides per-run opacity caches. The packaged path uses the existing
`FlatLambdaCDM` and cosmology-independent EBL integrations; the legacy path
uses the untouched supplied `reference/s21_lcdm_tau_exact_core.py`. The
shared driver remains generated by `tools/patch_reference_driver.py`, and
omitting the selector retains PAge. The reference engines remain excluded
from the website wheel and API reference.

### Background execution in `legacy-fit`

The top-level `background` boolean defaults to false. `LegacyFitConfig`
normalises `visualization_enabled` to false whenever background mode is on,
including after command-line overrides. The runner performs the same input
validation and configuration snapshot as a foreground run, then starts the
reference driver in a new POSIX session or detached Windows console. Standard
input is disconnected and standard output/error go directly to the UTF-8
console log, with no pipe or forwarding parent to keep alive. The runner
returns a PID and `returncode=None`; it does not claim that sampling or output
validation has completed. Foreground execution still waits and checks products.
