# Changelog

Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/);
versioning follows [Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added
- `cosmoebl legacy-fit` -- reproduce the FL16Y 18-parameter reference run and
  its 19 CSV/PNG/PDF/TXT products, so a port can be compared against them file
  by file. Brought over from Yunchuan Xiang's working copy, together with the
  ported legacy parameter geometry and Nelder--Mead prefit
  (`cosmoebl.legacy_compat`), the 18 priors in the packaged
  `priors_legacy.yaml`, and `legacy_quick` / `legacy_science` sampling
  profiles carrying the reference thinning.
- `cosmoebl legacy-fit --config` -- one YAML file holding every setting a run
  has: the 18 priors with their ranges and walker scatters, the Nelder--Mead
  passes and tolerances, the emcee shape, the exact-EBL integration grid, the
  source and its redshift, the catalogue paths, and the output switches.
  Omitted keys keep their defaults; a misspelled one is an error.
  `configs/legacy_fit.yaml` is an interactive example and
  `--print-config` prints what any file resolves to.
  `tests/test_legacy_config.py` parses the reference driver's own source and
  asserts the defaults against it, so the two cannot drift.
- `docs/manual.zh.md` and `docs/CosmoEBL 使用说明书.docx` -- a Chinese tutorial
  manual for `legacy-fit`: install and first run, the ten configuration
  sections, what each of the eighteen parameters is and what its prior means,
  the two ways to set an initial centre, the profile and accuracy trade-off
  with the measured costs, and a chapter of working tips. The eighteen-parameter
  table is generated from the configuration by `tools/build_manual.py`, which
  also renders the Word version; `tests/test_manual.py` fails if the table has
  drifted or if the manual names a flag or configuration section that does not
  exist.

- `cosmoebl legacy-fit --visualize` and the `visualization` configuration
  section -- the reference driver's interactive initialisation window, opened
  on the prefit result so the SSC sliders set the MCMC initial centre. Which
  sliders are shown and which of them the window's Nelder--Mead button may fit
  are both configuration, and the new **Reset initial values**, **Save initial
  parameters** and **Save and start run** buttons write the displayed values
  into a complete YAML inside the run directory that `--config` accepts
  unchanged. From Yunchuan Xiang's working copy. Off by default: the run waits
  for the window, so it needs a display.

- `opacity.engine` -- which code evaluates the exact S21 chain. The new default
  (`packaged`, `cosmoebl.ebl`) pushes the central photon field and the 15 S21
  error responses through the integral together rather than recomputing each
  response as its own line-of-sight integral: 50.0 s to 1.00 s per call on the
  quick grid and 226 s to 8.33 s on science, agreeing with the reference engine
  to 8e-9 on both tau and sigma_tau. `engine: legacy` restores the original
  path; `tests/test_legacy_opacity_engine.py` runs the two against each other.
- `site/` -- the documentation website, built with Astro Starlight: English
  and Chinese, API reference generated from the docstrings (starlight-pydocs
  over griffe), KaTeX math rendered at build time, an online calculator
  (`/demo/`, previewed on the home page) that runs the exact opacity chain in
  the browser through Pyodide from a wheel carrying only the engine modules,
  with sliders for the three settings that measurably move its curve (source
  redshift, H0, t0) and the `quick` profile, which draws that curve within
  0.001 of `science`,
  per-page Open Graph images, JSON-LD, `robots.txt`, `llms.txt` and a Markdown
  twin of every page. Replaces the mkdocs configuration.
  `tests/test_site.py` holds the pages to what they promise: the Python on
  them defines every name it uses and runs as printed, the install pages say
  whether the current version is on PyPI, and the calculator runs on the
  engine files alone. Neither the calculator's wheel nor the API reference
  carries the copies of the original research scripts under
  `legacy_compat/reference/`, and the CI docs job fails if either does.
  For crawlers and assistants: untranslated pages served under `/zh-cn/` are
  `noindex` and absent from the sitemap and `hreflang`; the sitemap carries
  git `lastmod`; JSON-LD is one graph per page (WebSite, Organization,
  SoftwareApplication with the S21 citation or TechArticle with git dates,
  breadcrumbs, FAQPage on the FAQ); a web manifest and PNG icons;
  `site/scripts/seo-audit.mjs` checks all of it after every build in CI.
- Repository skeleton: packaging, license, CI-ready test layout.
- `cosmoebl.cosmology.base` — the `Cosmology` protocol and `FlatCosmology`
  base class that every other module depends on.
- `cosmoebl.pipeline.cli` — entry point with a mandatory `--profile`, so a run
  can no longer default into a smoke-test configuration.
- `docs/architecture.md` — module map, dependency rule and porting order.
- `configs/priors.yaml` — prior ranges as a single source of truth.
- `legacy/` — the original research scripts, preserved unmodified as the
  regression baseline.
- `cosmoebl.io.tables` — the packaged S21 reference tables and a checksum-
  verifying loader. The four tables that were embedded as string literals in
  `legacy/s21_page_tau_exact_core.py` (428 KB, 84% of that file) are now
  `src/cosmoebl/data/s21/*.npz` (212 KB), verified bit-identical to the
  original parser by `tools/extract_s21_tables.py --verify-against-legacy`.

- `cosmoebl.constants` — physical constants and unit conversions, defined once
  instead of once per file.
- `cosmoebl.cosmology.page` / `.lcdm` — one PAge implementation replacing the
  two in `legacy/`, plus flat ΛCDM and the S21 fiducial cosmology. Instances
  are immutable and hashable.

- `cosmoebl.ebl.luminosity_density` — the per-bin cosmological rescaling
  `S_b`, applied to central values and quoted errors alike.
- `cosmoebl.ebl.spectrum` — the line-of-sight integral for `λI_λ(λ, z_obs)`,
  integrating each wavelength only as far as the published table supports it.
  Reproduces S21's own published EBL curve to 1–4% under their fiducial
  cosmology, and the legacy engine to 1e-8 under PAge.

- `cosmoebl.ebl.photon_field` — EBL intensity to proper photon number density.
- `cosmoebl.ebl.opacity` — Breit–Wheeler cross-section and `τ_γγ(E, z)` on a
  **shared line-of-sight grid**: one integral serves every source below
  `z_max`, measured 159× faster than the legacy per-source loop for a
  332-source sample (20.3 s against 53.7 min) and slightly more accurate.

- `cosmoebl.io.provenance` — every run records the git commit, dependency
  versions and reference-table checksums that produced it.
- `cosmoebl tau` — the opacity chain is usable from the command line, writing
  `tau.csv` and `provenance.json`.

- `cosmoebl.ebl.uncertainty` — the 15 per-bin S21 error responses and `σ_τ`,
  carried as a stack through one pass. 52.43 s → 1.36 s against the legacy
  engine for the same result (agreeing to 8.4e-9).
- `cosmoebl.ebl.emulator` — `(t₀, H₀, q₀) → τ, σ_τ` interpolation that
  measures its own error against the exact chain and refuses to extrapolate.
  112 µs per lookup; max error 1.5e-3 across the full prior box, against an
  S21 uncertainty of 7–14%.
- `cosmoebl tau --with-uncertainty` and `cosmoebl emulator`.

- `cosmoebl.inference.convergence` - autocorrelation time, ESS, split R-hat
  and the initialisation-width check, enforced as a gate on parameter tables.
- `cosmoebl.sed` - the log-parabolic electron distribution with its analytic
  SSA integrand, the one-zone Syn+SSC forward model, and the derived jet
  energetics. Matches the legacy forward model to 3.5e-7 (entirely the
  intentional `Gyr_per_H0` correction, propagated as `F` ~ `D_L^-2`) and the
  energetics to 1e-12.
- `requirements-dev.lock` - one dependency combination the suite passes with.

- `cosmoebl.likelihood` - composable per-dataset terms: H(z) with the Moresco
  covariance, Pantheon+ with its full covariance, the Lusso quasar relation,
  and `JointLikelihood` to add them up. Every chi-square matches the legacy
  functions to 1e-7 or better.

- `cosmoebl.likelihood.sed` - the BL Lac SED term with a pluggable opacity
  source, exact or emulated.
- `cosmoebl.inference.priors` - prior ranges read from `configs/priors.yaml`,
  with the table generated from them rather than maintained beside them.
- `cosmoebl.inference.sampler` - emcee wrapper whose `parameter_table()`
  refuses a chain that has not converged.
- `cosmoebl.pipeline` and `cosmoebl fit` / `cosmoebl batch` - one source or a
  whole catalogue, end to end from a scheme configuration. The batch summary
  counts parameter tables, not runs.

- The paper that introduces CosmoEBL is on arXiv (2612.42633). The website, both
  READMEs, `CITATION.cff` (`preferred-citation`), the package metadata and the
  PDF manuals cite it, with its four authors, in place of "in preparation".

### Fixed
- `cosmoebl tau` printed the opacity at the end of the grid as "tau(100 GeV)"
  when the grid did not reach 100 GeV. The summary now names the energy it
  quotes; `tau.csv` was right throughout. Sources whose redshifts agree to six
  digits no longer share a column name, and an empty or reversed energy range
  is refused.
- `cosmoebl fit` and `batch` read past scheme keys they do not know, and past
  settings with only one choice: `completeness_nuisance: false` still sampled
  `delta_comp`, `ebl_attenuation: false` still absorbed. Both are errors now, as
  they already were for `legacy-fit`. The entries of `configs/legacy_joint.yaml`
  that nothing read are gone.
- `cosmoebl fit` blamed "the starting point or the priors" for a redshift that
  is not positive or lies beyond the S21 table.
- One set of prior ranges everywhere. The upper bounds are now 5 for `s`, 80 for
  `delta_D`, 20 for `log10_R` and 4 for `log10_gamma_min` in the built-in
  defaults, `configs/`, the website and the PDF manuals; they were 4, 70, 19 and
  3.5 in some or all of them. A run that relied on a default range gives
  different numbers; write the old range in the configuration to repeat one.
- The SED preparation page and the PDF manuals say that a record with a
  non-positive error or a true `is_upper` is an upper limit too, not only one
  marked `UL`.
- The online calculator no longer downloads the 10 MB of catalogues it never
  reads.
- An error in the input prints one line instead of a traceback;
  `cosmoebl --traceback COMMAND ...` brings the traceback back.
- `legacy-fit` writes `legacy_fit_provenance.json` like the other commands, and
  the record of a fit holds the SHA-256 of its input files.
- `legacy-fit --print-config` wrote paths as double-quoted YAML, where a
  backslash starts an escape. On Windows every path is backslashes, so
  `sed: "examples\FL16Y_J0159\..."` was a scanner error rather than a path:
  the printed configuration could not be read back with `--config`, and
  neither could the `legacy_fit_config.yaml` written beside each run, which
  is what the interactive window's Save button builds its output from. Paths
  and names are single-quoted now, which YAML does not escape at all.
- The two legacy PAge implementations used different unit conversions
  (`Gyr_per_H0 = 977.792` against the exact 977.7922216807891), so the SED
  branch and the EBL branch ran marginally different cosmologies. The effect
  was 0.3 ppm in `D_L` — harmless, but no longer possible.
- Redshift queries beyond a cosmology's tabulated range now raise instead of
  silently returning the boundary value.

### Not yet ported
Nothing. Every layer of the research code is ported and validated.
