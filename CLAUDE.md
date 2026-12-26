# Working in this repository

`cosmoebl` re-derives the extragalactic background light and its γγ opacity
under a spatially flat expansion history of the caller's choosing, instead of
interpolating a table precomputed for one fixed cosmology. It is a port of two
research scripts, preserved unmodified in `legacy/`.

**Naming.** The project and the GitHub repository are **CosmoEBL**
(`cwnu-astro/CosmoEBL`, decided 2026-09-05 with the author). The PyPI
distribution, the import and the command are `cosmoebl`, lowercase, and stay
that way. Prose about the project uses the capitals; anything a user types
uses lowercase.

Read [`docs/architecture.md`](docs/architecture.md) before changing structure.

**Results belong to the paper.** The paper that introduces CosmoEBL is not
published yet. Until it is, the data products its author supplies are the only
place its results appear: nothing else states or discusses them, whether a page,
a docstring (they become the API pages), a comment, a test or a commit message.
Goals and method are public: at the author's request (2026-10-09) the site names
the paper as the reference to cite (`PAPER` in `site/project.mjs`), draws its
technical roadmap (Fig. 4) and states its science goals. Engineering facts about
the code are public too: say "the research code's quick-test settings", not "the
original run configuration produced ...".

Docstrings are also translated, for the Chinese API pages
(`site/api-zh-cn/`). A docstring you change shows in English there until its
translation is updated; `site/scripts/api_zh.py update`, then `check` and
`lint`, as `site/README.md` describes.

## Environment

**Use the project venv, not the machine's base interpreter.** The base Anaconda
install has NumPy 2.x against modules compiled for 1.x, so `agnpy`, `astropy`
and `emcee` cannot be imported there at all.

```bash
.venv/Scripts/python.exe -m pytest tests -q          # Linux/macOS: .venv/bin/python
.venv/Scripts/python.exe -m ruff check src tests tools
```

`requirements-dev.lock` records one dependency combination the suite passes
with; `pyproject.toml` holds the supported ranges.

## Before committing

```bash
.venv/Scripts/python.exe -m ruff check src tests tools   # must be clean
.venv/Scripts/python.exe -m pytest tests -q              # ~6 min, 310 tests
.venv/Scripts/python.exe -m pytest tests -q -m "not slow"  # ~1 min, quick pass
```

Markers: `slow` for anything over a few seconds, `regression` for comparisons
against `legacy/` or a published table.

**`main` takes changes only through a pull request.** GitHub refuses a direct
push. Work on a branch, open a pull request, and merge it (squash or rebase)
once the CI checks pass; no approval is required. Every merge to `main`
publishes the website.

`README.md` is English and `README.zh-CN.md` is the same document in Chinese.
Change both together.

## Rules that are not negotiable

**`legacy/` is read-only.** It is the regression baseline and, for anything not
yet reproduced, the only code that produced results. Its checksums are in
`legacy/README.md`.

`src/cosmoebl/legacy_compat/reference/` is the runnable copy `legacy-fit`
drives. `s21_page_tau_exact_core.py` there is byte-identical to `legacy/`; the
driver differs only by what `tools/patch_reference_driver.py` applies, none of
it physics or numerics. **Edit that tool, not the driver**, and re-run it: a
newer script from the author is patched by dropping it in and running the tool,
which refuses to place a patch whose anchor moved.
`tests/test_legacy_reference_patches.py` asserts the shipped copy is what the
tool produces. Anything added has to keep the default path producing what it
produced before, and be reachable from the configuration rather than
hard-coded. Both files are excluded from ruff and mypy for the same reason
`legacy/` is read-only: reformatting them destroys the comparison. The website
publishes neither: `site/scripts/prebuild.py` builds the calculator's wheel
from an allowlist of engine modules (`ENGINE`), and `site/astro.config.mjs`
leaves `cosmoebl.legacy_compat.reference` out of the API reference. Keep both
when adding modules or pages.

**`to_yaml()` output has to parse.** It is what `--print-config` prints, what
is written beside every run, and what the interactive window's Save button
builds its output from, so anything it emits must read back as the same value.
Strings go through `_yaml_string`, which single-quotes: double quotes make a
Windows path (`D:\runs\...`) a YAML escape error. Numbers go through
`_yaml_number`, because YAML 1.1 reads `1e-10` as text.

A setting is not wired up until `tests/test_legacy_config_reaches_driver.py`
says so. It executes the driver's configuration block with a configuration
applied and reads the constants back, which is the only check that catches a
setting that is parsed, written, and then ignored — how
`output.corner_plot` was found to have no effect on the science profile, where
the driver's `else:` branch reassigns it after reading the environment.

**The dependency direction holds.** `cosmology` and `ebl` must never import
`agnpy`, `astropy`, `emcee`, `pandas` or `matplotlib`. That is what keeps
`pip install cosmoebl` a two-dependency install and lets the engine be
validated and cited on its own. `agnpy` and `astropy` appear only in `sed`;
`emcee` only in `inference.sampler`; `pandas` only in data loaders.
`inference.convergence` deliberately needs neither, so a chain can be checked
without them.

**Numbers in comments and docstrings are measured, not estimated.** Every
tolerance, timing and accuracy figure in this repository came from running
something. If you change one, re-measure it; if you add one, measure it first
and say what you measured against. Mark anything scaled or extrapolated as
such.

**When a test fails, find out which side is wrong before touching either.**
Several tests here exist because a first draft asserted something false about
the physics — that `a(x) → x^(2/3)` with unit coefficient, that split R-hat
cannot see a stuck chain, that a `z`-space round trip measures inversion
accuracy. Each was corrected against the data. Loosening a tolerance to make a
test pass is how those errors would have survived.

**The convergence gate is load-bearing.** `PosteriorSamples.parameter_table()`
refuses a chain that fails its diagnostics. Do not add a bypass. If a run needs
numbers out of a short chain, that is a reason to run it longer, and the
refusal message says by how much.

## Where the time goes

With the opacity emulated, one SED likelihood call is ~200 ms and 197 ms of
it is agnpy's Syn+SSC forward model — 79% of that inside astropy unit
dispatch, not arithmetic. A `science` chain is ~10 h per source per core.

On the exact chain, which is what `legacy-fit` runs, that ordering reverses:
the opacity is essentially all of it, and how the S21 uncertainty is
propagated decides how much. Same PAge point, same grid, 40 energies, one
core: τ alone is 0.74 s on the quick grid and 5.14 s on science; τ with
σ_τ is 1.00 s and 8.33 s, because the central field and the 15 error
responses go through the integral together. The reference engine
(`opacity.engine: legacy`) recomputes each response separately, which is
3.16 / 50.0 s quick and 13.2 / 226 s science — 27–50× on the path a fit
actually spends its time on, for numbers that agree to 8e-9. Whole fits:
97 s against 2151 s for 38 walkers and two steps on a coarse grid, with the
chains agreeing to 2.4e-11. A whole `science` profile -- 64 walkers, 2800
steps, the 17 FL16Y energies above 1 GeV -- extrapolates from measured
per-call costs to 13.1 days on one core against 406, or 9.8 h against 12.7
days on the 32 processes emcee can use with 64 walkers. On that grid the
opacity is ~100% of a likelihood call and agnpy has vanished into the noise;
on the quick grid it is 77%.
`tools/bench.py` regenerates every timing quoted in the docs; run it instead
of editing a number, and expect ±20–30% between sessions from machine load.
The parallel axis that costs nothing in accuracy is sources:
`cosmoebl batch --workers N` / `fit_catalogue(..., workers=N)`. Do not reach
for an emcee `pool` on Windows: `Pool.map` re-pickles the whole likelihood,
including the 1701×1701 supernova inverse covariance, every step.

If you change how agnpy is called or replace the SSC kernel, the regression
tests in `tests/test_sed.py` (forward model, and the end-to-end
`log_likelihood_sed` comparison) are what say whether the numbers survived.

## Comparing against `legacy/`

`legacy/PAge_SED_EBL_visualization_on.py` imports `sherpa.data.Data1D` and
never uses it — the name appears nowhere else in its 7,140 lines. Rather than
installing sherpa, inject a stub:

```python
stub = types.ModuleType("sherpa.data"); stub.Data1D = object
package = types.ModuleType("sherpa"); package.data = stub
sys.modules["sherpa"] = package; sys.modules["sherpa.data"] = stub
```

It resolves its configuration at import time, so a comparison sets it in the
environment before importing: `SSC_SED_PATH`,
`SHOW_INTERACTIVE_PREFIT_GUI=0`, `MPLBACKEND=Agg` and the five data-file paths.
`tests/test_sed.py` and `tests/test_likelihood.py` do this in a subprocess;
copy from there rather than reinventing it. `SSC_SOURCE_NAME` and
`SSC_REDSHIFT` appear in those setups but the script never reads them — its
`SOURCE_NAME` and `REDSHIFT` are constants. In the `legacy_compat` copy they
are reachable through the override document, which is what lets `legacy-fit`
run a source other than FL16Y.

## Data

The observational catalogues ship inside the package as
`src/cosmoebl/data/catalogues.zip`, built by `tools/bundle_catalogues.py`. The
loose files the full test run reads live in `data/raw/` and are **not** in git
(the Pantheon+ covariance alone is 32 MB). `data/raw.sha256` records which
versions the analysis used; `data/README.md` says where they come from. The S21
reference tables *are* shipped, inside the package at
`src/cosmoebl/data/s21/`, and `cosmoebl.io.tables` verifies their checksums on
load. Regenerate them with `tools/extract_s21_tables.py`; never edit the
`.npz` by hand.

## Configuration is the single source of truth

Prior ranges live in `configs/priors.yaml` and the prior table is generated
from them (`PriorSet.to_markdown()`). Analysis schemes live in
`configs/scheme_*.yaml`. If a number belongs in a paper table, it should be
generated from the configuration rather than typed twice: two copies of a number
drift apart, and nothing detects it.
