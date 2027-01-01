# CosmoEBL

**Cosmology-consistent extragalactic background light and γγ opacity.**

**English** | [简体中文](README.zh-CN.md)

**Website and documentation: <https://cwnu-astro.github.io/CosmoEBL/>**

[Install](https://cwnu-astro.github.io/CosmoEBL/install/) ·
[Quick start](https://cwnu-astro.github.io/CosmoEBL/tutorials/) ·
[Data and PDF manual](https://cwnu-astro.github.io/CosmoEBL/data/) ·
[Online calculator](https://cwnu-astro.github.io/CosmoEBL/demo/) ·
[Video introduction](https://github.com/cwnu-astro/CosmoEBL/releases/tag/intro-video) ·
[API reference](https://cwnu-astro.github.io/CosmoEBL/api/cosmoebl/)

[![arXiv](https://img.shields.io/badge/arXiv-2612.42633-b31b1b.svg)](https://arxiv.org/abs/2612.42633)
[![License: BSD-3-Clause](https://img.shields.io/badge/License-BSD--3--Clause-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.11%2B-blue.svg)](pyproject.toml)
![Status](https://img.shields.io/badge/status-pre--release-orange.svg)
[![CWNU Astronomy](https://img.shields.io/badge/CWNU-Astronomy-2C6C7C.svg)](https://github.com/cwnu-astro)

Developed at the **School of Physics and Astronomy, China West Normal
University (CWNU)**.

> ⚠️ **Pre-release.** Every layer is ported and validated against the original
> code, but the public API may still change before the first tagged release.

## What this package is for

High-energy γ-rays are attenuated on their way to us by pair production against
the extragalactic background light (EBL), with a survival probability of
`exp(−τ_γγ(E, z))`. `agnpy`, `gammapy` and the released tables of the
Franceschini, Finke and Domínguez models distribute τ as a **static table
precomputed under the fixed ΛCDM cosmology its model assumed**. `ebltable` can
also redo the line-of-sight integral for other ΛCDM parameters, but the EBL it
integrates was still built under the model's own cosmology.

That is a problem, because τ *depends* on cosmology. The comoving luminosity
density `j_ν(λ,z)` is inferred from observed fluxes through `L = 4πD_L²F`, the
comoving shell volume `ΔV_C` depends on the expansion history, and so does the
line-of-sight path element `dl/dz`. **Swap the cosmology and those tables
silently stop being self-consistent — with no error raised.**

This matters in practice: γ-ray attenuation is increasingly used to *measure*
H₀, while relying on opacity tables that already assumed one.

`cosmoebl` does not interpolate a table. It re-derives the whole chain under
the spatially flat expansion history you hand it:

```
j_ν(λ,z)  ──rescale──▶  j_ν^new  ──line-of-sight integral──▶  λI_λ(λ,z)
                                                                  │
                                                                  ▼
      τ_γγ(E, z_s)  ◀──triple integral──  n_EBL(ε, z)  ◀──convert──┘
```

## Design principles

1. **Cosmology is an argument, not a constant.** Physics modules depend only on
   a `Cosmology` protocol (`H(z)`, `D_C`, `D_L`, `dt/dz`, `ΔV_C`). PAge, ΛCDM,
   wCDM or any other spatially flat model implementing it plugs in without
   touching the EBL code.
2. **A lightweight core.** The luminosity-density → EBL → τ chain needs only
   `numpy` and `scipy`. `agnpy`, `emcee` and `matplotlib` are optional extras,
   so the engine can be installed, validated and cited on its own.
3. **Uncertainties are first class.** Luminosity-density errors propagate
   linearly into τ per redshift bin, rather than being applied as an
   after-the-fact fractional scaling.
4. **Exact and fast, with a measured gap.** Full integration and an emulator
   coexist; the emulator must report its own error bound against the exact
   calculation.
5. **Reproducible.** Every opacity table, emulator and fit is written with a
   record of the git commit, the settings, the input checksums and the
   dependency versions that produced it.

## Install

CosmoEBL needs Python 3.11–3.13. It is not on PyPI yet, so install it from
source:

```bash
git clone https://github.com/cwnu-astro/CosmoEBL
cd CosmoEBL
python -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .\.venv\Scripts\Activate.ps1
python -m pip install -e ".[all]"  # SED modelling, likelihoods, sampler, plots
```

`python -m pip install -e .` installs the EBL and opacity engine alone, on
`numpy` and `scipy`; `".[sed]"` adds the SED model (agnpy). The
[installation page](https://cwnu-astro.github.io/CosmoEBL/install/) covers Conda,
Windows and macOS, and how to check the result.

To work on the code:

```bash
python -m pip install -e ".[dev]"
pytest
ruff check src tests tools
```

`requirements-dev.lock` records one exact set of versions that passes the whole
test suite, while `pyproject.toml` holds the supported ranges. To reproduce a
result exactly, use the lock file: `pip install -r requirements-dev.lock`.

## Quick start

```bash
# γγ optical depth under one PAge background, with the S21 uncertainties propagated
cosmoebl tau --t0 13.72 --h0 69.1 --q0 -0.471 \
             --z-max 3.5 --source-redshift 1.6772 \
             --with-uncertainty --out results/

# fit one source; the configuration fixes or frees the cosmology
cosmoebl fit --config configs/scheme_a.yaml \
             --source "FL16Y J0159.5+1046" --redshift 1.6772 \
             --sed "examples/FL16Y_J0159/FL16Y J0159.5+1046_fit_data.csv" \
             --profile smoke --out results/

# build a (t0, H0, q0) → τ interpolator and measure its error (about 10 minutes)
cosmoebl emulator --n-nodes 4 --z-max 3.5 --validate 8 --progress --out emulator.npz
```

In Windows PowerShell, put each command on one line: `\` does not continue a
line there. `--profile smoke` only checks that the fit runs, in a minute or two,
and by design ends with `NO parameter table`; a real fit uses
`--profile science`, about 10 hours on one core.

```python
import numpy as np
from cosmoebl.cosmology import PageCosmology
from cosmoebl.ebl import rescale_to_cosmology, optical_depth_with_uncertainty

cosmo = PageCosmology(t0_gyr=13.72, h0=69.1, q0=-0.471)
energy_tev = np.geomspace(0.03, 30.0, 40)            # observed energies
result = optical_depth_with_uncertainty(
    rescale_to_cosmology(cosmo), energy_tev, z_max=3.5, source_redshifts=[1.6772]
)
tau, sigma_tau = result.at_source_redshift(1.6772)   # each [source, energy]; row 0 is this source
```

The [quick start](https://cwnu-astro.github.io/CosmoEBL/tutorials/) on the website
walks through a complete joint fit of one source.

## Single-source SED preparation

Install the current source with `pip install -e ".[prepare]"`, then run:

```bash
cosmoebl prepare-sed "path/to/Source_Name/raw_Sed.csv" --out results/sed_prepared
```

This writes `Source_Name_fit_data.csv`, `Source_Name_SED.png` and
`Source_Name_fit_data_SED_plot.png`. The source name defaults to the input folder;
override it with `--source-name`. Spaces in it become underscores in the two image
names. Without `--out`, files go beside the input.
Existing outputs require `--overwrite`; `--no-plots` writes only the CSV.
The Python API is `cosmoebl.pipeline.prepare_sed(input_csv, output_directory=...)`.
No model fitting or redshift/EBL correction is performed.

The input frequency is in Hz and flux/error in νFν (erg cm⁻² s⁻¹).
At energies ≥100 MeV, retain the latest reference year at each exact frequency;
below that threshold use all years. Average detections with inverse-variance
weights, scatter and a 5% error floor. Keep the largest upper limit separately.
See [SED preparation](docs/sed-preparation.md) for field and plotting conventions.

## Status

Every layer is ported and validated: reference tables, cosmology, the EBL and
opacity chain with its uncertainty propagation and emulator, the one-zone
Syn+SSC forward model, four composable dataset likelihoods, priors, the
sampler with its convergence gate, and single-source and batch pipelines.
See [`docs/architecture.md`](docs/architecture.md).

**Validation.** Recomputing S21's EBL from their luminosity density, under the
cosmology they assumed, reproduces their published curve to 1-4%. Against the
legacy engine at identical settings τ and σ_τ agree to 1e-8, the SED forward
model to 3.5e-7 -- a residual entirely accounted for by the intentional
`Gyr_per_H0` correction propagating as `F ∝ D_L⁻²` -- and every likelihood's
χ² to 1e-7 or better. The Breit-Wheeler cross-section peaks at 0.256 σ_T at
ε ≈ 2 ε_th, matching the textbook value without reference to any
implementation.

**The convergence gate.** `parameter_table()` refuses a chain that has not
converged. Measured on the real data: under the research code's quick-test
settings (38 walkers, 2 burn-in + 4 production steps) all eight cosmological
parameters have posterior half-widths between 0.63 and 1.23 times the walker
initialisation scatter. Run to 800 + 4000 steps, the posterior half-width on H₀
is **2.7**, matching the Wang et al. reference value of 2.8.

**Performance**, per likelihood call at the settings the legacy code used by
default:

| | measured |
|---|---|
| legacy opacity engine (τ + σ_τ) | 53.66 s |
| ported exact chain | 1.36 s |
| emulator lookup | **112 µs** |
| agnpy Syn+SSC forward model (74 energies) | 197 ms |

With the opacity out of the way, a full SED likelihood call is about 200 ms
and 99% of it is agnpy -- of which 79% is astropy unit bookkeeping rather than
arithmetic. A `science` chain (179,200 calls) is therefore about **10 hours per
source per core**; `cosmoebl batch --workers N` fits sources in parallel
processes and scales close to linearly. The numbers are medians printed by
`tools/bench.py`; re-run it rather than editing them.

The original research code is preserved unmodified under [`legacy/`](legacy/)
as the reference implementation, and every ported layer is checked against it
as the regression baseline.

## Reproducing the reference fit

The repository includes the verified raw H(z)/Pantheon+/quasar catalogues,
the priors of the 18 parameters, the ported three-pass Nelder–Mead prefit
and walker initialisation, plus a golden-output compatibility command for
`FL16Y J0159.5+1046`:

```bash
pip install -e ".[all]"
cosmoebl legacy-fit --profile quick --processes 1 --out results/FL16Y_J0159_quick
```

The three prefit passes take most of the time. With `--nm-runs 1` the run was
measured at 9 min 20 s on one core; `--processes 8` shortens the sampling.

Everything that run can be told — the 18 priors, the Nelder–Mead prefit, the
interactive initial-parameter window, the emcee shape, the integration grid,
and the output switches — lives in one file:

```bash
cosmoebl legacy-fit --config configs/legacy_fit.yaml
cosmoebl legacy-fit --print-config          # what every setting resolves to
```

Keys the file omits keep their defaults, and a misspelled key is an error
rather than a silent no-op.

Set `background: true` at the top level of the YAML to run detached, like
`nohup`. The command returns a PID and log path; the fit continues after the
terminal closes. Background mode always disables the manual parameter window,
even with `visualization.enabled: true` or `--visualize`. Output goes to
`legacy_fit_console.log` and the PID is saved in `legacy_fit.pid`, both under
`output.directory`. The default `background: false` keeps foreground execution.

Set the SED observations in `data.sed` alongside the other catalogues. Relative
input paths use `data.root`; an absolute path is also accepted. With `root: null`,
catalogues use the verified offline data bundled with the package, and a relative SED path uses the
working directory. `output.directory` selects the results directory, relative
to the working directory. `--sed` and `--out` remain optional overrides.
Older files with `source.sed` still work, but should not also define `data.sed`.

`--visualize` opens the SED initialisation window before MCMC, or set
`visualization.enabled: true` to make it the default for a file. Its YAML lists
select the parameters both displayed as sliders and optimized by the window's
Nelder–Mead button. Hidden parameters keep their YAML initial values. The window can reset, save, or save and start; saved values form
a complete reusable YAML inside the run directory. The window needs a display
and the run waits for it. The interactive example config enables it; set
`visualization.enabled: false` or use `--no-visualize` for an unattended run.

The exact S21 chain runs through `cosmoebl.ebl` by default, which pushes the
central photon field and the 15 S21 error responses through the integral
together instead of one at a time: 50.0 s to 1.00 s per call on the quick
grid, 226 s to 8.33 s on science, agreeing with the reference engine to
8×10⁻⁹ on both τ and σ_τ. `opacity.engine: legacy` restores the original
path for comparison.

`legacy-fit` writes its chain to `*_chain.csv` and leaves judging it to you. Check
convergence before using a science run; the rows are ordered by saved step, then
by walker:

```python
import pandas as pd
from cosmoebl.inference import diagnose

walkers = 64  # sampler.walkers in legacy_fit_config.yaml
table = pd.read_csv("results/my_run/Source_Name_joint_mcmc_chain.csv")
table = table.drop(columns="log_probability")
chain = table.to_numpy().reshape(-1, walkers, table.shape[1])
print(diagnose(chain, list(table.columns)).summary())
```

See [`PHASE1_LEGACY_COMPAT.md`](PHASE1_LEGACY_COMPAT.md) (in Chinese) for the
complete output manifest, the configuration reference and the native
`configs/legacy_joint.yaml` 18-dimensional fit path.

[`docs/manual.zh.md`](docs/manual.zh.md) is the tutorial version of the same
ground, in Chinese: install, first run, what every setting and every one of the
eighteen parameters means, and how to spend the time where it counts.
`docs/CosmoEBL 使用说明书.docx` is the same document in Word.

## Scientific context

The engine was developed for a joint analysis of PAge-parameterised background
cosmology, one-zone synchrotron + SSC emission of high-redshift *Fermi* BL Lac
objects, and the EBL model of Saldana-Lopez et al. (2021).

Key references:

| | |
|---|---|
| EBL model | Saldana-Lopez et al. 2021, MNRAS 507, 5144 |
| SSC radiative processes | Nigro et al. 2022, A&A 660, A18 (`agnpy`) |
| PAge parameterisation | Huang 2020, ApJL 892, L28 |
| Cosmological reference | Wang et al. 2024 (PAge Type-I quasar relation) |
| Sampler | Foreman-Mackey et al. 2013, PASP 125, 306 (`emcee`) |

## Attribution

`cosmoebl` is developed and maintained by the astronomy group at the **School
of Physics and Astronomy, China West Normal University (CWNU)**, Nanchong,
Sichuan, China.
Following the convention of the field — `agnpy`, `jetset`, `gammapy`,
`lenstronomy`, `sherpa` and `ebltable` are all named for what they do, not for
where they were written — the institution is carried by the GitHub
organisation ([`cwnu-astro`](https://github.com/cwnu-astro)), the package
metadata, `CITATION.cff` and the accompanying software paper, rather than by
the import name. Only survey and collaboration brands (`desi*`, `sdss*`,
`ctapipe`, `pyccl`) prefix the package itself.

The project and its repository are **CosmoEBL**; the distribution on PyPI,
the import and the command-line tool are `cosmoebl`, lowercase, as PEP 8 and
the whole scientific-Python ecosystem expect. Both refer to the same thing.

**Contact** — bug reports and feature requests belong in
[Issues](https://github.com/cwnu-astro/CosmoEBL/issues); for anything else,
<xiangyunchuan@cwnu.edu.cn>.

## License

BSD 3-Clause. See [LICENSE](LICENSE).

## Citing

If you use CosmoEBL, please cite the paper that introduces it:

> Xiang, Y., Li, H., Chen, H., Zhang, N. 2026, *CosmoEBL: Self-Consistent Joint
> Modeling of Cosmological Distances, BL Lac SEDs, and EBL Absorption*,
> [arXiv:2612.42633](https://arxiv.org/abs/2612.42633)

The BibTeX entry is in the
[documentation](https://cwnu-astro.github.io/CosmoEBL/#citation), and *Cite this
repository* on GitHub gives the same paper, from `CITATION.cff`.

**Whatever you cite for cosmoebl, also cite what it stands on.** These are
not courtesies; each is a published request by the people whose work is inside
every number this package produces. Full entries are in `CITATION.cff` and
`NOTICE`.

| you used | cite |
|---|---|
| anything at all | Saldana-Lopez et al. 2021, MNRAS 507, 5144 — the EBL model whose tables ship in the package |
| the PAge background | Huang 2020, ApJL 892, L28 |
| `cosmoebl.sed` | Nigro et al. 2022, A&A 660, A18 (agnpy) |
| `cosmoebl.inference` | Foreman-Mackey et al. 2013, PASP 125, 306 (emcee) |
| the `sn` likelihood | Brout et al. 2022, ApJ 938, 110; Scolnic et al. 2022, ApJ 938, 113 |
| the `hz` likelihood | Moresco et al. 2020, ApJ 898, 82 |
| the `qso` likelihood | Lusso et al. 2020, A&A 642, A150 |
| the shipped priors | Wang et al. 2024, ApJ 962, 103 |
