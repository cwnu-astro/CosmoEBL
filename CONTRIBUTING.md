# Contributing

Thanks for looking. This document is for humans; the same rules are stated
for automated assistants in `CLAUDE.md`, and the two are kept in agreement.

## Setting up

```bash
git clone https://github.com/cwnu-astro/CosmoEBL
cd CosmoEBL
python -m venv .venv
.venv/Scripts/activate            # Linux/macOS: source .venv/bin/activate
python -m pip install -e ".[dev]"
```

`requirements-dev.lock` records one dependency set the full test suite passes
with, if you want to reproduce exactly that environment.

The observational catalogues ship with the package as one compressed archive.
The full test run also wants them as loose files in `data/raw/`, which is not in
git. Four of the six have a canonical published location and can be fetched and
verified in one step:

```bash
cosmoebl fetch-data                # into data/raw/, checked against data/raw.sha256
```

The remaining two are products assembled for the original analysis; the
command tells you which and `data/README.md` says where they come from.

## Before you open a pull request

```bash
python -m ruff check src tests tools
python -m ruff format --check src tests tools
python -m mypy
python -m pytest tests -q -m "not slow"    # ~1 min
python -m pytest tests -q                  # ~4 min; needs data/raw and legacy/
```

CI runs all of these on Linux and Windows for every supported Python, plus a
job that installs exactly the minimum versions declared in `pyproject.toml`.

`main` takes changes only through a pull request; a direct push is refused.
From a branch, or from a fork if you have no write access:

```bash
git switch -c my-change
git push -u origin my-change
```

Then open the pull request on GitHub. It can be merged (squash or rebase) once
the CI checks pass, and every merge to `main` publishes the website.

`README.md` is English and `README.zh-CN.md` is the same document in Chinese;
please change both together, or say in the pull request that one still needs it.

## What a change needs

**A reason in the commit message.** Every commit in this repository says why,
not only what. If you measured something to decide, put the number and what it
was measured against in the message.

**Numbers that were measured.** Any tolerance, timing or accuracy figure in a
comment, docstring or document came from running something. If you change one,
re-measure it. If you add one, say what you measured against. Mark anything
scaled or extrapolated as such.

**A test that would have failed before.** For a bug fix, the test that
reproduces it. For a numerical change, a comparison against `legacy/` or a
published table -- see the `regression` marker and the existing comparisons in
`tests/test_sed.py` and `tests/test_uncertainty.py` for the pattern.

**No loosened tolerances.** When a test fails, find out which side is wrong
before touching either. Several tests in this repository exist because a first
draft asserted something false about the physics; each was corrected against
the data. Loosening a tolerance to make a test pass is how such an error would
have survived.

## Rules that are not negotiable

- **`legacy/` is read-only.** It is the regression baseline and, for anything
  not yet reproduced, the only code that produced results.
- **The dependency direction holds.** `cosmology` and `ebl` never import
  `agnpy`, `astropy`, `emcee`, `pandas` or `matplotlib`. That is what keeps
  the core a two-dependency install. `agnpy` and `astropy` appear only in
  `sed`; `emcee` only in `inference.sampler`; `pandas` only in data loaders.
- **The convergence gate stays.** `PosteriorSamples.parameter_table()` refuses
  a chain that fails its diagnostics. Do not add a bypass. If a run needs a
  table from a short chain, that is a reason to run it longer.
- **Library code logs; it does not print.** Only the CLI decides where
  messages go.
- **Configuration is the single source of truth.** Prior ranges live in
  `configs/priors.yaml` and the prior table is generated from them.

## Reporting a scientific problem

If you believe a result is wrong -- a posterior that is too narrow, a
systematic the model does not account for, a data-quality issue -- open an
issue with the "scientific question" template. The evidence that helps most is
what was measured, against what, and what the alternatives are.

## Releasing

1. Update `CHANGELOG.md`: move `[Unreleased]` under a new version heading.
2. Set `__version__` in `src/cosmoebl/__init__.py`. It is the only place.
3. Commit, tag `vX.Y.Z`, push the tag.
4. Publish a GitHub Release from the tag. `.github/workflows/release.yml`
   builds the sdist and wheel, checks the tag against `__version__` and that
   the wheel carries the reference tables, and publishes to PyPI through
   trusted publishing -- no token is stored anywhere. The one-time PyPI-side
   setup is described at the top of that workflow file.
5. If the release is the first, update the `message` in `CITATION.cff` and
   the Citing section of `README.md`; Zenodo will mint a DOI once the
   repository is connected.

Rehearse on test.pypi.org first, with an environment named `testpypi`.
