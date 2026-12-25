# legacy/

The original research code, unmodified. **Do not edit anything in this
directory.**

It is here for two reasons:

1. **Regression baseline.** Every ported module has to reproduce what these
   scripts produce, within a stated tolerance. Change them and the baseline
   stops meaning anything.
2. **Provenance.** It is the code CosmoEBL was ported from.

| file | lines | SHA-256 (first 16) |
|---|---|---|
| `s21_page_tau_exact_core.py` | 3,836 | `ccb73b43cbcf9783` |
| `PAge_SED_EBL_visualization_on.py` | 7,140 | `540cc151573e38d0` |
| `example_sed/FL16Y J0159.5+1046_fit_data.csv` | 78 rows | `faec041cfb8525af` |

## What this snapshot does

It fits one source, which is hardwired:

```python
SINGLE_SOURCE_ONLY = True
SOURCE_NAME = "FL16Y J0159.5+1046"
REDSHIFT = 1.6772
```

`_run_batch_from_excel()` implements a scheduler for a whole catalogue —
concurrency, checkpoint/resume, per-source logs — but nothing in this snapshot
calls it: `__main__` only calls `main()`, and `RUN_BATCH_FROM_EXCEL = False` is
never read. In CosmoEBL that is `cosmoebl batch`.

## Running it

Needs `agnpy`, `emcee`, `astropy`, `pandas`, `openpyxl`, `matplotlib` on top of
numpy/scipy, plus the catalogues in `../data/raw/`. There is no pinned
environment.

Two settings dominate everything:

```bash
QUICK_TEST=0                              # otherwise: 2 burn-in + 4 production steps
S21_UNCERTAINTY_MODE=exact_linear_response  # ~16x cost per likelihood call
```

`QUICK_TEST` defaults to `"1"`. Output filenames record which mode ran —
`*_joint_quick_*` versus `*_joint_mcmc_*` — which is the fastest way to tell
what an existing result directory actually contains.

## Measured cost

Single core, Python 3.11, `compute_central_tau_for_page` at z = 1.6772 with 40
energy points:

| profile | central τ | τ + 15-bin σ (the default likelihood path) |
|---|---|---|
| quick | 3.48 s | 53.66 s |
| standard | 7.05 s | — |
| science | 15.16 s | ≈ 233 s (scaled, not measured) |

τ itself agrees to three significant figures across all three profiles
(17.633 / 17.640 / 17.641 at 1 TeV) — the cost is not buying accuracy.

At 53.66 s per likelihood call, a `science` chain (64 walkers × 2800 steps)
is 14 days per source on 8 processes. The shared-grid restructuring in
`docs/architecture.md` removes a factor of ~55 from this without changing the
physics.
