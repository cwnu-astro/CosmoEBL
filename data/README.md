# Data

Reference tables and observational catalogues are split by whether the package
can function without them.

| | where | shipped in the wheel? | in git? |
|---|---|---|---|
| S21 reference tables | `src/cosmoebl/data/s21/` | yes | yes |
| observational catalogues | `src/cosmoebl/data/catalogues.zip` | yes | compressed archive |

## S21 reference tables — `src/cosmoebl/data/s21/`

They live inside the package rather than here, because the engine is useless
without them and `importlib.resources` has to find them after an install.

**Terms.** The tables were released at <https://www.ucm.es/blazars/ebl>
alongside Saldana-Lopez et al. (2021, MNRAS 507, 5144,
doi:10.1093/mnras/stab2393). That page states no licence and no terms of use,
and the paper carries a standard OUP copyright line rather than a Creative
Commons one. They are redistributed here in good faith, for scientific use,
with attribution, because an installed package cannot depend on a third-party
web page; a request for explicit permission to redistribute is part of the
release checklist and its outcome belongs in `NOTICE`. **Any publication that
uses cosmoebl must cite Saldana-Lopez et al. (2021).**

| file | contents | unit |
|---|---|---|
| `s21_luminosity_density.npz` | `central`, `sigma` — the engine's input `j_ν(λ, z)` | erg s⁻¹ Mpc⁻³ Hz⁻¹ |
| `s21_official_ebl.npz` | `central`, `sigma` — S21's own published `λI_λ`, **validation only** | nW m⁻² sr⁻¹ |
| `manifest.json` | per-array SHA-256 and provenance | |

Each holds a shared `wavelength_um` (250 points, 0.1–1000 μm) and `redshift`
(37 points, z = 0 to 6), with values indexed `[wavelength, redshift]`.

They were lifted out of `legacy/s21_page_tau_exact_core.py`, where they were
embedded as `r"""..."""` literals — 428 KB, 84% of that file:

| constant | became |
|---|---|
| `J_CURVE_DATA` | `s21_luminosity_density.npz` → `central` |
| `J_ERROR_DATA` | `s21_luminosity_density.npz` → `sigma` |
| `OFFICIAL_EBL_DATA` | `s21_official_ebl.npz` → `central` |
| `OFFICIAL_EBL_ERROR_DATA` | `s21_official_ebl.npz` → `sigma` |

Regenerate, or check the parser against the original:

```bash
python tools/extract_s21_tables.py
python tools/extract_s21_tables.py --verify-against-legacy
```

Values are float64 all the way through, so the round trip is bit-exact and the
tests assert equality rather than closeness. **Do not edit the `.npz` files** —
`cosmoebl.io.tables` verifies every array against the checksum in
`manifest.json` on load and raises `TableChecksumError` on any mismatch.

Two properties of the published data are asserted by the tests rather than
silently relied on:

- `j_ν` is strictly positive everywhere, which is what makes log-space
  interpolation safe.
- The official EBL curve is **exactly zero for z ≥ 5.8** (252 of 9250 entries).
  That is physical — an observer at z ≈ 6 sees almost no accumulated starlight
  — but any comparison that divides by it would blow up there.
- The published `sigma` for `j_ν` contains 3 non-finite or negative
  interpolation artefacts. They are kept as-is; repairing them is a modelling
  decision owned by `cosmoebl.ebl.uncertainty`, not by the data files.

## Observational catalogues — bundled offline defaults

The wheel and source distribution include `src/cosmoebl/data/catalogues.zip`.
It contains the six original files listed below, verified against
`cosmoebl.io.fetch.CATALOGUES` and `data/raw.sha256`. The archive preserves their
bytes; it does not reformat or preprocess scientific inputs.

When `legacy-fit` omits `data.root`, the package extracts these catalogues into
`$XDG_CACHE_HOME/cosmoebl/catalogues/<checksum-id>` (by default
`~/.cache/cosmoebl/catalogues/<checksum-id>`; Windows also supports
`LOCALAPPDATA`). Files are checked before reuse; a missing or damaged cache
file is restored from the archive. Installation directories need no write
permission and the workflow needs no download.

Only `data.sed` needs to be configured for a new source. To replace one catalogue,
set its YAML key to an absolute path. To replace the whole set, use `data.root`
and the file names below. Explicit overrides take precedence and are not
restricted to the bundled checksums. Saved run configurations record the resolved
paths. Other catalogue loaders search explicit/local paths before these bundled
defaults.

The raw build inputs can remain in `data/` or `data/raw/` outside git. Rebuild the
tracked archive only after checking provenance and updating the checksum manifest
when appropriate:

```bash
python tools/bundle_catalogues.py --source data
```

| file | size | source |
|---|---|---|
| `Pantheon+SH0ES.dat` | 566 KB | [PantheonPlusSH0ES/DataRelease](https://github.com/PantheonPlusSH0ES/DataRelease) |
| `Pantheon+SH0ES_STAT+SYS.cov` | 32 MB | same |
| `Hz_data_32points.xlsx` | 9 KB | compiled H(z) cosmic-chronometer measurements |
| `HzTable_MM_BC03.dat` | 791 B | Moresco et al. cosmic chronometers (BC03 stellar library) |
| `data_MM20.dat` | 799 B | Moresco et al. 2020 systematic-error components |
| `quasar_lusso2020_real.csv` | 96 KB | Lusso et al. 2020 quasar sample |

For maintaining an external copy, four of the six have a canonical published
location; the bytes there were verified against `raw.sha256` on 2026-09-02.
Fetching them is optional for installations with the bundled archive:

```bash
cosmoebl fetch-data                 # into data/raw/; a mismatch is deleted, not kept
cosmoebl fetch-data --only Pantheon+SH0ES.dat data_MM20.dat
```

| file | canonical location | status |
|---|---|---|
| `Pantheon+SH0ES.dat` | `PantheonPlusSH0ES/DataRelease` on GitHub, `Pantheon+_Data/4_DISTANCES_AND_COVAR/` | fetched, verified |
| `Pantheon+SH0ES_STAT+SYS.cov` | same directory | fetched, verified |
| `HzTable_MM_BC03.dat` | `gitlab.com/mmoresco/CCcovariance`, `data/` | fetched, verified |
| `data_MM20.dat` | same directory | fetched, verified |
| `Hz_data_32points.xlsx` | none — a compilation assembled for the original analysis | obtain from the authors |
| `quasar_lusso2020_real.csv` | none — a column-selected export of VizieR `J/A+A/642/A150` | obtain from the authors, or rebuild from VizieR |

The URLs and checksums live in `cosmoebl.io.fetch.CATALOGUES`; `raw.sha256` is
the `sha256sum`-compatible export of that list and a test keeps the two in
agreement. If an upstream release changes, the download is refused and reported
rather than silently accepted — that is a fact about the data worth knowing,
not something to update past. To check what is already on disk:

```bash
cd data/raw && sha256sum -c ../raw.sha256
```

## Per-source SED data

The 332-source multiwavelength SED set is not stored here. It is a data product
in its own right and should get its own Zenodo DOI rather than living in a code
repository. Two single sources are kept as fixtures: `legacy/example_sed/`, and
`examples/FL16Y_J0159/` for the `legacy-fit` regression. The latter CSV and
the prior file live in `src/cosmoebl/data/defaults/`. These files ship unchanged
with source and wheel installations, so `legacy-fit` does not require a separate
`configs/priors_legacy.yaml`. Set per-run overrides in the run YAML's `parameters`.

One thing to fix during the port: the legacy loader decides whether a row is a
measurement by testing `err_flux > 0`, ignoring the `is_upper` column that the
CSVs already carry. Any catalogue that reports an upper limit *with* a nonzero
error would be silently fitted as a detection.
