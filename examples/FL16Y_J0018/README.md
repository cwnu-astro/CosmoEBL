# FL16Y J0018.5+2947: website SED example

The project author supplied `_5328214029_Sed.csv` on 2026-11-07 for the
home-page online fit, identifying the source as FL16Y J0018.5+2947 at
redshift 2.05387. The raw file is preserved byte for byte; its SHA-256 is
`96c96631540e6ca4dcc40d8bec1eaa09ee927c866c7ec7316fcccae9f685b301`.

`FL16Y J0018.5+2947_fit_data.csv` is produced by the public
`cosmoebl.pipeline.prepare_sed` workflow. From the 127 original rows it retains
69 detections and 4 upper limits, using the existing preparation rules:

- Below 100 MeV, combine detections at the same exact frequency using
  inverse-variance weighting, scatter and the software's 5% error floor.
- At or above 100 MeV, first retain the latest reference year at each exact
  frequency, then combine detections from that year by the same rule.
- Keep the largest upper limit separately at each frequency; upper limits
  remain display-only in the online SED likelihood, as in the previous example.

To regenerate the prepared CSV from the repository root:

```bash
cosmoebl prepare-sed examples/FL16Y_J0018/_5328214029_Sed.csv \
  --source-name 'FL16Y J0018.5+2947' --no-plots --overwrite
```

The website selects this source in `site/ssc-source.yaml`. Its build recomputes
the distance and EBL opacity for each supported cosmology at the supplied
redshift; radiation priors and initial values use `configs/legacy_fit.yaml`.
