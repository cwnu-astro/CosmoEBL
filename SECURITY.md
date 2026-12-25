# Security

## Scope

cosmoebl is a numerical library. The only code that touches the network is
`cosmoebl fetch-data`, which downloads the observational catalogues from their
published locations over HTTPS and refuses to keep any file whose SHA-256
differs from the recorded value. Nothing in the package executes downloaded
content, opens sockets otherwise, or reads credentials.

The classes of problem that would matter here:

- a checksum in `cosmoebl.io.fetch.CATALOGUES` or `data/raw.sha256` that
  does not correspond to the published file it claims to;
- a packaged reference table under `src/cosmoebl/data/s21/` whose checksum in
  `manifest.json` does not match the array, or a loader that skips the check;
- provenance output that misreports the git commit, dependency versions or
  table checksums a result was produced with.

## Reporting

Please report privately to <xiangyunchuan@cwnu.edu.cn> rather than in a public
issue. Include the version (`cosmoebl --version`) and, if a result is
involved, its `*_provenance.json`. You will get an acknowledgement within a
week; a fix ships as a patch release with the report credited unless you ask
otherwise.

## Supported versions

The latest release on PyPI. Pre-release commits on `main` are supported on a
best-effort basis.
