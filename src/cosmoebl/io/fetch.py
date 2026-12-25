"""Fetch the observational catalogues from where they were published.

``data/raw/`` is not in git -- the Pantheon+ covariance alone is 32 MB -- and
``data/raw.sha256`` records which bytes the analysis used. This module closes
the loop: it knows the canonical URL for every file that has one, downloads it,
and refuses to keep anything whose SHA-256 differs from the recorded value. A
mismatch means the upstream release changed, and that is something to know
about, not to paper over.

Four of the six files have a stable published location and were verified
byte-for-byte against those locations. The other two are products assembled
for the original analysis -- a compiled H(z) table and a column-selected export
of the Lusso et al. (2020) quasar sample -- with no canonical download of that
exact file. They are listed so the manifest is complete, and reported as
``manual`` rather than fetched.

The checksums here are the single source; ``data/raw.sha256`` is the
``sha256sum``-compatible export of them, and a test asserts the two agree.
"""

from __future__ import annotations

import hashlib
import shutil
import urllib.request
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

__all__ = [
    "CATALOGUES",
    "FetchResult",
    "RemoteFile",
    "fetch_catalogues",
    "sha256_manifest_lines",
    "sha256_of",
]

_PANTHEON = (
    "https://raw.githubusercontent.com/PantheonPlusSH0ES/DataRelease/main/"
    "Pantheon%2B_Data/4_DISTANCES_AND_COVAR/"
)
_MORESCO = "https://gitlab.com/mmoresco/CCcovariance/-/raw/master/data/"


@dataclass(frozen=True)
class RemoteFile:
    """One observational input: where it came from and what it must hash to."""

    name: str
    sha256: str
    source: str
    #: Canonical download location; ``None`` for derived products.
    url: str | None = None
    size_bytes: int | None = None
    #: How to obtain the file when there is no URL.
    note: str = ""

    @property
    def fetchable(self) -> bool:
        return self.url is not None


CATALOGUES: tuple[RemoteFile, ...] = (
    RemoteFile(
        "Pantheon+SH0ES.dat",
        "1cb0fc379ef066afdc2ffd1857681cc478024570d8a3eba284fb645775198cf8",
        "Pantheon+ (Brout et al. 2022; Scolnic et al. 2022), PantheonPlusSH0ES/DataRelease",
        url=_PANTHEON + "Pantheon%2BSH0ES.dat",
        size_bytes=579_283,
    ),
    RemoteFile(
        "Pantheon+SH0ES_STAT+SYS.cov",
        "abf806d966485e64afdb359c87bffc0ecc00d05eff0a31ced66f247385df0fdc",
        "Pantheon+ statistical + systematic covariance, same release",
        url=_PANTHEON + "Pantheon%2BSH0ES_STAT%2BSYS.cov",
        size_bytes=33_284_960,
    ),
    RemoteFile(
        "HzTable_MM_BC03.dat",
        "32ce92caf251cb60a7a837c71f1856bea2b44fa5c1041f85410d11cb8164da98",
        "Moresco et al. 2020 cosmic chronometers, BC03 library, gitlab.com/mmoresco/CCcovariance",
        url=_MORESCO + "HzTable_MM_BC03.dat",
        size_bytes=791,
    ),
    RemoteFile(
        "data_MM20.dat",
        "577ac2f346e346fe7cf94daa7b7000c05d04ebc8a029cda31e0d8643b956a485",
        "Moresco et al. 2020 systematic-error components, same repository",
        url=_MORESCO + "data_MM20.dat",
        size_bytes=799,
    ),
    RemoteFile(
        "Hz_data_32points.xlsx",
        "4d5efb1578b6837857392273eb7389450cd17e8ca300691f74f196dff0522f70",
        "compiled H(z) cosmic-chronometer measurements (32 points)",
        note=(
            "A compilation assembled for the original analysis; no canonical download "
            "exists for this exact file. It ships with the package, in "
            "cosmoebl/data/catalogues.zip."
        ),
    ),
    RemoteFile(
        "quasar_lusso2020_real.csv",
        "1be1de9b3834bacc9e9845f001465ff2e4199c655f2d9a2fbb7d3877b76f842c",
        "Lusso et al. 2020, A&A 642, A150 (VizieR J/A+A/642/A150), column-selected",
        note=(
            "A CSV export built from the VizieR table; no canonical download exists for "
            "this exact file. It ships with the package, in cosmoebl/data/catalogues.zip."
        ),
    ),
)
"""Every observational input file, with its expected SHA-256.

Entries with a canonical download location carry its URL; the rest are derived
products, which exist only in the archive that ships with the package.
"""

Downloader = Callable[[str, Path], None]


@dataclass(frozen=True)
class FetchResult:
    """What happened to one file."""

    file: RemoteFile
    #: ``present`` | ``downloaded`` | ``manual`` | ``hash_mismatch`` | ``failed``
    status: str
    detail: str = ""

    @property
    def ok(self) -> bool:
        return self.status in {"present", "downloaded"}


def sha256_of(path: Path | str, chunk_size: int = 1 << 20) -> str:
    """Hex SHA-256 of a file, streamed so the 32 MB covariance is not loaded whole."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_manifest_lines() -> list[str]:
    """The catalogue in ``sha256sum`` format, one line per file, sorted by name."""
    return [f"{item.sha256} *{item.name}" for item in sorted(CATALOGUES, key=lambda f: f.name)]


def _urllib_download(url: str, destination: Path) -> None:
    with urllib.request.urlopen(url, timeout=120) as response, destination.open("wb") as handle:
        shutil.copyfileobj(response, handle)


def fetch_catalogues(
    destination: Path | str,
    *,
    only: Sequence[str] | None = None,
    force: bool = False,
    downloader: Downloader | None = None,
) -> list[FetchResult]:
    """Download what has a URL, verify everything, report the rest.

    A file already present with the right checksum is left alone unless
    ``force``. A download whose checksum does not match is deleted -- the
    likelihoods must never see it -- and reported as ``hash_mismatch``.
    ``downloader`` exists so the logic can be tested without a network.
    """
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    download = downloader or _urllib_download

    known = {item.name: item for item in CATALOGUES}
    if only is not None:
        unknown = sorted(set(only) - set(known))
        if unknown:
            raise ValueError(f"Unknown catalogue file(s) {unknown}; known: {sorted(known)}.")
    selected = [item for item in CATALOGUES if only is None or item.name in set(only)]

    results: list[FetchResult] = []
    for item in selected:
        target = destination / item.name
        if target.exists() and not force:
            digest = sha256_of(target)
            if digest == item.sha256:
                results.append(FetchResult(item, "present"))
                continue
            if not item.fetchable:
                results.append(
                    FetchResult(
                        item,
                        "hash_mismatch",
                        f"present but sha256 {digest[:16]}... != recorded {item.sha256[:16]}...",
                    )
                )
                continue
        if not item.fetchable:
            results.append(FetchResult(item, "manual", item.note))
            continue

        partial = target.with_name(target.name + ".part")
        try:
            download(item.url or "", partial)
        except Exception as error:  # a network failure is an outcome, not a crash
            partial.unlink(missing_ok=True)
            results.append(FetchResult(item, "failed", f"{type(error).__name__}: {error}"))
            continue
        digest = sha256_of(partial)
        if digest != item.sha256:
            partial.unlink(missing_ok=True)
            results.append(
                FetchResult(
                    item,
                    "hash_mismatch",
                    f"downloaded sha256 {digest[:16]}... != recorded {item.sha256[:16]}...; "
                    "file removed. The upstream release has changed; check before updating.",
                )
            )
            continue
        partial.replace(target)
        results.append(FetchResult(item, "downloaded"))
    return results
