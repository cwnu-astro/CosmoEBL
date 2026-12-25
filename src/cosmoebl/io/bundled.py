"""Resolve the versioned observational catalogues included in installed packages."""

from __future__ import annotations

import hashlib
import os
import tempfile
import zipfile
from importlib.resources import files
from pathlib import Path

from cosmoebl.io.fetch import CATALOGUES, sha256_of


def default_catalogue_directory() -> Path:
    """Return verified bundled catalogues, extracting to a writable user cache.

    The cache is identified by the catalogue checksums, so installing a release
    with different data does not overwrite the inputs of an earlier run. No
    network access or write access to site-packages is required. Explicit YAML
    data paths are resolved by the caller and do not pass through this function.
    """
    manifest = "\n".join(f"{item.name}:{item.sha256}" for item in CATALOGUES)
    version = hashlib.sha256(manifest.encode()).hexdigest()[:16]
    cache_root = os.environ.get("XDG_CACHE_HOME")
    if not cache_root and os.name == "nt":
        cache_root = os.environ.get("LOCALAPPDATA")
    cache = Path(cache_root).expanduser() if cache_root else Path.home() / ".cache"
    destination = cache / "cosmoebl" / "catalogues" / version
    destination.mkdir(parents=True, exist_ok=True)
    missing = [
        item
        for item in CATALOGUES
        if not (destination / item.name).is_file()
        or sha256_of(destination / item.name) != item.sha256
    ]
    if not missing:
        return destination

    resource = files("cosmoebl.data").joinpath("catalogues.zip")
    with resource.open("rb") as stream, zipfile.ZipFile(stream) as archive:
        for item in missing:
            # Read only manifest-listed basenames, never archive-provided paths.
            payload = archive.read(item.name)
            if hashlib.sha256(payload).hexdigest() != item.sha256:
                raise ValueError(f"Bundled catalogue checksum mismatch: {item.name}")
            handle = tempfile.NamedTemporaryFile(dir=destination, delete=False)
            partial = Path(handle.name)
            try:
                with handle:
                    handle.write(payload)
                # Concurrent runs may prepare identical bytes; replacement is atomic.
                partial.replace(destination / item.name)
            finally:
                partial.unlink(missing_ok=True)
    return destination
