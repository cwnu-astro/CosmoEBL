"""Build the offline catalogue archive from checksum-verified original files."""

from __future__ import annotations

import argparse
import zipfile
from pathlib import Path

from cosmoebl.io.fetch import CATALOGUES, sha256_of


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=root / "data")
    args = parser.parse_args()
    for item in CATALOGUES:
        if sha256_of(args.source / item.name) != item.sha256:
            raise ValueError(f"Catalogue differs from the recorded version: {item.name}")
    target = root / "src/cosmoebl/data/catalogues.zip"
    with zipfile.ZipFile(target, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for item in CATALOGUES:
            info = zipfile.ZipInfo(item.name, date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            archive.writestr(info, (args.source / item.name).read_bytes(), compresslevel=9)
    print(f"Bundled {len(CATALOGUES)} verified catalogues: {target}")


if __name__ == "__main__":
    main()
