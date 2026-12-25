#!/usr/bin/env python3
"""Lift the S21 tables out of the legacy source into ``cosmoebl/data/s21/``.

Four tables are embedded as ``r\"\"\"...\"\"\"`` literals in
``legacy/s21_page_tau_exact_core.py`` -- 439 KB, 84% of that file. They are
data, not code, and keeping them inline means the module cannot be read,
diffed or checksummed sensibly.

The parser here reproduces ``read_s21_table_from_text`` exactly, including its
quirks: the redshift grid comes from the ``at z = [...]`` header comment rather
than from the columns, and any line that fails float conversion is skipped
rather than raising. ``--verify-against-legacy`` cross-checks the result
against the original function on the real file.

Values are parsed to float64 and stored as float64, so the round trip is
bit-exact -- the tests assert equality, not closeness.

Run from the repository root::

    python tools/extract_s21_tables.py
    python tools/extract_s21_tables.py --verify-against-legacy
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from io import StringIO
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
LEGACY_SOURCE = REPO_ROOT / "legacy" / "s21_page_tau_exact_core.py"
# Reference tables ship inside the package, so importlib.resources can find
# them after an install. data/ at the repo root holds only the third-party
# observational catalogues, which are deliberately not distributed.
OUTPUT_DIR = REPO_ROOT / "src" / "cosmoebl" / "data" / "s21"

CITATION = "Saldana-Lopez et al. 2021, MNRAS 507, 5144 (UniGE-UCM)"

# Which embedded literal goes into which output file, and what it means.
# The luminosity density is the engine's input; the official EBL curve is only
# ever a cross-check, which is why they are kept in separate files.
TABLES: dict[str, dict[str, dict[str, str]]] = {
    "s21_luminosity_density": {
        "central": {
            "constant": "J_CURVE_DATA",
            "unit": "erg s^-1 Mpc^-3 Hz^-1",
            "description": "comoving luminosity density j_nu(lambda, z), central values",
        },
        "sigma": {
            "constant": "J_ERROR_DATA",
            "unit": "erg s^-1 Mpc^-3 Hz^-1",
            "description": "1-sigma observational uncertainty on j_nu(lambda, z)",
        },
    },
    "s21_official_ebl": {
        "central": {
            "constant": "OFFICIAL_EBL_DATA",
            "unit": "nW m^-2 sr^-1",
            "description": "published EBL spectral intensity lambda*I_lambda -- validation only",
        },
        "sigma": {
            "constant": "OFFICIAL_EBL_ERROR_DATA",
            "unit": "nW m^-2 sr^-1",
            "description": "1-sigma uncertainty on the published lambda*I_lambda",
        },
    },
}


def extract_literal(source: str, constant: str) -> str:
    """Return the raw text of an ``r\"\"\"...\"\"\"`` module constant."""
    match = re.search(rf'^{constant} = r"""(.*?)"""', source, re.DOTALL | re.MULTILINE)
    if match is None:
        raise ValueError(f"{constant} not found in {LEGACY_SOURCE.name}")
    return match.group(1)


def parse_table(text: str, table_name: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Byte-for-byte reimplementation of the legacy ``read_s21_table_from_text``."""
    match = re.search(r"at z\s*=\s*\[([^\]]+)\]", text, flags=re.IGNORECASE)
    if match is None:
        raise ValueError(f"Could not parse the redshift grid from {table_name}.")

    redshift = np.array([float(item.strip()) for item in match.group(1).split(",")], dtype=float)

    rows = []
    for raw_line in StringIO(text):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        try:
            row = [float(item) for item in line.split()]
        except ValueError:
            # The legacy parser swallows unparseable lines rather than failing.
            continue
        rows.append(row)

    table = np.asarray(rows, dtype=float)
    expected_columns = 1 + redshift.size
    if table.ndim != 2 or table.shape[1] != expected_columns:
        raise ValueError(
            f"{table_name} has shape {table.shape}, but {expected_columns} columns were expected."
        )

    wavelength_um = table[:, 0]
    values = table[:, 1:]

    if np.any(np.diff(wavelength_um) <= 0.0):
        raise ValueError(f"Wavelength grid in {table_name} is not increasing.")
    if np.any(np.diff(redshift) <= 0.0):
        raise ValueError(f"Redshift grid in {table_name} is not increasing.")

    return wavelength_um, redshift, values


def array_digest(array: np.ndarray) -> str:
    """SHA-256 over the raw float64 bytes, for drift detection."""
    return hashlib.sha256(np.ascontiguousarray(array, dtype=np.float64).tobytes()).hexdigest()


def build(source: str, stem: str, spec: dict[str, dict[str, str]]) -> dict[str, object]:
    arrays: dict[str, np.ndarray] = {}
    meta: dict[str, object] = {
        "citation": CITATION,
        "extracted_from": LEGACY_SOURCE.name,
        "arrays": {},
    }

    grids: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for role, entry in spec.items():
        text = extract_literal(source, entry["constant"])
        wavelength, redshift, values = parse_table(text, entry["constant"])
        grids[role] = (wavelength, redshift)
        arrays[role] = values
        meta["arrays"][role] = {
            "constant": entry["constant"],
            "unit": entry["unit"],
            "description": entry["description"],
            "shape": list(values.shape),
            "sha256": array_digest(values),
            "source_text_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        }

    # Central and sigma must live on one grid, otherwise every downstream
    # uncertainty response would be silently misaligned.
    roles = list(grids)
    reference_wavelength, reference_redshift = grids[roles[0]]
    for role in roles[1:]:
        wavelength, redshift = grids[role]
        if not np.array_equal(wavelength, reference_wavelength):
            raise ValueError(f"{stem}: wavelength grids differ between {roles[0]} and {role}")
        if not np.array_equal(redshift, reference_redshift):
            raise ValueError(f"{stem}: redshift grids differ between {roles[0]} and {role}")

    arrays["wavelength_um"] = reference_wavelength
    arrays["redshift"] = reference_redshift
    meta["wavelength_um_sha256"] = array_digest(reference_wavelength)
    meta["redshift_sha256"] = array_digest(reference_redshift)
    meta["n_wavelength"] = int(reference_wavelength.size)
    meta["n_redshift"] = int(reference_redshift.size)

    return {"arrays": arrays, "meta": meta}


def verify_against_legacy(source: str) -> None:
    """Run the original parser on the original file and demand exact equality.

    ``legacy/`` imports matplotlib and builds 200k-point lookup tables at
    module scope, so the function is exec'd in isolation instead of importing
    the module.
    """
    namespace: dict[str, object] = {"np": np, "re": re, "StringIO": StringIO}
    body = re.search(
        r"^def read_s21_table_from_text\(.*?\n(?=^def |\Z)", source, re.DOTALL | re.MULTILINE
    )
    if body is None:
        raise ValueError("Could not locate read_s21_table_from_text in the legacy source.")
    exec(compile(body.group(0), "<legacy>", "exec"), namespace)
    legacy_parse = namespace["read_s21_table_from_text"]

    checked = 0
    for spec in TABLES.values():
        for entry in spec.values():
            text = extract_literal(source, entry["constant"])
            legacy_result = legacy_parse(text, entry["constant"])
            ours = parse_table(text, entry["constant"])
            for legacy_array, our_array, label in zip(
                legacy_result, ours, ("wavelength", "redshift", "values"), strict=True
            ):
                if not np.array_equal(legacy_array, our_array):
                    raise AssertionError(
                        f"{entry['constant']}: {label} differs from the legacy parser"
                    )
            checked += 1
    print(f"verified {checked}/4 tables bit-identical to the legacy parser")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--verify-against-legacy",
        action="store_true",
        help="cross-check the parser against read_s21_table_from_text and exit",
    )
    args = parser.parse_args(argv)

    if not LEGACY_SOURCE.exists():
        print(f"error: {LEGACY_SOURCE} not found", file=sys.stderr)
        return 1
    source = LEGACY_SOURCE.read_text(encoding="utf-8")

    if args.verify_against_legacy:
        verify_against_legacy(source)
        return 0

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, object] = {"citation": CITATION, "tables": {}}

    for stem, spec in TABLES.items():
        built = build(source, stem, spec)
        arrays = built["arrays"]
        meta = built["meta"]
        path = OUTPUT_DIR / f"{stem}.npz"
        np.savez_compressed(path, meta=json.dumps(meta, indent=2), **arrays)
        manifest["tables"][stem] = meta
        print(
            f"{path.relative_to(REPO_ROOT).as_posix():<38} "
            f"{path.stat().st_size / 1024:6.1f} KB  "
            f"{meta['n_wavelength']} x {meta['n_redshift']}"
        )

    manifest_path = OUTPUT_DIR / "manifest.json"
    # newline="\n" so regenerating on Windows does not write CRLF into a file
    # that .gitattributes then has to normalise straight back.
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"{manifest_path.relative_to(REPO_ROOT).as_posix()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
