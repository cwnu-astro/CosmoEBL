"""Build-time inputs for the online calculator (/demo/), the home page's SED lab
and the parameter tables of the Modules page.

Runs before ``astro build`` (see package.json) and writes three things, none of
which is committed. Two are static files the pages serve:

``public/wheels/``
    The wheel the browser installs into Pyodide, plus a ``manifest.json``
    naming it so the page never guesses a file name. It carries only the
    engine the calculator imports (``ENGINE``); the sampler, the SED model and
    ``legacy_compat``, with the copies of the original research scripts under
    it, are left out, because anything in this file is public the moment the
    site is.

``public/lab/``
    ``opacity_lab.py``, the calculation module the worker executes, copied
    from scripts/; ``default.json``, the curve for the default parameters
    computed with that very module, so the calculator shows a real result
    before the visitor has downloaded anything; ``reference.json``, the
    S21-cosmology curve for every position of the redshift slider, so a run in
    the browser computes only the visitor's own curve; and ``ssc.json``, what
    the SED lab cannot compute in the browser (scripts/ssc_lab.py).

The third is read at build time and not served:

``src/generated/parameters.json``
    The fitted parameters with their units, prior intervals and start values,
    and the sampler presets (``build_parameters``).
"""

from __future__ import annotations

import base64
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
from datetime import UTC, datetime
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent
SITE = SCRIPTS.parent
REPO = SITE.parent
WHEELS = SITE / "public" / "wheels"
LAB = SITE / "public" / "lab"
GENERATED = SITE / "src" / "generated"

# What opacity_lab.py needs from the package, as paths inside the wheel. The
# engine imports nothing outside these (the dependency rule in CLAUDE.md), and
# tests/test_site.py runs the calculator module against exactly these files,
# so an engine module that starts importing anything else fails there. Of the
# data only the S21 tables go in: the catalogues are 10 MB the browser would
# download and never read.
ENGINE = (
    "cosmoebl/__init__.py",
    "cosmoebl/constants.py",
    "cosmoebl/py.typed",
    "cosmoebl/cosmology/",
    "cosmoebl/ebl/",
    "cosmoebl/io/",
    "cosmoebl/data/__init__.py",
    "cosmoebl/data/s21/",
)

# What the calculator shows on first paint: the slider start positions and the
# settings it holds fixed, kept in step with DEFAULTS and FIXED in
# src/components/OpacityLab.astro so the build-time curve is the one the
# browser recomputes for the same settings.
DEFAULT_PARAMS = {
    "t0": 13.72,
    "h0": 69.1,
    "q0": -0.471,
    "z": 1.0,
    "accuracy": "quick",
    "sigma": True,
}
# min, max and step of the redshift slider in the same component.
Z_SLIDER = (0.05, 2.0, 0.05)


def git_commit() -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=REPO, text=True
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def engine_only(source: Path, target: Path) -> list[str]:
    """Copy the wheel at ``source`` to ``target`` keeping only ``ENGINE``.

    Entries keep their order and timestamps, and ``RECORD`` is rewritten to
    list exactly what remains, so the result is still a valid wheel for
    micropip. Returns the top-level package entries that were kept.
    """
    kept: set[str] = set()
    record_lines: list[str] = []
    with zipfile.ZipFile(source) as zin, zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as zout:
        record_name = next(n for n in zin.namelist() if n.endswith(".dist-info/RECORD"))
        for info in zin.infolist():
            name = info.filename
            in_engine = name.startswith(ENGINE)
            if not (in_engine or ".dist-info/" in name) or name == record_name:
                continue
            data = zin.read(info)
            zout.writestr(info, data)
            digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()
            record_lines.append(f"{name},sha256={digest},{len(data)}")
            if in_engine:
                kept.add(name.split("/")[1])
        record_lines.append(f"{record_name},,")
        zout.writestr(zin.getinfo(record_name), "\n".join(record_lines) + "\n")
    return sorted(kept)


def build_wheel() -> dict[str, object]:
    if WHEELS.exists():
        shutil.rmtree(WHEELS)
    WHEELS.mkdir(parents=True)
    with tempfile.TemporaryDirectory() as tmp:
        # --no-isolation: hatchling is part of the docs extra, so the build
        # needs no network and no temporary environment (whose pip output is
        # not even UTF-8 on a Chinese Windows console).
        subprocess.check_call(
            [
                sys.executable,
                "-m",
                "build",
                "--wheel",
                "--no-isolation",
                "--outdir",
                tmp,
                str(REPO),
            ],
        )
        wheels = sorted(Path(tmp).glob("cosmoebl-*.whl"))
        if len(wheels) != 1:
            names = [w.name for w in wheels]
            raise SystemExit(f"prebuild: expected one wheel, found {names}")
        wheel = WHEELS / wheels[0].name
        contents = engine_only(wheels[0], wheel)
    manifest = {
        "wheel": wheel.name,
        "version": wheel.name.split("-")[1],
        "contents": contents,
        "size_bytes": wheel.stat().st_size,
        "git_commit": git_commit(),
        "built_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    (WHEELS / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"prebuild: {wheel.name} ({manifest['size_bytes']} bytes)")
    return manifest


def build_lab(manifest: dict[str, object]) -> None:
    if LAB.exists():
        shutil.rmtree(LAB)
    LAB.mkdir(parents=True)
    shutil.copy(SCRIPTS / "opacity_lab.py", LAB / "opacity_lab.py")

    sys.path.insert(0, str(SCRIPTS))
    import opacity_lab  # deferred: the wheel build must not need cosmoebl importable

    result = json.loads(opacity_lab.compute(json.dumps(DEFAULT_PARAMS)))
    result.update(
        {
            "params": DEFAULT_PARAMS,
            "precomputed": True,
            "cosmoebl": manifest["version"],
            "git_commit": manifest["git_commit"],
            "built_at": manifest["built_at"],
        }
    )
    (LAB / "default.json").write_text(json.dumps(result), encoding="utf-8")
    print(
        f"prebuild: default curve z={DEFAULT_PARAMS['z']} {DEFAULT_PARAMS['accuracy']} "
        f"in {result['seconds_user']:.1f} s"
    )

    # The S21 curve for every position of the redshift slider, so a run in the
    # browser computes only the visitor's own curve. Each is the call the
    # browser would otherwise make, one redshift and one grid at a time, so the
    # dashed curve is exactly the one a run there would draw.
    low, high, step = Z_SLIDER
    positions = [round(low + k * step, 2) for k in range(round((high - low) / step) + 1)]
    started = time.perf_counter()
    curves = {
        f"{z:.2f}": opacity_lab.s21_reference(z, str(DEFAULT_PARAMS["accuracy"]))[0].tolist()
        for z in positions
    }
    reference = {
        "accuracy": DEFAULT_PARAMS["accuracy"],
        "energy_tev": opacity_lab.ENERGY.tolist(),
        "tau": curves,
        "cosmoebl": manifest["version"],
        "git_commit": manifest["git_commit"],
    }
    (LAB / "reference.json").write_text(json.dumps(reference), encoding="utf-8")
    print(
        f"prebuild: S21 reference curves for {len(positions)} redshifts "
        f"in {time.perf_counter() - started:.1f} s"
    )

    import ssc_lab

    lab = ssc_lab.build_models()
    lab.update({"cosmoebl": manifest["version"], "git_commit": manifest["git_commit"]})
    (LAB / "ssc.json").write_text(json.dumps(lab), encoding="utf-8")
    print(
        f"prebuild: SED lab data, tau on the {lab['accuracy']} grid in {lab['seconds_opacity']:.1f} s"
    )


def build_parameters() -> None:
    """The fitted parameters and the sampler presets, for the Modules page and the manual.

    Names, units, prior intervals and start values are read from the
    configuration ``cosmoebl legacy-fit`` runs with (the packaged
    ``priors_legacy.yaml`` through ``cosmoebl.legacy_compat``), the same source tools/build_manual.py
    reads, so an edited prior cannot leave a stale number on the site. The
    symbols and the prose for each parameter live in
    src/components/ParameterTable.astro, which fails the build if the two sets
    of names stop matching. Only the configuration is imported: no agnpy, emcee
    or pandas, which the site's build does not install.
    """
    from cosmoebl.legacy_compat import (
        LEGACY_PARAMETER_NAMES,
        PROFILE_PRESETS,
        load_legacy_fit_config,
    )

    priors = load_legacy_fit_config().resolved_priors
    data = {
        "parameters": [
            {
                "name": name,
                "section": priors[name].section,
                "unit": priors[name].unit,
                "lower": priors[name].lower,
                "upper": priors[name].upper,
                "initial": priors[name].initial,
            }
            for name in LEGACY_PARAMETER_NAMES
        ],
        "profiles": {
            profile: {key: preset[key] for key in ("walkers", "burn_in", "steps", "thin")}
            for profile, preset in PROFILE_PRESETS.items()
        },
    }
    GENERATED.mkdir(parents=True, exist_ok=True)
    (GENERATED / "parameters.json").write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    print(f"prebuild: {len(data['parameters'])} fitted parameters from the legacy-fit configuration")


def main() -> int:
    manifest = build_wheel()
    build_lab(manifest)
    build_parameters()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
