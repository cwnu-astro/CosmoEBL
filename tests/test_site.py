"""What the website promises, against the package it documents.

Four promises can be checked mechanically. The Python on the pages runs as
printed, with nothing a reader has to guess. The pages do not tell anyone to
`pip install` a version that is not on PyPI. And the calculator the site runs
in the browser needs nothing beyond the engine files `site/scripts/prebuild.py`
puts in the wheel it serves, which is how the rest of the package, the copies
of the original research scripts included, stays off the site. The home
page's SED lab, which computes its model in JavaScript, agrees with agnpy.
"""

from __future__ import annotations

import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
DOCS = REPO_ROOT / "site" / "src" / "content" / "docs"
SCRIPTS = REPO_ROOT / "site" / "scripts"

# A fenced block may sit indented inside an MDX component (the tabs on the
# home page); the closing fence carries the same indent.
FENCE = re.compile(r"^(?P<indent>[ \t]*)```python[^\n]*\n(?P<body>.*?)^(?P=indent)```", re.M | re.S)

# Blocks that are correct as printed but too expensive to execute on every
# run, by a string they contain. The undefined-name check still covers them.
TOO_SLOW = {
    "OpacityEmulator.build(": "builds a science-grid emulator: minutes of exact chains",
}

# Pages whose examples are executed, top to bottom. The module pages now
# contain only the overview and roadmap; their Python examples were removed.
RUN_AS_PRINTED: tuple[str, ...] = ()

# Blocks that read the observational catalogues, which are not in git
# (data/README.md): they run where data/raw/ has the files and are skipped
# where it does not, as on CI. Nothing a later block uses is defined in them.
NEEDS_CATALOGUES = ("load_hubble_data(",)
CATALOGUES = (
    "Hz_data_32points.xlsx",
    "data_MM20.dat",
    "Pantheon+SH0ES.dat",
    "Pantheon+SH0ES_STAT+SYS.cov",
    "quasar_lusso2020_real.csv",
)
HAVE_CATALOGUES = all((REPO_ROOT / "data" / "raw" / name).is_file() for name in CATALOGUES)

# The aside the install pages carry until publication on PyPI, in each language.
NOT_ON_PYPI = ("Not on PyPI yet", "not yet available on PyPI", "尚未发布到 PyPI")
INSTALL_PAGES = (
    "install.mdx",
    "zh-cn/install.mdx",
)


def python_blocks(page: Path) -> list[str]:
    """The page's Python blocks in order, with any component indentation removed."""
    blocks = []
    for match in FENCE.finditer(page.read_text(encoding="utf-8")):
        indent = match.group("indent")
        lines = match.group("body").splitlines()
        blocks.append("\n".join(line.removeprefix(indent) for line in lines))
    return blocks


def pages_with_python() -> list[Path]:
    return sorted(page for page in DOCS.rglob("*.md*") if python_blocks(page))


def test_every_documented_python_page_is_found():
    found = {page.relative_to(DOCS).as_posix() for page in pages_with_python()}
    assert set(RUN_AS_PRINTED) <= found


@pytest.mark.skipif(importlib.util.find_spec("ruff") is None, reason="ruff is a dev dependency")
@pytest.mark.parametrize(
    "page", pages_with_python(), ids=lambda page: page.relative_to(DOCS).as_posix()
)
def test_examples_define_every_name_they_use(page: Path):
    # A page's blocks are one program: a later block may use what an earlier
    # one defined, as a reader going down the page would have it.
    code = "\n\n".join(python_blocks(page)) + "\n"
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "ruff",
            "check",
            "--no-cache",
            "--isolated",
            "--select",
            "F821",
            "--output-format",
            "concise",
            "--stdin-filename",
            f"{page.stem}.py",
            "-",
        ],
        input=code,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    assert result.returncode == 0, result.stdout


@pytest.mark.slow
@pytest.mark.parametrize("name", RUN_AS_PRINTED)
def test_examples_run_as_printed(name: str, tmp_path: Path):
    blocks = [
        block
        for block in python_blocks(DOCS / name)
        if not any(marker in block for marker in TOO_SLOW)
        and (HAVE_CATALOGUES or not any(marker in block for marker in NEEDS_CATALOGUES))
    ]
    environment = {key: value for key, value in os.environ.items() if key != "PYTHONPATH"}
    environment.update(
        MPLBACKEND="Agg", PYTHONIOENCODING="utf-8", PYTHONPATH=str(REPO_ROOT / "src")
    )
    result = subprocess.run(
        [sys.executable, "-c", "\n\n".join(blocks) + "\n"],
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    assert result.returncode == 0, result.stderr[-2000:]


def test_the_example_configuration_on_the_site_matches_the_repository(tmp_path: Path):
    """Three copies of configs/legacy_fit.yaml: the download and an appendix per language.

    Compared resolved, so comments and layout are free to differ and a value is
    not: the copies once gave log10_R another prior. One difference is meant.
    The site's window shows every parameter, which is what tip (1) on the Quick
    Start page starts from; the repository's shows the ten of the SED.
    """
    yaml = pytest.importorskip("yaml")
    from cosmoebl.legacy_compat import load_legacy_fit_config
    from cosmoebl.legacy_compat.parameters import parameter_names

    def resolved(path: Path) -> tuple[dict, list[str]]:
        settings = yaml.safe_load(load_legacy_fit_config(path).to_yaml())
        return settings, settings["visualization"].pop("parameters")

    expected, _ = resolved(REPO_ROOT / "configs" / "legacy_fit.yaml")
    download = REPO_ROOT / "site" / "public" / "downloads" / "tutorials" / "legacy_fit.yaml"
    copies = {"download": download.read_text(encoding="utf-8")}
    for page in ("tutorials.mdx", "zh-cn/tutorials.mdx"):
        text = (DOCS / page).read_text(encoding="utf-8")
        appendix = text[text.index("\\{#example-config\\}") :]
        copies[page] = "\n".join(re.findall(r"^```yaml\n(.*?)^```", appendix, re.S | re.M))
    for name, text in copies.items():
        path = tmp_path / f"{name.replace('/', '-')}.yaml"
        path.write_text(text, encoding="utf-8")
        settings, window = resolved(path)
        assert settings == expected, name
        assert tuple(window) == parameter_names(settings["model"]), name


def test_install_pages_say_whether_cosmoebl_is_on_pypi():
    # A final version number does not publish the package to PyPI. Until that
    # separate release step, both languages must retain source installation.
    for name in INSTALL_PAGES:
        text = (DOCS / name).read_text(encoding="utf-8")
        has_notice = any(marker in text for marker in NOT_ON_PYPI)
        assert has_notice, f"{name}: the package is not on PyPI; the page must say so"
        assert 'python -m pip install -e ".[all]"' in text


def test_the_build_time_curve_uses_the_calculator_settings():
    # The curve drawn before anything runs is computed by prebuild.py; the one
    # a visitor gets on pressing Run comes from the component's sliders and
    # fixed settings. The two must be the same calculation.
    source = (REPO_ROOT / "site" / "src" / "components" / "OpacityLab.astro").read_text(
        encoding="utf-8"
    )

    def object_literal(name: str) -> dict[str, object]:
        match = re.search(rf"const {name} = (\{{[^}}]*\}});", source)
        assert match is not None, f"{name} not found in OpacityLab.astro"
        as_json = re.sub(r"(\w+):", r'"\1":', match.group(1)).replace("'", '"')
        return json.loads(as_json)

    specification = importlib.util.spec_from_file_location("prebuild", SCRIPTS / "prebuild.py")
    assert specification is not None and specification.loader is not None
    prebuild = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(prebuild)

    assert {**object_literal("DEFAULTS"), **object_literal("FIXED")} == prebuild.DEFAULT_PARAMS

    # The S21 curves are precomputed for the redshifts the slider can take.
    slider = re.search(r'name="z" min="([\d.]+)" max="([\d.]+)" step="([\d.]+)"', source)
    assert slider is not None, "redshift slider not found in OpacityLab.astro"
    assert tuple(float(value) for value in slider.groups()) == prebuild.Z_SLIDER


def test_the_calculator_runs_on_the_engine_files_alone(tmp_path: Path):
    specification = importlib.util.spec_from_file_location("prebuild", SCRIPTS / "prebuild.py")
    assert specification is not None and specification.loader is not None
    prebuild = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(prebuild)

    for entry in prebuild.ENGINE:
        source, target = REPO_ROOT / "src" / entry, tmp_path / entry
        if entry.endswith("/"):
            shutil.copytree(source, target, ignore=shutil.ignore_patterns("__pycache__"))
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
    shutil.copy2(SCRIPTS / "opacity_lab.py", tmp_path / "opacity_lab.py")

    # The working directory comes first on sys.path, ahead of the development
    # install, and the check below makes sure every cosmoebl module that ran
    # was one of the copied files. Paths are compared resolved: a Windows
    # runner spells its temporary directory RUNNER~1.
    script = """
import json, os, sys
import opacity_lab
params = dict(t0=13.72, h0=69.1, q0=-0.471, z=0.5, accuracy="quick", sigma=True)
result = json.loads(opacity_lab.compute(json.dumps(params)))
# The page's usual call: the S21 curve comes precomputed, so it is skipped.
skipped = json.loads(opacity_lab.compute(json.dumps({**params, "reference": False})))
assert skipped["tau_reference"] is None and skipped["tau"] == result["tau"]
assert result["tau_reference"] == opacity_lab.s21_reference(0.5, "quick")[0].tolist()
real = lambda path: os.path.normcase(os.path.realpath(path))
root = real(sys.argv[1])
cosmoebl_files = {
    name: getattr(module, "__file__", "") or ""
    for name, module in list(sys.modules.items())
    if name.startswith("cosmoebl")
}
outside = [name for name, path in cosmoebl_files.items() if not real(path).startswith(root)]
report = {"points": len(result["tau"]), "sigma": result["sigma"] is not None, "outside": outside}
print(json.dumps(report))
"""
    environment = {key: value for key, value in os.environ.items() if key != "PYTHONPATH"}
    result = subprocess.run(
        [sys.executable, "-c", script, str(tmp_path)],
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    assert result.returncode == 0, result.stderr[-2000:]
    report = json.loads(result.stdout.strip().splitlines()[-1])
    assert report == {"points": 40, "sigma": True, "outside": []}


def _ssc_lab():
    specification = importlib.util.spec_from_file_location("ssc_lab", SCRIPTS / "ssc_lab.py")
    assert specification is not None and specification.loader is not None
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    return module


def _node_with_type_stripping() -> str | None:
    node = shutil.which("node")
    if node is None:
        return None
    version = subprocess.run([node, "--version"], capture_output=True, text=True).stdout
    major, minor = (int(part) for part in version.lstrip("v").split(".")[:2])
    return node if (major, minor) >= (22, 6) else None


@pytest.mark.skipif(importlib.util.find_spec("pandas") is None, reason="load_sed needs pandas")
def test_the_sed_lab_reads_the_example_as_load_sed_does():
    # ssc_lab.py parses the CSV with the standard library, because the site's
    # build installs no pandas. pandas' fast float parser is not correctly
    # rounded, so the two may differ in the last bit and nowhere else.
    from cosmoebl.likelihood.sed import load_sed

    lab = _ssc_lab()
    ours = lab.read_sed(lab.SED_FILE)
    theirs = load_sed(lab.SED_FILE, source_name="example", redshift=1.0)
    for name in ("energy_ev", "flux", "flux_error", "upper_limit_energy_ev", "upper_limit_flux"):
        assert ours[name].shape == getattr(theirs, name).shape, name
        assert np.allclose(ours[name], getattr(theirs, name), rtol=1e-15, atol=0), name


@pytest.mark.skipif(importlib.util.find_spec("pandas") is None, reason="preparation needs pandas")
def test_sed_lab_example_reproduces_the_supplied_raw_data(tmp_path):
    import pandas as pd

    from cosmoebl.pipeline import prepare_sed

    lab = _ssc_lab()
    raw = lab.SED_FILE.parent / "_5328214029_Sed.csv"
    result = prepare_sed(
        raw, source_name=lab.SOURCE["name"], output_directory=tmp_path, plots=False
    )
    assert result.raw_rows == 127
    assert result.detections == 69
    assert result.upper_limits == 4
    # Text columns must match exactly; floats are compared to 1e-12 because the
    # committed CSV's last frequency (1.4509999999999999e+26) is 1 ULP from
    # what prepare_sed writes on CI (1.451e+26, 2026-11-09) and identical with
    # pandas 3.0.5 locally: pandas releases differ there, not the rules.
    pd.testing.assert_frame_equal(
        pd.read_csv(result.fit_csv), pd.read_csv(lab.SED_FILE), check_exact=False, rtol=1e-12
    )


@pytest.mark.slow
@pytest.mark.skipif(importlib.util.find_spec("agnpy") is None, reason="needs the sed extra")
@pytest.mark.skipif(_node_with_type_stripping() is None, reason="needs Node 22.6 or later")
@pytest.mark.parametrize("model", ["PAge", "LCDM"])
def test_the_sed_lab_model_matches_agnpy(model):
    # The home page's lab computes synchrotron + SSC in JavaScript
    # (site/src/lib/ssc/engine.ts). Here it meets agnpy, through the package's
    # own intrinsic_sed and SedLikelihood, at the start values and at random
    # points across the slider ranges: the SED on the drawn grid and at the
    # detections, and the likelihood the page prints.
    from cosmoebl.cosmology import FlatLambdaCDM, PageCosmology
    from cosmoebl.likelihood.sed import SedLikelihood, load_sed
    from cosmoebl.sed import SscParameters, intrinsic_sed

    lab = _ssc_lab()
    data = lab.build(model)
    names = [p["name"] for p in data["parameters"]]
    rng = np.random.default_rng(20261009)
    points = [{p["name"]: p["init"] for p in data["parameters"]}]
    while len(points) < 12:
        point = {p["name"]: float(rng.uniform(p["lower"], p["upper"])) for p in data["parameters"]}
        if point["log10_gamma_min"] < point["log10_gamma_0"] < point["log10_gamma_max"]:
            points.append(point)

    result = subprocess.run(
        [_node_with_type_stripping(), "--experimental-strip-types", "--no-warnings", "ssc-eval.ts"],
        cwd=SCRIPTS,
        input=json.dumps({"data": data, "points": points}),
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    assert result.returncode == 0, result.stderr[-2000:]
    browser = json.loads(result.stdout)

    background = data["background"]
    cosmology = (
        PageCosmology(background["t0"], background["h0"], background["q0"])
        if model == "PAge"
        else FlatLambdaCDM(background["h0"], background["omega_m"])
    )
    redshift = data["source"]["redshift"]
    detections = data["detections"]
    sed = load_sed(lab.SED_FILE, source_name=data["source"]["name"], redshift=redshift)

    def precomputed(_cosmology, _redshift, _energy_tev):
        return np.array(detections["tau"]), np.array(detections["sigma_tau"])

    likelihood = SedLikelihood(sed, precomputed)
    grids = {"detections": detections["energy_ev"], "curve": data["curve"]["energy_ev"]}
    worst = 0.0
    for point, ours in zip(points, browser, strict=True):
        ssc = SscParameters(**{name: point[name] for name in names[:-1]})
        for key, energy in grids.items():
            theirs = intrinsic_sed(ssc, cosmology, redshift, np.array(energy))
            mine = np.array(ours[key])
            assert np.array_equal(mine == 0, theirs == 0), f"{key}: zeros differ at {point}"
            nonzero = theirs != 0
            worst = max(worst, float(np.max(np.abs(mine[nonzero] / theirs[nonzero] - 1))))
        reference = likelihood(cosmology, point)
        assert ours["likelihood"]["ok"] == reference.is_valid, point
        if not reference.is_valid:
            continue
        assert ours["likelihood"]["log_likelihood"] == pytest.approx(reference.value, rel=1e-8)
        assert ours["likelihood"]["chi_square"] == pytest.approx(reference.chi_square, rel=1e-8)
        metrics = ours["metrics"]
        n = len(sed.flux)
        assert metrics["reducedChiSquare"] == pytest.approx(
            reference.chi_square / (n - 10), rel=1e-8
        )
        assert metrics["bic"] == pytest.approx(10 * np.log(n) - 2 * reference.value, rel=1e-8)
        predicted = np.asarray(ours["detections"]) * np.exp(
            -(1 + point["delta_comp"]) * np.asarray(detections["tau"])
        )
        variance = np.maximum(
            sed.flux_error**2
            + (predicted * (1 + point["delta_comp"]) * np.asarray(detections["sigma_tau"])) ** 2,
            1e-60,
        )
        high = sed.energy_ev > 1e10
        expected = np.sum(((sed.flux - predicted) ** 2 / variance)[high])
        assert metrics["highEnergyChiSquare"] == pytest.approx(expected, rel=1e-8)
    # The port is held to one part in 10^8 of agnpy (the home page's footnote
    # credits agnpy for the Syn+SSC emission). Measured 2026-10-09: 3.4e-9
    # at worst over these twelve points (7.6e-9 over an earlier eight).
    assert worst < 1e-8, worst


def test_sed_lab_backgrounds_and_sliders_use_desktop_configuration(tmp_path, monkeypatch):
    import yaml

    from cosmoebl.cosmology import FlatLambdaCDM, PageCosmology

    lab = _ssc_lab()
    document = yaml.safe_load(lab.RUN_FILE.read_text(encoding="utf-8"))
    document["model"] = "LCDM"
    document["cosmology"]["LCDM"]["H0"]["init"] = 73.0
    document["cosmology"]["LCDM"]["Om0"]["init"] = 0.25
    document["parameters"]["log10_k"] = {"init": -6.0, "prior": [-10.0, -3.0]}
    document["prefit"]["enabled"] = False
    path = tmp_path / "lab.yaml"
    path.write_text(yaml.safe_dump(document))
    monkeypatch.setattr(lab, "RUN_FILE", path)
    calls = []

    def opacity(cosmology, redshift, energy, config):
        assert redshift == 2.05387
        assert config.source_name == "FL16Y J0018.5+2947"
        assert config.redshift == redshift
        calls.append((cosmology, config))
        return np.zeros_like(energy), np.zeros_like(energy)

    monkeypatch.setattr(lab, "opacity", opacity)
    bundle = lab.build_models()
    assert bundle["model"] == "LCDM"
    assert bundle["alternatives"][0]["model"] == "PAge"
    assert isinstance(calls[0][0], FlatLambdaCDM)
    assert isinstance(calls[1][0], PageCosmology)
    assert calls[0][0].h0 == 73.0
    assert calls[0][0].omega_m == 0.25
    for data in (bundle, *bundle["alternatives"]):
        assert data["source"] == {"name": "FL16Y J0018.5+2947", "redshift": 2.05387}
        k = next(p for p in data["parameters"] if p["name"] == "log10_k")
        assert k == {"name": "log10_k", "init": -6.0, "lower": -10.0, "upper": -3.0}
        assert data["nelder_mead"]["runs"] == 0
    for data, (cosmology, _) in zip((bundle, *bundle["alternatives"]), calls, strict=True):
        assert data["background"]["luminosity_distance_cm"] == pytest.approx(
            float(cosmology.luminosity_distance(2.05387)) * lab.MPC_CM
        )
    assert (
        bundle["background"]["luminosity_distance_cm"]
        != bundle["alternatives"][0]["background"]["luminosity_distance_cm"]
    )


@pytest.mark.skipif(_node_with_type_stripping() is None, reason="needs Node 22.6 or later")
def test_sed_lab_metric_boundaries(monkeypatch):
    lab = _ssc_lab()
    monkeypatch.setattr(
        lab, "opacity", lambda c, z, e, config: (np.zeros_like(e), np.zeros_like(e))
    )
    data = lab.build()
    point = {p["name"]: p["init"] for p in data["parameters"]}
    # The enormous residual exactly at 10 GeV must NOT enter the high-energy
    # diagnostic; the next detection must. Upper limits never enter a metric.
    data["detections"] = {
        "energy_ev": [1e9, 1e10, 1.01e10],
        "flux": [1e-12, 1e-6, 2e-12],
        "flux_error": [1e-13] * 3,
        "tau": [0.1] * 3,
        "sigma_tau": [0.2] * 3,
    }
    data["upper_limits"] = {"energy_ev": [1e11], "flux": [1e10]}

    def evaluate():
        result = subprocess.run(
            [
                _node_with_type_stripping(),
                "--experimental-strip-types",
                "--no-warnings",
                "ssc-eval.ts",
            ],
            cwd=SCRIPTS,
            input=json.dumps({"data": data, "points": [point]}),
            capture_output=True,
            text=True,
            check=True,
        )
        return json.loads(result.stdout)[0]

    result = evaluate()
    predicted = result["detections"][2] * np.exp(-0.1)
    expected = (2e-12 - predicted) ** 2 / (1e-26 + (predicted * 0.2) ** 2)
    assert result["metrics"]["highEnergyChiSquare"] == pytest.approx(expected)
    assert result["metrics"]["reducedChiSquare"] is None  # N_data <= N_parameters
    for values in data["detections"].values():
        values.pop()
    result = evaluate()
    assert result["metrics"]["highEnergyChiSquare"] is None  # displayed as N/A


def test_every_citation_gives_the_same_arxiv_number() -> None:
    """`PAPER` in `project.mjs` and the copies outside the site name one preprint."""
    project = (REPO_ROOT / "site" / "project.mjs").read_text(encoding="utf-8")
    match = re.search(r"^  arxiv: '(\d{4}\.\d{5})',$", project, re.M)
    assert match is not None
    for name in ("CITATION.cff", "README.md", "README.zh-CN.md", "pyproject.toml"):
        text = (REPO_ROOT / name).read_text(encoding="utf-8")
        assert set(re.findall(r"arxiv\.org/abs/(\d{4}\.\d{5})", text)) == {match[1]}, name
