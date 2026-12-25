"""The data-quality report: it counts what the SED file says and grades nothing.

Pinned against the one example source, because its numbers are the ones that
matter for the delta_comp discussion -- how many catalogues supply the gamma-ray
points, how significant the highest-energy detection is, whether the epochs are
real or placeholders.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("pandas")

from cosmoebl.likelihood import SedQuality, load_sed

REPO_ROOT = Path(__file__).resolve().parent.parent
SED_CSV = REPO_ROOT / "legacy" / "example_sed" / "FL16Y J0159.5+1046_fit_data.csv"


@pytest.fixture(scope="module")
def data():
    if not SED_CSV.exists():
        pytest.skip("example SED not available")
    return load_sed(SED_CSV, source_name="FL16Y J0159.5+1046", redshift=1.6772)


def test_the_report_agrees_with_the_loader(data):
    quality = data.quality
    assert isinstance(quality, SedQuality)
    assert quality.n_rows == 78
    assert quality.n_detections == data.n_points == 74
    assert quality.n_upper_limits == data.upper_limit_energy_ev.size == 4
    assert quality.n_dropped_invalid == 0
    assert sum(quality.detections_per_catalogue.values()) == 74
    assert sum(quality.upper_limits_per_catalogue.values()) == 4
    np.testing.assert_allclose(quality.significance, data.flux / data.flux_error, rtol=1e-12)


def test_the_gamma_ray_points_come_from_three_fermi_catalogues(data):
    """The file carries three Fermi-LAT catalogues, interleaved."""
    quality = data.quality
    assert quality.gamma_ray_catalogues == ("2BIGB", "CGH", "FL16Y")
    assert len(quality.gamma_ray_detections) == 16

    by_energy = {
        round(energy / 1e9): (cat, sig) for energy, cat, sig in quality.gamma_ray_detections
    }
    # The highest-energy detection has the most leverage on delta_comp.
    catalogue, significance = by_energy[600]
    assert catalogue == "FL16Y"
    assert 1.40 < significance < 1.45
    # Two catalogues quote nearly the same flux at 100 and 150 GeV with errors
    # that differ by a factor of four; both facts must be visible.
    assert by_energy[100][0] == "2BIGB" and by_energy[100][1] < 2.0
    assert by_energy[150][0] == "CGH" and by_energy[150][1] > 8.0


def test_low_significance_detections_are_counted(data):
    quality = data.quality
    assert quality.n_detections_below_2_sigma >= 2  # 100 GeV and 600 GeV
    assert quality.n_detections_below_3_sigma >= quality.n_detections_below_2_sigma
    assert quality.least_significant_detection is not None
    _, least = quality.least_significant_detection
    assert least <= 1.45


def test_the_epoch_columns_are_reported_as_found(data):
    quality = data.quality
    # `year` spans two decades; MJD_start is a single placeholder on most rows.
    assert quality.year_range == (2006, 2026)
    assert quality.n_distinct_years == 12
    assert quality.mjd_distinct == 6
    assert quality.mjd_modal_value == 55000.0
    assert quality.mjd_modal_fraction > 0.5
    assert quality.n_rows_averaged >= 1


def test_flag_consistency_on_the_example_file(data):
    """Every upper limit here has err = 0 and the flag, so the two loaders agree."""
    quality = data.quality
    assert quality.n_flagged_upper_with_positive_error == 0
    assert quality.n_unflagged_without_positive_error == 0


def test_the_report_serialises_and_summarises(data):
    record = data.quality.to_dict()
    json.dumps(record)  # must be JSON-clean for the provenance file
    assert record["gamma_ray_detections"][0].keys() == {"energy_ev", "catalogue", "significance"}
    text = data.quality.summary()
    assert "3 catalogue(s)" in text
    assert "MJD_start" in text
    assert "2006-2026" in text


def test_a_minimal_file_still_gets_a_report(tmp_path):
    path = tmp_path / "min.csv"
    path.write_text(
        "freq.,flux,err_flux\n1e9,1e-13,1e-14\n1e10,2e-13,2e-14\n1e24,3e-13,0\n",
        encoding="utf-8",
    )
    data = load_sed(path, source_name="min", redshift=0.5)
    quality = data.quality
    assert quality.n_detections == 2 and quality.n_upper_limits == 1
    assert quality.detections_per_catalogue == {"(unlabelled)": 2}
    assert quality.year_range is None and quality.mjd_distinct is None
    assert quality.gamma_ray_catalogues == ()
    # The unflagged err = 0 row is exactly the case the original loader and
    # this one agree on (both call it an upper limit); it is still counted.
    assert quality.n_unflagged_without_positive_error == 1
    quality.summary()


def test_a_flagged_upper_limit_with_an_error_is_counted(tmp_path):
    """The row the two loaders disagree on: flagged, but with a positive error."""
    path = tmp_path / "flag.csv"
    path.write_text(
        "freq.,flux,err_flux,is_upper\n1e9,1e-13,1e-14,False\n1e24,3e-13,1e-13,True\n",
        encoding="utf-8",
    )
    data = load_sed(path, source_name="flag", redshift=0.5)
    assert data.n_points == 1
    assert data.quality.n_flagged_upper_with_positive_error == 1
    assert "original loader would have fitted" in data.quality.summary()
