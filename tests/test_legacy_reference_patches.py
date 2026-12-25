"""The driver in the tree is what `tools/patch_reference_driver.py` produces.

Everything CosmoEBL adds to the author's script is in that tool, so a newer
copy of the script can be dropped in and patched again rather than edited from
memory. That is only true while the two agree, so: the tool reproduces the
driver byte for byte from `legacy/`, and the driver still contains every change
the tool makes.

`tests/test_legacy_config_reaches_driver.py` is the other half of this. It
proves the patches *work*; these prove they are reproducible.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

from cosmoebl.legacy_compat.runner import _reference_directory

REPO_ROOT = Path(__file__).resolve().parent.parent
TOOL = REPO_ROOT / "tools" / "patch_reference_driver.py"
DRIVER = _reference_directory() / "PAge_SED_EBL_visualization_on.py"
ORIGINAL = REPO_ROOT / "legacy" / "PAge_SED_EBL_visualization_on.py"
CORE = "s21_page_tau_exact_core.py"


@pytest.fixture(scope="module")
def patcher():
    specification = importlib.util.spec_from_file_location("patch_reference_driver", TOOL)
    module = importlib.util.module_from_spec(specification)
    assert specification.loader is not None
    sys.modules["patch_reference_driver"] = module
    specification.loader.exec_module(module)
    return module


def test_the_tool_reports_the_driver_as_fully_patched(patcher):
    assert patcher.main(["--check", str(DRIVER)]) == 0


def test_patching_again_changes_nothing(patcher, tmp_path):
    copy = tmp_path / DRIVER.name
    copy.write_text(DRIVER.read_text(encoding="utf-8"), encoding="utf-8", newline="")
    before = copy.read_bytes()
    assert patcher.main([str(copy)]) == 0
    assert copy.read_bytes() == before


@pytest.mark.regression
def test_the_tool_rebuilds_the_driver_from_the_untouched_script(patcher, tmp_path):
    """From `legacy/`, one sherpa-import fix aside, to exactly what is shipped.

    This is the claim that makes the copy maintainable: it is the author's
    script plus a listed set of changes, not a file that has drifted.
    """
    if not ORIGINAL.exists():
        pytest.skip(f"the untouched script is not present: {ORIGINAL}")

    text = ORIGINAL.read_text(encoding="utf-8")
    # The author's own change, made before this tool existed: sherpa's Data1D
    # is imported and never used, and installing sherpa on Windows is not
    # possible. Everything after this line is what the tool does.
    text = text.replace("    from sherpa.data import Data1D\n", "")
    text = text.replace(
        'raise ImportError("This joint script requires agnpy and sherpa for the SSC SED part.")',
        'raise ImportError("This joint script requires agnpy for the SSC SED part.")',
    )
    # And the three initialisation changes the author sent, which are his, not
    # ours; they are already in the shipped copy and this test is not their
    # regression check.
    if "_sample_joint" not in text:
        pytest.skip("the untouched script predates the author's initialisation changes")

    rebuilt = tmp_path / DRIVER.name
    rebuilt.write_text(patcher.apply_patches(text), encoding="utf-8", newline="\n")
    assert rebuilt.read_text(encoding="utf-8") == DRIVER.read_text(encoding="utf-8")


def test_the_exact_core_is_untouched():
    """`s21_page_tau_exact_core.py` is byte-identical to `legacy/`.

    No patch touches it, and the packaged copy has to stay that way: it is the
    numerical core both engines are compared against.
    """
    original = REPO_ROOT / "legacy" / CORE
    packaged = _reference_directory() / CORE
    if not original.exists():
        pytest.skip(f"the untouched core is not present: {original}")
    assert packaged.read_bytes() == original.read_bytes()


def test_the_edits_reverse_and_reapply_to_the_same_file(patcher):
    """Undo every edit, redo them, and land on the shipped file exactly.

    The rebuild test above can only run against a `legacy/` copy that already
    has the author's initialisation changes. This one needs nothing outside the
    tree: it checks each (anchor, replacement) pair maps both ways, which is
    what would break first if an anchor were edited without its replacement.
    """
    text = DRIVER.read_text(encoding="utf-8")

    stripped = text
    for anchor, replacement, _ in reversed(patcher.EDITS):
        stripped = stripped.replace(replacement, anchor)
    assert patcher.MARKER not in stripped, "reversing the edits left the override loader behind"
    assert "EXACT_EBL_ENGINE" not in stripped, "reversing the edits left the engine switch behind"
    assert "GUI_NM_XATOL" not in stripped, "reversing the edits left the tolerances behind"

    assert patcher.apply_patches(stripped) == text


def test_every_anchor_still_matches_the_expected_number_of_times(patcher):
    """A newer driver that moved an anchor has to fail here, not silently.

    Applying the tool to an already-patched file would not exercise the
    anchors, so this counts them against the shipped copy's *pre-patch* text,
    reconstructed by reversing each edit.
    """
    text = DRIVER.read_text(encoding="utf-8")
    for anchor, replacement, expected in reversed(patcher.EDITS):
        # Substitutions replace the anchor; insertions keep it inside the
        # replacement. Either way the post-patch text must contain the
        # replacement exactly `expected` times at its own stage. Later GUI
        # patches can replace earlier GUI additions, so undo them in reverse.
        assert text.count(replacement) == expected, (
            f"the driver no longer contains this patch {expected} time(s):\n{replacement[:200]}"
        )
        text = text.replace(replacement, anchor)
