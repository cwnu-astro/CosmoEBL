"""The user manual, against the software it documents.

`docs/manual.zh.md` is prose, so most of it cannot be checked mechanically.
Three things can, and they are the three that go stale first: the generated
parameter table, the command-line flags it tells people to type, and the names
of the configuration sections it lists.

`tools/build_manual.py` renders the .docx from the same Markdown.
"""

from __future__ import annotations

import argparse
import importlib.util
import re
import sys
from pathlib import Path

import pytest

pytest.importorskip("yaml")

REPO_ROOT = Path(__file__).resolve().parent.parent
MANUAL = REPO_ROOT / "docs" / "manual.zh.md"
TOOL = REPO_ROOT / "tools" / "build_manual.py"


@pytest.fixture(scope="module")
def builder():
    specification = importlib.util.spec_from_file_location("build_manual", TOOL)
    module = importlib.util.module_from_spec(specification)
    assert specification.loader is not None
    sys.modules["build_manual"] = module
    specification.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def manual_text() -> str:
    return MANUAL.read_text(encoding="utf-8")


def test_the_parameter_table_matches_the_configuration(builder, capsys):
    """A prior edited in configs/ has to reach the manual, not just the code."""
    assert builder.main(["--check"]) == 0, capsys.readouterr().out


def test_every_flag_the_manual_names_exists(manual_text):
    """A flag that was renamed leaves a command in the manual that fails."""
    from cosmoebl.pipeline.cli import build_parser

    real: set[str] = set()

    def collect(parser) -> None:
        for action in parser._actions:
            real.update(option for option in action.option_strings if option.startswith("--"))
            # Only a subparsers action maps a command name to another parser;
            # a plain --profile has a list of choices, not parsers.
            if isinstance(action, argparse._SubParsersAction):
                for subparser in action.choices.values():
                    collect(subparser)

    collect(build_parser())

    named = set(re.findall(r"`(--[a-z][a-z-]*)", manual_text))
    named |= set(re.findall(r"(?<![`\w-])(--[a-z][a-z-]*)", manual_text))
    unknown = sorted(named - real)
    assert not unknown, f"the manual names flags that do not exist: {unknown}"


def test_every_configuration_section_the_manual_lists_exists(manual_text):
    """Section 3.2 is a table of the YAML's top-level keys."""
    from cosmoebl.legacy_compat.config import _SECTIONS

    table = manual_text[manual_text.index("### 3.2") : manual_text.index("### 3.3")]
    listed = re.findall(r"^\| `([a-z_]+)` \|", table, flags=re.MULTILINE)
    assert listed, "section 3.2 no longer lists the configuration sections"
    assert set(listed) == set(_SECTIONS), (
        f"section 3.2 and the configuration disagree: "
        f"only in the manual {sorted(set(listed) - set(_SECTIONS))}, "
        f"only in the code {sorted(set(_SECTIONS) - set(listed))}"
    )


def test_the_built_document_is_committed():
    """The .docx is what the author edits; the Markdown alone is not delivery."""
    built = REPO_ROOT / "docs" / "CosmoEBL 使用说明书.docx"
    assert built.exists(), f"run tools/build_manual.py to produce {built.name}"
    assert built.stat().st_size > 10_000
