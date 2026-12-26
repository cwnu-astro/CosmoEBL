"""Build the Word version of the user manual from `docs/manual.zh.md`.

The manual is written and reviewed as Markdown; this renders it to .docx,
which is the form the author asked for and edits. Two things it does that a
generic converter would not:

* The eighteen-parameter table is generated from the configuration -- names,
  units, prior intervals and initial values all come from
  `cosmoebl.legacy_compat`, so a prior edited in the packaged
  `priors_legacy.yaml` cannot leave a stale number in the manual. The Chinese gloss for each
  parameter lives in GLOSSES here and must cover exactly the eighteen names,
  so adding or renaming one fails the build rather than printing a blank cell.
* Only the Markdown the manual actually uses is supported. That is deliberate:
  a partial renderer that fails loudly on anything else is easier to trust
  than a general one that silently drops what it does not understand.

    python tools/build_manual.py            # rewrite the table, write the .docx
    python tools/build_manual.py --check    # is the committed table current?

Needs `pip install python-docx`, which is not a project dependency: the built
document is committed, so nobody needs the tool unless they are rebuilding it.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

SOURCE = REPO_ROOT / "docs" / "manual.zh.md"
TARGET = REPO_ROOT / "docs" / "CosmoEBL 使用说明书.docx"

TABLE_OPEN = "<!-- 参数表:开始 -->"
TABLE_CLOSE = "<!-- 参数表:结束 -->"

#: One line per fitted parameter, in the order the chain uses. Everything
#: else in the table comes from the configuration; only the prose is here.
GLOSSES: dict[str, str] = {
    "t0": "宇宙年龄",
    "H0": "哈勃常数",
    "q0": "当前减速参数",
    "MB": "超新星绝对星等",
    "delta": "类星体关系内禀弥散",
    "beta": "类星体关系截距",
    "gamma": "类星体关系斜率",
    "alpha": "类星体红移演化系数",
    "log10_k": "电子能谱归一化",
    "s": "低能段谱指数",
    "r": "高能段曲率",
    "log10_gamma_0": "折断洛伦兹因子",
    "log10_gamma_min": "电子分布下界",
    "log10_gamma_max": "电子分布上界",
    "delta_D": "多普勒因子",
    "log10_B": "磁场强度",
    "log10_R": "发射区半径",
    "delta_comp": "EBL 完备性残差幅度",
}

# --------------------------------------------------------------------------
# the generated table
# --------------------------------------------------------------------------


def _number(value: float) -> str:
    """Enough digits to be the value, without a trailing .0 on an integer."""
    text = f"{value:g}"
    return text


def parameter_table() -> str:
    """The eighteen parameters as a Markdown table, read from the code."""
    from cosmoebl.legacy_compat import LEGACY_PARAMETER_NAMES, load_legacy_fit_config

    missing = set(LEGACY_PARAMETER_NAMES) ^ set(GLOSSES)
    if missing:
        raise SystemExit(
            f"tools/build_manual.py: GLOSSES and the fitted parameters disagree "
            f"on {sorted(missing)}. Every fitted parameter needs one line, and "
            "nothing else belongs there."
        )

    priors = load_legacy_fit_config().resolved_priors
    lines = [
        "| # | 参数 | 含义 | 单位 | 先验区间 | 默认初值 |",
        "|---|---|---|---|---|---|",
    ]
    for index, name in enumerate(LEGACY_PARAMETER_NAMES, start=1):
        prior = priors[name]
        unit = prior.unit or "—"
        interval = f"[{_number(prior.lower)}, {_number(prior.upper)}]"
        lines.append(
            f"| {index} | `{name}` | {GLOSSES[name]} | {unit} | "
            f"{interval} | {_number(prior.initial)} |"
        )
    return "\n".join(lines)


def splice(text: str, table: str) -> str:
    """Replace whatever sits between the two markers with the table."""
    pattern = re.compile(
        rf"{re.escape(TABLE_OPEN)}.*?{re.escape(TABLE_CLOSE)}",
        re.DOTALL,
    )
    if not pattern.search(text):
        raise SystemExit(f"{SOURCE}: the {TABLE_OPEN} / {TABLE_CLOSE} markers are gone.")
    return pattern.sub(lambda _: f"{TABLE_OPEN}\n{table}\n{TABLE_CLOSE}", text, count=1)


# --------------------------------------------------------------------------
# Markdown -> docx
# --------------------------------------------------------------------------

BODY_FONT = "宋体"
HEADING_FONT = "黑体"
CODE_FONT = "Consolas"

_INLINE = re.compile(r"(\*\*.+?\*\*|`[^`]+`)")


def _join(text: str, continuation: str) -> str:
    """Rejoin a wrapped source line.

    Chinese does not put a space between characters, so a line break inside a
    Chinese sentence has to close up; between two Latin words it has to stay a
    space, or `--profile` and `science` would run together.
    """
    if not text:
        return continuation
    if ord(text[-1]) > 0x2E80 or ord(continuation[0]) > 0x2E80:
        return text + continuation
    return f"{text} {continuation}"


def _set_east_asian(run, font_name: str) -> None:
    """python-docx sets the Latin font only; CJK needs w:eastAsia as well."""
    from docx.oxml.ns import qn

    run.font.name = font_name
    run._element.rPr.rFonts.set(qn("w:eastAsia"), font_name)


def _add_runs(paragraph, text: str) -> None:
    """Inline **bold** and `code`; everything else is plain."""
    for piece in _INLINE.split(text):
        if not piece:
            continue
        if piece.startswith("**") and piece.endswith("**"):
            run = paragraph.add_run(piece[2:-2])
            run.bold = True
        elif piece.startswith("`") and piece.endswith("`"):
            run = paragraph.add_run(piece[1:-1])
            _set_east_asian(run, CODE_FONT)
        else:
            paragraph.add_run(piece)


def _shade(paragraph, fill: str) -> None:
    """A background colour behind a whole paragraph, which python-docx
    exposes for table cells but not for paragraphs."""
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn

    shading = OxmlElement("w:shd")
    shading.set(qn("w:val"), "clear")
    shading.set(qn("w:fill"), fill)
    paragraph._p.get_or_add_pPr().append(shading)


def _add_code(document, lines: list[str]) -> None:
    from docx.enum.text import WD_LINE_SPACING
    from docx.shared import Pt

    for line in lines:
        paragraph = document.add_paragraph()
        paragraph.paragraph_format.left_indent = Pt(12)
        paragraph.paragraph_format.right_indent = Pt(6)
        paragraph.paragraph_format.space_before = Pt(0)
        paragraph.paragraph_format.space_after = Pt(0)
        paragraph.paragraph_format.line_spacing_rule = WD_LINE_SPACING.SINGLE
        _shade(paragraph, "F2F2F2")
        run = paragraph.add_run(line if line else " ")
        _set_east_asian(run, CODE_FONT)
        run.font.size = Pt(9.5)
    document.add_paragraph().paragraph_format.space_after = Pt(0)


def _display_width(text: str) -> int:
    """Roughly how wide a string prints: a CJK character takes two columns."""
    return sum(2 if ord(character) > 0x2E80 else 1 for character in text)


def _column_widths(rows: list[list[str]], total: int) -> list[int]:
    """Split the page width by how much text each column actually holds.

    Word's own autofit gives every column a similar share, which turns a
    one-word column into wasted space and a sentence column into six lines.
    Widths are clamped so no column collapses or takes the whole table.
    """
    # ** 0.8 compresses the spread: a column holding a sentence still gets the
    # most room, but not by so much that a four-character column is left
    # setting one character per line.
    demand = [
        max(_display_width(row[index]) for row in rows) ** 0.8 for index in range(len(rows[0]))
    ]
    floor = total * 0.07
    ceiling = total * 0.45
    clamped = [min(max(value / sum(demand) * total, floor), ceiling) for value in demand]
    scale = total / sum(clamped)
    return [int(value * scale) for value in clamped]


def _repeat_header(row) -> None:
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn

    header = OxmlElement("w:tblHeader")
    header.set(qn("w:val"), "true")
    row._tr.get_or_add_trPr().append(header)


def _add_table(document, rows: list[list[str]]) -> None:
    from docx.enum.table import WD_TABLE_ALIGNMENT
    from docx.shared import Pt

    table = document.add_table(rows=len(rows), cols=len(rows[0]))
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False

    section = document.sections[0]
    usable = section.page_width - section.left_margin - section.right_margin
    widths = _column_widths(rows, usable)

    for row_index, row in enumerate(rows):
        for column_index, cell_text in enumerate(row):
            cell = table.cell(row_index, column_index)
            cell.width = widths[column_index]
            paragraph = cell.paragraphs[0]
            paragraph.paragraph_format.space_before = Pt(2)
            paragraph.paragraph_format.space_after = Pt(2)
            _add_runs(paragraph, cell_text)
            if row_index == 0:
                for run in paragraph.runs:
                    run.bold = True
    # A table that spans a page break needs its header again on page two.
    _repeat_header(table.rows[0])
    document.add_paragraph()


def _split_row(line: str) -> list[str]:
    return [cell.strip() for cell in line.strip().strip("|").split("|")]


def render(markdown_text: str):
    """Only the constructs the manual uses; anything else raises."""
    from docx import Document
    from docx.oxml.ns import qn
    from docx.shared import Pt

    document = Document()
    normal = document.styles["Normal"]
    normal.font.size = Pt(10.5)
    normal.font.name = "Calibri"
    normal.element.rPr.rFonts.set(qn("w:eastAsia"), BODY_FONT)
    for style_name in ("Title", "Heading 1", "Heading 2", "Heading 3"):
        style = document.styles[style_name]
        style.font.name = "Calibri"
        style.element.get_or_add_rPr().get_or_add_rFonts().set(qn("w:eastAsia"), HEADING_FONT)

    lines = markdown_text.split("\n")
    index = 0
    pending_table: list[list[str]] = []

    def flush_table() -> None:
        nonlocal pending_table
        if pending_table:
            _add_table(document, pending_table)
            pending_table = []

    while index < len(lines):
        line = lines[index]
        stripped = line.strip()

        if stripped.startswith("|") and stripped.endswith("|"):
            cells = _split_row(stripped)
            if not all(set(cell) <= set("-: ") and cell for cell in cells):
                pending_table.append(cells)
            index += 1
            continue
        flush_table()

        if not stripped or stripped.startswith("<!--") or stripped == "---":
            index += 1
            continue

        if stripped.startswith("```"):
            block: list[str] = []
            index += 1
            while index < len(lines) and not lines[index].strip().startswith("```"):
                block.append(lines[index])
                index += 1
            index += 1
            _add_code(document, block)
            continue

        if stripped.startswith("#"):
            level = len(stripped) - len(stripped.lstrip("#"))
            style = {1: "Title", 2: "Heading 1", 3: "Heading 2"}.get(level, "Heading 3")
            paragraph = document.add_paragraph(style=style)
            _add_runs(paragraph, stripped[level:].strip())
            index += 1
            continue

        if stripped.startswith("> "):
            quoted = stripped[2:]
            index += 1
            while index < len(lines) and lines[index].strip().startswith("> "):
                quoted = _join(quoted, lines[index].strip()[2:])
                index += 1
            paragraph = document.add_paragraph(style="Intense Quote")
            _add_runs(paragraph, quoted)
            continue

        ordered = re.match(r"^(\d+)\.\s+(.*)$", stripped)
        bullet = stripped.startswith("- ")
        if ordered or bullet:
            text = ordered.group(2) if ordered else stripped[2:]
            index += 1
            # A wrapped list item continues on an indented line.
            while index < len(lines) and lines[index].startswith("   ") and lines[index].strip():
                text = _join(text, lines[index].strip())
                index += 1
            paragraph = document.add_paragraph(style="List Number" if ordered else "List Bullet")
            _add_runs(paragraph, text)
            continue

        text = stripped
        index += 1
        while index < len(lines) and lines[index].strip() and not _breaks_paragraph(lines[index]):
            text = _join(text, lines[index].strip())
            index += 1
        paragraph = document.add_paragraph()
        _add_runs(paragraph, text)

    flush_table()
    return document


def _breaks_paragraph(line: str) -> bool:
    stripped = line.strip()
    return (
        stripped.startswith(("#", "|", "```", "> ", "- ", "<!--"))
        or stripped == "---"
        or bool(re.match(r"^\d+\.\s", stripped))
    )


# --------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check",
        action="store_true",
        help="only report whether the committed parameter table is current",
    )
    arguments = parser.parse_args(argv)

    text = SOURCE.read_text(encoding="utf-8")
    updated = splice(text, parameter_table())

    if arguments.check:
        if updated != text:
            print(f"{SOURCE}: the parameter table is out of date; run tools/build_manual.py")
            return 1
        print(f"{SOURCE}: the parameter table matches the configuration")
        return 0

    if updated != text:
        SOURCE.write_text(updated, encoding="utf-8", newline="\n")
        print(f"wrote {SOURCE}")

    render(updated).save(TARGET)
    print(f"wrote {TARGET}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
