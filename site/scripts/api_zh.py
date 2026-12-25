"""Chinese docstrings for the API reference under /zh-cn/api/cosmoebl/.

starlight-pydocs documents `cosmoebl` twice (astro.config.mjs): at
/api/cosmoebl/ from the source as it is, and at /zh-cn/api/cosmoebl/ with this
file loaded as a griffe extension, which swaps each docstring for its Chinese
translation before griffe parses and dumps it. Everything else on those pages
(signatures, types, defaults, source links) comes from the same source.

The translations live in site/api-zh-cn/<group>.yaml, one file per subpackage
(`cosmoebl` holds the package root), keyed by dotted path:

    cosmoebl.ebl.opacity.optical_depth:
      en: |-
        <the docstring the translation was made from>
      zh: |-
        <译文>

A translation is used only while `en` is still the docstring in the code. Once
the docstring changes, the Chinese page shows the English text until the
translation is brought up to date: a page that is partly English is better
than one that says something the code no longer does. `update` then adds the
new English beside the old as `en_current`; translate the difference, copy
`en_current` over `en` and delete it.

Run it as a script, with the repository's .venv, for the maintenance side:

    python site/scripts/api_zh.py update   # add new docstrings, drop removed ones
    python site/scripts/api_zh.py check    # list what still shows in English
    python site/scripts/api_zh.py lint     # translations that dropped a field, code span or number

The extension half needs only griffe and PyYAML, which is all `uvx` gives it
(`extraRequirements` in astro.config.mjs).
"""

from __future__ import annotations

import re
import sys
from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import griffe
import yaml

SITE = Path(__file__).resolve().parent.parent
DIRECTORY = SITE / "api-zh-cn"
PACKAGE = "cosmoebl"
SOURCE = SITE.parent / "src"
# Not published (`members.exclude` in astro.config.mjs), so not translated.
EXCLUDED = "cosmoebl.legacy_compat.reference"
ROOT_GROUP = "cosmoebl"


def documented(obj: griffe.Object) -> Iterator[griffe.Object]:
    """Every object at or under `obj` that has a docstring, in source order.

    Aliases are skipped (their target is documented where it is defined), and
    so are private names: starlight-pydocs does not publish them.
    """
    if obj.path == EXCLUDED or obj.path.startswith(f"{EXCLUDED}."):
        return
    if obj.docstring is not None and obj.docstring.value.strip():
        yield obj
    for member in obj.members.values():
        if member.is_alias:
            continue
        name = member.name
        if name.startswith("_") and not (name.startswith("__") and name.endswith("__")):
            continue
        yield from documented(member)


def group_of(path: str) -> str:
    """The file a path's translation lives in: its subpackage or top-level module."""
    parts = path.split(".")
    if len(parts) > 1:
        name = parts[1]
        if (SOURCE / PACKAGE / name).is_dir() or (SOURCE / PACKAGE / f"{name}.py").is_file():
            return name
    return ROOT_GROUP


def read_group(file: Path) -> dict[str, dict[str, str]]:
    if not file.is_file():
        return {}
    return yaml.safe_load(file.read_text(encoding="utf-8")) or {}


def read_all(directory: Path = DIRECTORY) -> dict[str, dict[str, str]]:
    entries: dict[str, dict[str, str]] = {}
    for file in sorted(directory.glob("*.yaml")):
        entries.update(read_group(file))
    return entries


def is_current(entry: dict[str, str] | None, english: str) -> bool:
    """True when `entry` translates exactly this English docstring."""
    return bool(entry and entry.get("zh", "").strip() and entry.get("en") == english)


# -- Chinese line breaks ---------------------------------------------------------
#
# The translations are wrapped like the docstrings, for review, but a line break
# inside a paragraph renders as a space, and between two Chinese characters that
# is a visible gap. `tidy` joins those lines and drops the spaces the translators
# put around emphasis next to Chinese, leaving every space between Chinese and
# Latin text, which the site's typography keeps.

_IDEOGRAPH = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")
# Full-width punctuation, CJK brackets, em dash, ellipsis and curly quotes take
# no space on either side.
_CJK_PUNCT = re.compile(r"[\u3000-\u303f\uff00-\uffef\u2014\u2026\u2018\u2019\u201c\u201d]")
_CODE_SPAN = re.compile(r"``.+?``|`[^`]+`", re.DOTALL)
_NEW_BLOCK = re.compile(r"^(?:[*+-] |\d+[.)] |#|>>>|\.\.\. |=+\s|=+$|-+$|\|)")
_PLACEHOLDER = "\ue000{}\ue001"


def _is_punct(char: str) -> bool:
    return bool(_CJK_PUNCT.match(char)) or (
        not char.isalnum() and not char.isspace() and char != "\ue001"
    )


def _joinable(left: str, right: str) -> bool:
    """True when the break between two lines of one paragraph should vanish.

    Emphasis delimiters at the break are looked through, but only when the
    character inside them is not punctuation: CommonMark stops reading `**…。**`
    as emphasis once the space after it is gone.
    """
    tail, head = left.rstrip(), right.lstrip()
    if not tail or not head:
        return False
    a = tail.rstrip("*")
    b = head.lstrip("*")
    if not a or not b:
        return False
    if (a != tail and _is_punct(a[-1])) or (b != head and _is_punct(b[0])):
        return False
    x, y = a[-1], b[0]
    return bool(
        _CJK_PUNCT.match(x) or _CJK_PUNCT.match(y) or (_IDEOGRAPH.match(x) and _IDEOGRAPH.match(y))
    )


def _tidy_paragraphs(block: str) -> str:
    lines = block.split("\n")
    out = [lines[0]]
    for line in lines[1:]:
        after_rule = out[-1].strip() != "" and out[-1].strip().strip("-=") == ""
        if after_rule or _NEW_BLOCK.match(line.lstrip()):
            out.append(line)
        elif _joinable(out[-1], line):
            out[-1] = out[-1].rstrip() + line.lstrip()
        else:
            out.append(line)
    text = "\n".join(out)
    # A space between Chinese and an emphasis run, where the run's inner edge
    # is not punctuation (same CommonMark rule as above).
    text = re.sub(r"(?<=[\u3400-\u4dbf\u4e00-\u9fff]) (\*+)(?=[^\s*])(?!\*)", _drop_before, text)
    text = re.sub(r"(?<=[^\s*])(\*+) (?=[\u3400-\u4dbf\u4e00-\u9fff])", _drop_after, text)
    return text


def _drop_before(match: re.Match[str]) -> str:
    after = match.string[match.end() : match.end() + 1]
    return match.group(1) if after and not _is_punct(after) else match.group(0)


def _drop_after(match: re.Match[str]) -> str:
    before = match.string[match.start() - 1 : match.start()]
    return match.group(1) if before and not _is_punct(before) else match.group(0)


def tidy(text: str) -> str:
    """The translation as it should render: see the comment above `_IDEOGRAPH`."""
    blocks = re.split(r"(\n[ \t]*\n)", text)
    for index, block in enumerate(blocks):
        verbatim = (
            block.startswith("    ")
            or ">>>" in block
            or re.search(r"^\s*=+(\s+=+)+\s*$", block, re.M)
        )
        if index % 2 == 0 and not verbatim:
            blocks[index] = _tidy_block(block)
    return "".join(blocks)


def _tidy_block(block: str) -> str:
    """One paragraph block, its inline code set aside so nothing inside it moves."""
    spans: list[str] = []

    def mask(match: re.Match[str]) -> str:
        spans.append(match.group(0))
        return _PLACEHOLDER.format(len(spans) - 1)

    masked = _tidy_paragraphs(_CODE_SPAN.sub(mask, block))
    return re.sub(r"\ue000(\d+)\ue001", lambda m: spans[int(m.group(1))], masked)


class ChineseDocstrings(griffe.Extension):
    """Replaces every docstring that has a current translation with it."""

    def __init__(self, directory: str | None = None, fingerprint: str | None = None) -> None:
        # `fingerprint` is not read: astro.config.mjs passes a hash of the
        # translation files and of this file because starlight-pydocs keys its
        # dump cache on the extension options, not on the files they name.
        super().__init__()
        self.translations = read_all(Path(directory) if directory else DIRECTORY)

    def on_package(self, *, pkg: griffe.Module, **kwargs: Any) -> None:
        if pkg.name != PACKAGE:
            return
        for obj in documented(pkg):
            old = obj.docstring
            assert old is not None
            entry = self.translations.get(obj.path)
            if not is_current(entry, old.value):
                continue
            obj.docstring = griffe.Docstring(
                tidy(entry["zh"]),
                lineno=old.lineno,
                endlineno=old.endlineno,
                parent=obj,
                parser=old.parser,
                parser_options=old.parser_options,
            )

    # griffe before 1.12 calls the same hook by this name; running it twice is
    # harmless, because a replaced docstring no longer matches its `en`.
    on_package_loaded = on_package


# -- maintenance ---------------------------------------------------------------


class _Dumper(yaml.SafeDumper):
    """Multi-line strings as literal blocks, so the files read like the docstrings."""


def _represent_str(dumper: yaml.SafeDumper, value: str) -> yaml.ScalarNode:
    style = "|" if "\n" in value else None
    return dumper.represent_scalar("tag:yaml.org,2002:str", value, style=style)


_Dumper.add_representer(str, _represent_str)


def write_group(file: Path, entries: dict[str, dict[str, str]]) -> None:
    text = yaml.dump(
        entries, Dumper=_Dumper, allow_unicode=True, sort_keys=False, width=1000, indent=2
    )
    file.write_text(text, encoding="utf-8", newline="\n")


def _load_package() -> griffe.Module:
    package = griffe.load(PACKAGE, search_paths=[str(SOURCE)])
    assert isinstance(package, griffe.Module)
    return package


def update() -> None:
    """Bring the files in line with the code, keeping every translation."""
    DIRECTORY.mkdir(exist_ok=True)
    known = read_all()
    groups: dict[str, dict[str, dict[str, str]]] = {}
    for obj in documented(_load_package()):
        assert obj.docstring is not None
        english = obj.docstring.value
        old = known.get(obj.path)
        if old is None or not old.get("zh", "").strip():
            entry = {"en": english, "zh": ""}
        elif old.get("en") == english:
            entry = {"en": english, "zh": old["zh"]}
        else:
            entry = {"en": old["en"], "en_current": english, "zh": old["zh"]}
        groups.setdefault(group_of(obj.path), {})[obj.path] = entry
    for file in DIRECTORY.glob("*.yaml"):
        if file.stem not in groups:
            file.unlink()
    for group, entries in groups.items():
        write_group(DIRECTORY / f"{group}.yaml", entries)


def check(summary: bool = False) -> int:
    """Report the docstrings the Chinese pages still show in English."""
    translations = read_all()
    missing: list[str] = []
    outdated: list[str] = []
    total = 0
    for obj in documented(_load_package()):
        assert obj.docstring is not None
        total += 1
        entry = translations.get(obj.path)
        if is_current(entry, obj.docstring.value):
            continue
        (outdated if entry and entry.get("zh", "").strip() else missing).append(obj.path)
    if summary:
        if missing or outdated:
            print(
                f"{len(missing) + len(outdated)} of {total} API docstrings show in English "
                f"on the Chinese pages ({len(missing)} untranslated, {len(outdated)} outdated): "
                "python site/scripts/api_zh.py check"
            )
        return 0
    print(f"{total - len(missing) - len(outdated)} of {total} docstrings translated.")
    for label, paths in (("untranslated", missing), ("outdated (the docstring changed)", outdated)):
        if paths:
            print(f"\n{label}:")
            for path in paths:
                print(f"  {path}")
    return 1 if missing or outdated else 0


_FIELD = re.compile(r"^\s*(:[^:\n]+:)", re.MULTILINE)
_CODE = re.compile(r"``[^`]+``|`[^`]+`")
_NUMBER = re.compile(r"(?<![\w.])\d+(?:\.\d+)?(?:e[-+]?\d+)?")
_DOCTEST = re.compile(r"^\s*(?:>>>|\.\.\.) .*$", re.MULTILINE)


def lint(groups: list[str]) -> int:
    """Compare each translation with its English for what must survive unchanged.

    The sphinx field markers (`:param name:`, `:returns:`) in the same order,
    every inline code span and doctest line verbatim, and every number of the
    English at least as often: numbers here are measured (CLAUDE.md), so a
    dropped or altered one is an error, not a style choice.
    """
    files = (
        [DIRECTORY / f"{group}.yaml" for group in groups]
        if groups
        else sorted(DIRECTORY.glob("*.yaml"))
    )
    problems = 0
    for file in files:
        for path, entry in read_group(file).items():
            english, chinese = entry.get("en", ""), entry.get("zh", "")
            if not chinese.strip():
                continue
            found: list[str] = []
            if _FIELD.findall(english) != _FIELD.findall(chinese):
                found.append(
                    f"field markers {_FIELD.findall(english)} -> {_FIELD.findall(chinese)}"
                )
            missing_code = Counter(_CODE.findall(english)) - Counter(_CODE.findall(chinese))
            if missing_code:
                found.append(f"code spans changed or missing: {sorted(missing_code)}")
            missing_numbers = Counter(_NUMBER.findall(english)) - Counter(_NUMBER.findall(chinese))
            if missing_numbers:
                found.append(f"numbers missing: {sorted(missing_numbers)}")
            if _DOCTEST.findall(english) != _DOCTEST.findall(chinese):
                found.append("doctest lines differ")
            if not chinese.split("\n", 1)[0].strip():
                found.append("first line (the summary) is empty")
            for problem in found:
                print(f"{file.name}: {path}: {problem}")
            problems += len(found)
    print(f"{problems} problem(s).")
    return 1 if problems else 0


if __name__ == "__main__":
    command = sys.argv[1] if len(sys.argv) > 1 else ""
    if command == "update":
        update()
    elif command == "check":
        sys.exit(check(summary="--summary" in sys.argv[2:]))
    elif command == "lint":
        sys.exit(lint(sys.argv[2:]))
    else:
        print(__doc__)
        sys.exit(2)
