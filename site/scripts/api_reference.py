"""Concise, source-checked bilingual API contracts for the website.

The source owns signatures, types and defaults. api-reference/*.json owns the
short summaries, parameter meanings/units and return contracts. No source
function or numerical setting is changed by this documentation extension.

Run `python site/scripts/api_reference.py check` before building. The extension
also runs these checks, so a new parameter cannot silently ship without docs.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import griffe

SITE = Path(__file__).resolve().parent.parent
DIRECTORY = SITE / "api-reference"


def read_contracts() -> dict[str, dict]:
    result = {}
    for path in sorted(DIRECTORY.glob("*.json")):
        for key, value in json.loads(path.read_text(encoding="utf-8")).items():
            if key in result:
                raise ValueError(f"Duplicate API contract: {key}")
            result[key] = value
    return result


def objects(obj: griffe.Object) -> Iterator[griffe.Object]:
    if obj.is_alias or obj.path.startswith("cosmoebl.legacy_compat.reference"):
        return
    if obj.name.startswith("_") and obj.name not in {"__call__", "__version__"}:
        return
    yield obj
    for child in obj.members.values():
        yield from objects(child)


def parameters(obj: griffe.Object) -> list:
    if not (obj.is_class or obj.is_function):
        return []
    return [p for p in obj.parameters if p.name not in {"self", "cls"}]


def validate(pkg: griffe.Module, contracts: dict) -> list[str]:
    errors = []
    for obj in objects(pkg):
        if obj.path == "cosmoebl":
            continue  # The hand-edited package guide retains its six groups.
        entry = contracts.get(obj.path)
        if entry is None:
            errors.append(f"Missing API contract: {obj.path}")
            continue
        for lang in ("en", "zh"):
            if not entry.get("summary", {}).get(lang):
                errors.append(f"Missing {lang} summary: {obj.path}")
        expected = {p.name for p in parameters(obj)}
        actual = set(entry.get("parameters", {}))
        if expected != actual:
            errors.append(
                f"Parameter mismatch {obj.path}: "
                f"missing={expected - actual}, stale={actual - expected}"
            )
        for p in parameters(obj):
            field = entry.get("parameters", {}).get(p.name, {})
            if any(not field.get(k) for k in ("en", "zh", "unit")):
                errors.append(f"Incomplete parameter contract: {obj.path}.{p.name}")
            if p.annotation is None and not field.get("type"):
                errors.append(f"Missing parameter type: {obj.path}.{p.name}")
        if obj.is_function:
            field = entry.get("returns", {})
            if any(not field.get(k) for k in ("en", "zh", "unit", "name")):
                errors.append(f"Incomplete return contract: {obj.path}")
            if obj.returns is None and not field.get("type"):
                errors.append(f"Missing return type: {obj.path}")
            if field.get("items"):
                types = getattr(getattr(obj.returns, "slice", None), "elements", [])
                if len(types) != len(field["items"]):
                    errors.append(f"Return tuple mismatch: {obj.path}")
                for item in field["items"]:
                    if any(not item.get(k) for k in ("en", "zh", "unit", "name")):
                        errors.append(f"Incomplete return item: {obj.path}")
    return errors


UNIT_LABELS = {
    "1": ("dimensionless", "无量纲"),
    "—": ("not applicable", "不适用"),
    "count": ("count", "个数"),
    "steps": ("steps", "步"),
    "per parameter": ("as defined for each parameter", "按各参数定义"),
    "per field": ("as defined for each field", "按各字段定义"),
    "per keyword": ("as defined for each keyword", "按各关键字定义"),
    "per column": ("as defined for each column", "按各列定义"),
    "unit field": ("specified by unit", "由 unit 字段指定"),
    "input quantity²": ("square of the input quantity unit", "输入量单位的平方"),
    "input quantity⁻²": ("inverse square of the input quantity unit", "输入量单位的负二次方"),
    "input quantity⁻²; per field": (
        "inverse square of input unit; per diagnostic field",
        "输入量单位的负二次方 / 按诊断字段定义",
    ),
}


def unit_text(unit: str, language: str) -> str:
    if unit.startswith("log₁₀("):
        return f"无量纲（{unit}）" if language == "zh" else f"dimensionless ({unit})"  # noqa: RUF001
    translated = UNIT_LABELS.get(unit)
    return translated[language == "zh"] if translated else unit


def field_description(field: dict, language: str) -> str:
    if field["unit"] == "—":
        return field[language]
    label = "单位" if language == "zh" else "Unit"
    end = "。" if language == "zh" else "."
    return f"{field[language]} **{label}:** {unit_text(field['unit'], language)}{end}"


def compact(obj: griffe.Object, entry: dict, language: str) -> None:
    lines = [entry["summary"][language]]
    if entry.get("unit") and entry["unit"] != "—":
        label = "单位" if language == "zh" else "Unit"
        end = "。" if language == "zh" else "."
        lines += ["", f"**{label}:** {unit_text(entry['unit'], language)}{end}"]
    params = parameters(obj)
    if params:
        lines += ["", "Parameters", "----------"]
        for p in params:
            meta = entry["parameters"][p.name]
            annotation = str(p.annotation) if p.annotation is not None else meta["type"]
            prefix = (
                "**"
                if p.kind.value == "variadic keyword"
                else "*"
                if p.kind.value == "variadic positional"
                else ""
            )
            lines += [
                f"{prefix}{p.name} : {annotation}",
                f"    {field_description(meta, language)}",
            ]
    ret = entry.get("returns")
    if ret:
        returns = ret.get("items", [ret])
        types = (
            [str(t) for t in obj.returns.slice.elements]
            if ret.get("items")
            else [str(obj.returns) if obj.returns is not None else ret["type"]]
        )
        lines += ["", "Returns", "-------"]
        for item, annotation in zip(returns, types, strict=True):
            lines += [f"{item['name']} : {annotation}", f"    {field_description(item, language)}"]
    old = obj.docstring
    obj.docstring = griffe.Docstring(
        "\n".join(lines),
        parent=obj,
        parser="numpy",
        lineno=old.lineno if old else obj.lineno,
        endlineno=old.endlineno if old else obj.lineno,
    )
    # Keep annotations and defaults as source-derived strings for the site's
    # definition-list renderer; signature links still use Griffe expressions.
    lookup = {p.name: p for p in params}
    for section in obj.docstring.parsed:
        if section.kind.value not in {"parameters", "returns"}:
            continue
        for item in section.value:
            item.annotation = str(item.annotation) if item.annotation is not None else ""
            p = lookup.get(item.name.lstrip("*"))
            if p is not None:
                item.value = str(p.default) if p.default is not None else None


class ConciseReference(griffe.Extension):
    """Replace website docstrings with concise, unit-aware API contracts."""

    def __init__(
        self,
        language: str = "en",
        fingerprint: str | None = None,
        translation_fingerprint: str | None = None,
    ) -> None:
        super().__init__()
        if language not in {"en", "zh"}:
            raise ValueError(f"Unsupported API language: {language}")
        self.language = language
        self.contracts = read_contracts()

    def on_package(self, *, pkg: griffe.Module, **kwargs: Any) -> None:
        if pkg.name != "cosmoebl":
            return
        # The installed Griffe CLI keeps only the last repeated -e option.
        # Compose extensions here so dataclass signatures exist before checking
        # coverage and the Chinese package overview retains its edited wording.
        extensions = ["dataclasses"]
        if self.language == "zh":
            extensions.append(str(SITE / "scripts" / "api_zh.py"))
        griffe.load_extensions(*extensions).call("on_package", pkg=pkg, **kwargs)
        errors = validate(pkg, self.contracts)
        if errors:
            raise ValueError("API contracts need updating:\n" + "\n".join(errors))
        for obj in objects(pkg):
            if obj.path != "cosmoebl":
                compact(obj, self.contracts[obj.path], self.language)


class ChineseReference(ConciseReference):
    """Chinese entry point, including with CLI versions that ignore dict options."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(language="zh", **kwargs)


if __name__ == "__main__":
    if sys.argv[1:] != ["check"]:
        raise SystemExit("Usage: python site/scripts/api_reference.py check")
    package = griffe.load("cosmoebl", search_paths=[str(SITE.parent / "src")])
    problems = validate(package, read_contracts())
    for problem in problems:
        print(problem)
    callables = [o for o in objects(package) if o.is_class or o.is_function]
    print(
        f"{len(callables)} callable contracts; "
        f"{sum(len(parameters(o)) for o in callables)} parameters; "
        f"{len(problems)} problems."
    )
    raise SystemExit(bool(problems))
