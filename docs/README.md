# docs/

The user manual, in the two forms it exists in, and the notes for developers.

| file | what it is |
|---|---|
| `manual.zh.md` | the source. Reviewed and edited here |
| `CosmoEBL 使用说明书.docx` | built from it by `tools/build_manual.py` |
| `architecture.md` | how the package is layered, what was ported and how it was checked |
| `sed-preparation.md` | the rules `cosmoebl prepare-sed` applies to a raw SED |

```bash
pip install python-docx
python tools/build_manual.py            # rewrite the table, rebuild the .docx
python tools/build_manual.py --check    # is the committed table current?
```

The eighteen-parameter table in §4.5 is generated from
`cosmoebl.legacy_compat`, so a prior edited in `configs/priors_legacy.yaml`
reaches the manual instead of leaving a stale number in it. Everything between
the `参数表:开始` / `参数表:结束` markers is rewritten by the build; edit the
configuration, not the table. `tests/test_manual.py` fails if the committed
table has drifted, if the manual names a command-line flag that does not
exist, or if §3.2 and the configuration disagree about the section names.

**A rebuild overwrites the .docx.** It is a generated file: the Markdown is
where a change belongs. The one exception is deliberate — this document was
written as a first draft for Yunchuan Xiang to take over and edit in Word. Once
he does, his copy is the document and this one is only the record of what was
generated; do not rebuild over a copy he has edited without asking him first.

The rest of the documentation is the website under `site/`, and the
Chinese-language `PHASE1_LEGACY_COMPAT.md` at the repository root, which is the
detailed record of the `legacy-fit` compatibility work rather than a tutorial.
