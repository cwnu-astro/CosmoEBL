# CosmoEBL documentation site

The website for the `cosmoebl` package, built with [Astro Starlight](https://starlight.astro.build/).
Pages are Markdown under `src/content/docs/` (English at the root, Chinese under
`zh-cn/` with the same file names). The API reference is generated from the
package's docstrings at build time by `starlight-pydocs`, in English and, from
the translations in `api-zh-cn/`, in Chinese; the online calculator
(`/demo/`) runs the package's engine in the browser through Pyodide. The home
page's online SED fit is the `legacy-fit --visualize` window in the browser: its
synchrotron + SSC model is a JavaScript port of agnpy's kernels
(`src/lib/ssc/`, checked against agnpy in `tests/test_site.py`), and
everything the sliders do not move is computed at build time.

The home-page SED source is selected in `ssc-source.yaml`: its name, redshift
and prepared CSV path (relative to the repository root). The current example is
FL16Y J0018.5+2947 at z = 2.05387; its original CSV and reproducible preparation
instructions are in `examples/FL16Y_J0018/`. Cosmology, radiation priors and
optimiser settings still come from `configs/legacy_fit.yaml`. After changing
the source, run `npm run prebuild` to regenerate both PAge and flat LCDM
distances, opacities, data points and starting curves before previewing the page.

## Local preview

```bash
cd site
npm install
npm run dev          # http://127.0.0.1:5144, live reload; the calculator needs a built wheel
npm run build        # prebuild (wheel, lab data, ~2 min) + astro build -> dist/
npm run preview      # the built site, also on 5144
python scripts/preview.py   # serve dist/ on 5145 and open it; Windows: double-click preview.cmd
```

The ports are deliberately uncommon (set in `astro.config.mjs`) so they do not
collide with other projects' dev servers; 5144 is the page number of the S21
paper.

For page edits, use `npm run dev` and open `http://127.0.0.1:5144/zh-cn/`
for the Chinese home page. Its visible headline is `hero.title` in
`src/content/docs/zh-cn/index.mdx`; `head` → `tag: title` controls the browser
tab title. Quote text containing a colon followed by a space, for example
`title: 'CosmoEBL: …'`, so the YAML remains valid. `npm run preview` and
`scripts/preview.py` serve the last `dist/` build: run `npm run build` again
before using either to check edits.

Do not open `dist/index.html` by double-clicking it. The pages use
root-relative paths and browsers block module scripts, `fetch`, Web Workers
and WebAssembly under `file://`, so search, theme switching, tabs and the
calculator all need an `http://` origin. `scripts/preview.py` needs only the
Python standard library, so a `dist/` folder plus that script is enough to
show the site on a machine without Node.

`npm run build` needs a Python interpreter with the `docs` extra installed
(`pip install -e ".[docs]"` from the repository root: griffe, build,
hatchling, pyyaml), and Node 22.23.4 or later: Astro requires it, and it runs the SED lab's prefit
(`scripts/ssc-prefit.ts`) as TypeScript directly. The interpreter is found in this order: `COSMOEBL_PYTHON`, the repository's
`.venv` on Windows, `python3` elsewhere. If `uv` is on the path,
`starlight-pydocs` will run griffe through `uvx` instead.

## What the build produces

| Path | Purpose |
|---|---|
| `dist/**/index.html` | the pages, static HTML, KaTeX rendered at build time |
| `dist/**/<page>.md` | a Markdown twin of every page, advertised with `<link rel="alternate" type="text/markdown">` |
| `dist/api/cosmoebl/…` | API reference, plus `objects.inv` (Sphinx inventory) and `llms.txt` for the package |
| `dist/zh-cn/api/cosmoebl/…` | the same in Chinese (see [The Chinese API reference](#the-chinese-api-reference)) |
| `dist/og/**/*.png` | one Open Graph image per page |
| `dist/llms.txt`, `llms-full.txt`, `llms-small.txt` | overviews for language models |
| `dist/robots.txt`, `dist/sitemap-index.xml` | crawler entry points; AI user agents are listed explicitly; the sitemap carries `lastmod` from git and leaves out untranslated `/zh-cn/` pages |
| `dist/site.webmanifest`, `dist/icons/`, `dist/apple-touch-icon.png` | web manifest and PNG icons, rendered from `public/favicon.svg` by `npm run icons` and committed |
| `dist/wheels/` | the wheel the calculator installs into Pyodide, cut down to the engine modules (`ENGINE` in `scripts/prebuild.py`; the rest of the package is never served), and its `manifest.json` |
| `dist/opacity-worker.js` | the Web Worker that runs the calculation |
| `dist/lab/` | the calculator's build-time curves and Python module; `ssc.json`, the SED lab's data, τ, slider ranges and start point (`scripts/ssc_lab.py`, `scripts/ssc-prefit.ts`) |
| `dist/downloads/` | the PDF manual in English and Chinese, and the paper's roadmap figure (committed in `public/downloads/`) |

`scripts/prebuild.py` also writes `src/generated/parameters.json`, the fitted
parameters with their units, priors and start values read from the
`legacy-fit` configuration, which the Modules page's tables are built from.
After every build `scripts/pending.mjs` lists what the site is still waiting
for (see "What the authors supply" below).

## What crawlers and assistants see

`src/components/Head.astro` assembles the `<head>` of every page. Each page
has one title, one description and one canonical URL; `hreflang` links only
to translations that exist; Open Graph and Twitter tags point at the page's
own image; JSON-LD describes the site (`WebSite`, `Organization`), the
software on the home pages (`SoftwareApplication`, with the S21 paper under
`citation`, schema.org's property for a work it cites, and the paper that
introduces the software under `subjectOf`) or the page (`TechArticle` with git dates) elsewhere, plus
breadcrumbs, a `Dataset` with every file on the data page (what Google Dataset
Search lists), and the FAQ pages add `FAQPage` from their own headings.

Pages that exist only as an English fallback under `/zh-cn/` are `noindex`
and absent from the sitemap and from `hreflang`, so a search engine never
sees the English text twice. Translating a page (adding the file under
`zh-cn/`) is all it takes to make its Chinese URL indexable.

`npm run seo` audits `dist/` for all of this after a build: it fails when a
page lacks a title, description or canonical, when a `hreflang`, Open Graph
image, Markdown twin or sitemap entry points at something that was not built,
when a link, image or script on any page does (or a link names an anchor its
target does not have), when JSON-LD does not parse, or when a page has more or
fewer than one `h1`.
It also fails when a Markdown twin still holds MDX, that is when a component
the page needs has no text form in `src/pages/[...slug].md.ts`.
Length advice is a warning. The CI docs job runs it after every build.

## Hosting: GitHub Pages

GitHub Pages serves the site at <https://cwnu-astro.github.io/CosmoEBL/>. The
`docs` job of `.github/workflows/ci.yml` builds and audits it on every push and
pull request; on `main`, the `deploy` job publishes that same build.

Pages has been on since the repository became public on 2026-12-26. For another
copy of the repository it has to be switched on once; it serves a private
repository on a paid plan only, so `deploy` is skipped while one is private:

```bash
gh api -X POST repos/cwnu-astro/CosmoEBL/pages -f build_type=workflow   # or: Settings -> Pages -> Source: GitHub Actions
gh workflow run ci.yml
```

From then on every merge to `main` updates the site. Pages allows a site of 1 GB
and about 100 GB of traffic a month; the build is about 100 MB.

### Where the site is served from

`SITE_URL`, set in the workflow, is the site's public address and the only
setting that says so. GitHub Pages serves a project's site under the
repository's name, so the published build has `/CosmoEBL/` in front of every
path. A build without `SITE_URL`, as `npm run dev` and `npm run build` make on a
developer's machine, is for the root and has nothing in front.

Links are written from the site's root (`/install/`) either way, in the pages,
`project.mjs` and `sections.mjs`. `src/plugins/rehype-base-links.mjs` completes
the ones in the pages' text; a component passes what it links to, loads or
fetches through `withBase()` (`src/lib/base.ts`). `npm run seo` fails on a link
that was missed. To see the published form locally, set `SITE_URL` to the
address above for `npm run build` and `npm run preview`, which then answers at
`http://127.0.0.1:5144/CosmoEBL/`.

### What the workflow's checkout needs

- The whole history (`fetch-depth: 0`): `git-dates.mjs` detects a shallow clone
  and omits `lastmod` and the JSON-LD dates rather than stamp every page with
  the date of the deploy.
- The Git LFS objects (`lfs: true`): the PDF manual is in LFS (see
  [The PDF manual](#the-pdf-manual)), and the build stops at a pointer.

### A domain of its own

1. Settings -> Pages -> Custom domain, with the DNS records GitHub asks for, and
   `SITE_URL` in the workflow set to `https://<domain>/`. Canonical URLs,
   `hreflang`, the sitemap, `robots.txt`, `llms.txt` and the JSON-LD all read it
   from there, and the `github.io` address redirects to the domain.
2. Set `Documentation` in the root `pyproject.toml` `[project.urls]` and the
   repository's website field to the same address.

3. Add the new address in Google Search Console and submit its sitemap there.

### Search engines

Crawlers read `robots.txt` only at the root of a host, so under `/CosmoEBL/`
nothing announces the sitemap to them and the engines are told directly:

- **Google**: the address is a URL-prefix property in Search Console, where
  `sitemap-index.xml` is submitted. `public/google7dbfd020b47d8784.html` proves
  the ownership and has to stay.
- **Bing and the other [IndexNow](https://www.indexnow.org/) engines**: after each
  deploy the workflow announces the pages whose `lastmod` changed
  (`scripts/indexnow.mjs`). A run started by hand (`gh workflow run ci.yml`)
  announces them all. The key is the file `public/<32 hex digits>.txt`, public by
  design.

## Structure

The site is deliberately small. It has an
overview, with citation and acknowledgements, the modules, the data products and
the manual, the API reference, and the user guides (installation, SED
preparation, quick start, configuration and results), modelled on naima's
documentation. The navigation is defined once in `sections.mjs` and drives the
header, the sidebar and the chapters of the PDF manual:

| Page | File | Content |
|---|---|---|
| Overview | `index.mdx` | video, science goals, scientific significance and applications, the SED online test, citation with BibTeX, acknowledgements and licence |
| Installation | `install.mdx` | environment, installation from source, checks, a first run, updating, common problems |
| SED Preparation | `sed-preparation.mdx` | turning a Firmamento SED download into fit input with `cosmoebl prepare-sed`, and what it writes |
| Quick Start | `tutorials.mdx` | a `legacy-fit` run from the configuration through the interactive window to the outputs, with the complete example configuration |
| Configuration & Results | `configuration.mdx` | every configuration key, the output files and how to read the seven figures |
| Modeling Workflow | `modules.mdx` | the technical roadmap (`Roadmap.astro`, the paper's Fig. 4) and the five steps of the method with the modules that implement them |
| Data & manual | `data.mdx` | the data products (`DataProducts.astro`) and the PDF manual (`ManualDownload.astro`) |
| API reference | generated | `src/route-middleware.ts` puts the modules of the method on the first level of its sidebar and the rest under "Other modules" |

The Chinese pages under `zh-cn/` have the same names. `/demo/` (the opacity
calculator) remains available as a standalone page. The former `/citation/`
and `/zh-cn/citation/` URLs redirect to the corresponding overview citation section. Headings that other
pages link to carry a fixed anchor, written `## Title \{#anchor\}`
(`src/plugins/remark-heading-ids.mjs`), so a link works in both languages.

The architecture notes are in `docs/architecture.md`.

## What the authors supply

`project.mjs` holds everything that comes from the authors: the paper's
reference, the video, the four data products, the funding text, and whether
the repository is public. An empty slot shows as "in preparation" in its
place, except a video, which is left out until it is supplied; filling the
slot is the only edit. `REPO_IS_PUBLIC` switches every link
into the repository at once (header icon, edit links, API source links,
structured data, the manual's cover); it is on.

`VIDEO` supplies the home-page scientific introduction; `TUTORIAL_VIDEO`
supplies the usage video below the introduction on the Quick Start page.
Each accepts the file, embed or per-language forms documented in `project.mjs`.
A file plays in the site's own player (`VideoPlayer.astro`): its controls, with
the speeds from 0.5 to 2, sit below the picture so they never cover the
subtitles, which are part of the image.

The introduction (127 MB) is too large for the repository and for the LFS
quota, so it is an asset of the GitHub Release `intro-video`, where anyone can
download it. Every build fetches it into `public/media/` and checks its
checksum (`scripts/fetch-video.mjs`), and GitHub Pages serves that copy to the
player. To replace it, upload the new file to the same release under a new name
(`gh release upload intro-video <file>`), then change `release`, `sha256`,
`size`, `duration` and `published` in `VIDEO`, and the poster if the first slide
changed. The release's tag does not start with `v`, so it starts no PyPI build.

## The PDF manual

**Since 2026-12-01 the published PDFs are the author's own manuals**, typeset
in LaTeX outside this repository (the first five chapters; `manual.json` lists
them under `sourceFiles`). Replace them by committing the new PDFs and updating
`manual.json`. Website text that overlaps them was aligned to the English
manual, and where the two overlap **the author's wording is authoritative**
(decided 2026-12-04, e.g. the shortened `n_averaged` entry is
deliberate): raise a suggested correction with the author rather than edit it in;
after edits to the overlapping pages the build's closing list asks for the manuals to be checked
against the sources. `npm run manual` refuses to overwrite supplied manuals;
`npm run manual -- --replace-supplied` goes back to printing them from the
site, as described below.

```bash
npm run manual       # needs Chrome; rebuilds with the print views and prints both PDFs
```

`scripts/manual-pdf.mjs` builds the site once more with
`COSMOEBL_PRINT=1`, which turns on the print views `src/pages/print/` and
`src/pages/zh-cn/print/` (`src/components/ManualPrint.astro`), serves that
build locally and prints it with headless Chrome into `public/downloads/`.
Commit the PDFs: the workflow does not print them. They are about 14 MB a
language and printed again whenever the pages change, so they are stored in Git
LFS (`.gitattributes`): a clone fetches the current print, not every one before
it. A machine needs git-lfs, once (`git lfs install`);
without it a checkout holds small pointer files in their place, and the build
stops at the data page (`ManualDownload.astro`) rather than publish a pointer
as the manual. LFS storage and transfer count against the repository owner's
quota, and an object once pushed stays there, so print and commit the manual
when a round of edits is done rather than after every page change.

The print view is a cover, the contents, then one chapter per entry of the
navigation in `sections.mjs`, in its order: every page except those in
`NOT_IN_MANUAL` (the data page, which offers the PDF), rendered from the same
content entries as the site, and last the API reference, rendered from the same
starlight-pydocs model as `/api/cosmoebl/`, packages in the order of
`API_CORE`. A page added to the navigation is a new chapter without further
edits. `src/lib/manual-html.ts` makes the chapters one document: heading anchors
get the chapter as a prefix, a link to a page or API object in the manual
becomes a jump inside the PDF, and any other link into the site (downloads,
the data page) points at `SITE_URL`, or prints as plain text while the site has
no address of its own. The contents lists each chapter's second-level headings
and the API packages; its page numbers come from a first print
(the PDF's named destinations), are written into the page and printed again.

`public/downloads/manual.json` records a fingerprint of the sources
(`scripts/manual-sources.mjs`: the printed pages, styles, images, the API
contracts and translations and the package's Python sources); when one changes,
the next build says the manual is out of date.

## The Chinese API reference

starlight-pydocs documents the package twice (`astro.config.mjs`): at
`/api/cosmoebl/` as the source has it, and at `/zh-cn/api/cosmoebl/` with
`scripts/api_zh.py` loaded as a griffe extension, which swaps each docstring for
its translation before griffe parses it. Signatures, types, defaults and source
links are the same on both. The translations are in `api-zh-cn/<group>.yaml`,
one file per subpackage, each entry holding the English it was translated from
(`en`) and the translation (`zh`).

A translation is used only while its `en` is still the docstring in the code, so
a changed docstring shows in English on the Chinese page until it is
retranslated, rather than in a Chinese that describes the old code. The build
ends by saying how many are in that state. To bring them up to date, from the
repository root:

```bash
.venv/Scripts/python.exe site/scripts/api_zh.py update   # new docstrings get an empty zh; changed ones an en_current
.venv/Scripts/python.exe site/scripts/api_zh.py check    # lists what still shows in English
.venv/Scripts/python.exe site/scripts/api_zh.py lint     # a translation that lost a code span, doctest line or number
```

For a changed entry, translate the difference between `en` and `en_current`,
copy `en_current` over `en` and delete it. Inline code, indented blocks
(formulas, tables, code) and every number stay exactly as in the English; the
terminology follows `src/content/docs/zh-cn/modules.mdx`.

The package overview introduces five technical modules in this order:
`cosmology`, `sed`, `ebl`, `inference`, `likelihood`, followed by the supporting
modules. Its text comes from the package docstring and its Chinese translation.
`src/components/ApiModuleDoc.astro` suppresses the duplicate alphabetical module
list on that overview only. `src/route-middleware.ts` uses the same order for
the sidebar and previous/next links, folds inactive module groups, and puts
supporting modules under "Other modules".
The cosmology overview foregrounds `PageCosmology`, `FlatLambdaCDM` and the `Cosmology` interface.
Its base classes and S21 reference implementation remain accessible in a closed
"Base and reference implementations" disclosure; `base` also lives in
a folded sidebar subgroup, while `lcdm` appears alongside `page`. Their API anchors remain available for cross-links.

### Concise API contracts

All six navigation groups use brief summaries, parameter definitions (meaning,
type, source-derived default and unit) and return contracts, following the
definition-list style of the naima API. Derivations and implementation history
remain in the Python source and are omitted from these API pages.

`api-reference/*.json` contains the bilingual contracts, keyed by canonical
Python path so re-exports and inherited methods share the same documentation.
`scripts/api_reference.py` checks every public callable against Griffe before
replacing its website docstring. Signatures, annotations and defaults still
come from source. Update the relevant JSON when adding or changing an interface;
a missing parameter, unit or return contract fails extraction.

```bash
../.venv/bin/python scripts/api_reference.py check
# After building, check both languages, aliases, units and named return values:
node scripts/check-api-reference.mjs
```

`src/components/ApiDocstringSections.astro` renders the parsed contracts as
responsive parameter/return definition lists. The same concise text is used in
search and downloadable API Markdown. The Chinese package overview continues
to use `api-zh-cn/cosmoebl.yaml`; the older translation catalogues retain the
full source-docstring translations, while the concise contracts control API
member descriptions. Both catalogues are fingerprinted to invalidate caches.
The extension composes Griffe's dataclass processing and Chinese translation
internally: the installed CLI does not preserve repeated `-e` options, so the
English and Chinese entry points are explicit extension class names.

## Conventions

- Every page has a `title` and a one-sentence `description` in its frontmatter;
  both feed the search index, the Open Graph image, JSON-LD and `llms.txt`.
- Quote a frontmatter value that contains `: ` (YAML would read it as a mapping).
- Numbers quoted in pages are measured, as everywhere in this repository; say
  where they came from.
- Chinese pages translate the English ones page for page. A page without a
  translation falls back to English with a notice, so a missing translation is
  never a broken link.
