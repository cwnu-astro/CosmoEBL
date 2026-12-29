// @ts-check
import { createHash } from 'node:crypto';
import { readdirSync, readFileSync } from 'node:fs';
import path from 'node:path';
import { defineConfig } from 'astro/config';
import starlight from '@astrojs/starlight';
import starlightPydocs, { pydocsSidebarGroup } from 'starlight-pydocs';
import starlightLlmsTxt from 'starlight-llms-txt';
import starlightLinksValidator from 'starlight-links-validator';
import sitemap from '@astrojs/sitemap';
import { NAV } from './sections.mjs';
import { PAPER, REPO, REPO_IS_PUBLIC } from './project.mjs';
import { isFallbackPath } from './docs-index.mjs';
import { SITE_ROOT } from './project-root.mjs';
import { datesForKey, keyForPath } from './git-dates.mjs';
import remarkChangelog from './src/plugins/remark-changelog.mjs';
import rehypeBaseLinks from './src/plugins/rehype-base-links.mjs';
import rehypeFaqSchema from './src/plugins/rehype-faq-schema.mjs';
import remarkHeadingIds from './src/plugins/remark-heading-ids.mjs';
import { unified } from '@astrojs/markdown-remark';
import remarkMath from 'remark-math';
import rehypeKatex from 'rehype-katex';

// The site's public address, SITE_URL, which the deployment sets
// (.github/workflows/ci.yml). Its path is where the site is served from: GitHub
// Pages puts a project's site under the repository's name, a domain of its own
// would have no path, and either way this is the only setting that changes.
// Without it, as on a developer's machine, the site is built for the root, so
// `npm run dev` and scripts/preview.py need no prefix.
const address = new URL(process.env.SITE_URL ?? 'https://cwnu-astro.github.io/');
const site = address.origin;
// '' or '/CosmoEBL'. The print views are always built for the root, where
// scripts/manual-pdf.mjs serves them.
const base = process.env.COSMOEBL_PRINT === '1' ? '' : address.pathname.replace(/\/$/, '');
/** The path of a sitemap entry, written from the site's root. */
const pathOf = (/** @type {string} */ url) => new URL(url).pathname.slice(base.length);

// Python interpreter starlight-pydocs runs `griffe dump` with. CI installs
// griffe into the system interpreter; on a developer's Windows machine the
// repository's .venv is the one that has it.
const python =
  process.env.COSMOEBL_PYTHON ?? (process.platform === 'win32' ? '../.venv/Scripts/python.exe' : undefined);

// Both API languages share source signatures and api-reference/*.json contracts.
// The Chinese entry point also applies api_zh.py to the hand-edited package guide.
const pydocsPackage = {
  name: 'cosmoebl',
  search: ['../src'],
  // The package guide retains its original parser. api_reference.py explicitly
  // parses the concise member contracts as NumPy-style parameters and returns.
  docstringStyle: /** @type {const} */ ('sphinx'),
  // Include callable model interfaces while keeping Python bookkeeping hidden.
  filters: { special: true },
  // The runnable copies of the original research scripts are not
  // API, and the site does not publish them: the same reason
  // scripts/prebuild.py leaves them out of the calculator's wheel.
  members: {
    exclude: [
      'cosmoebl.legacy_compat.reference',
      'cosmoebl.legacy_compat.reference.*',
      'cosmoebl.legacy_compat.reference.**',
      ...['__init__', '__repr__', '__post_init__', '__slots__', '__all__',
        '__contains__', '__delattr__', '__eq__', '__getitem__', '__hash__',
        '__iter__', '__len__', '__setattr__', '__match_args__'].map((name) => `**.${name}`),
    ],
  },
  sourceLink: REPO_IS_PUBLIC
    ? { host: /** @type {const} */ ('github'), repo: 'cwnu-astro/CosmoEBL', root: '..' }
    : undefined,
  // Collapsed: a module's group opens when one of its pages is current.
  // src/route-middleware.ts names it per language and keeps one tree per page.
  sidebar: { label: 'API reference', collapsed: true },
};
// starlight-pydocs keys its dump cache on the extension's options, not on the
// files it reads, so the options carry a hash of the translations and of the
// extension itself: editing either re-extracts the Chinese dump.
const translationFiles = [
  'scripts/api_zh.py',
  ...readdirSync(path.join(SITE_ROOT, 'api-zh-cn'))
    .filter((name) => name.endsWith('.yaml'))
    .sort()
    .map((name) => `api-zh-cn/${name}`),
];
const translationFingerprint = translationFiles
  .reduce((hash, file) => hash.update(file).update(readFileSync(path.join(SITE_ROOT, file))), createHash('sha256'))
  .digest('hex')
  .slice(0, 16);

const referenceFingerprint = ['../src/cosmoebl/__init__.py', 'scripts/api_reference.py', ...readdirSync(path.join(SITE_ROOT, 'api-reference'))
  .filter((name) => name.endsWith('.json')).sort().map((name) => `api-reference/${name}`)]
  .reduce((hash, file) => hash.update(file).update(readFileSync(path.join(SITE_ROOT, file))), createHash('sha256'))
  .digest('hex').slice(0, 16);

// One sidebar for the whole site: the pages of the navigation (sections.mjs),
// including SED preparation before the quick start,
// then the generated API tree in place of the placeholder starlight-pydocs
// resolves. src/route-middleware.ts regroups that tree so that its first level
// holds the modules the method is built from and the rest sits one level down.
const sidebar = [
  ...NAV.filter((item) => item.id !== 'api').map((item) => ({
    slug: item.link === '/' ? 'index' : item.link.slice(1, -1),
    label: item.label.en,
    translations: { 'zh-CN': item.label['zh-CN'] },
  })),
  pydocsSidebarGroup,
];

export default defineConfig({
  site,
  base: base || '/',
  // Astro completes the old addresses with `base`, not the ones they lead to.
  redirects: {
    '/citation/': `${base}/#citation`,
    '/zh-cn/citation/': `${base}/zh-cn/#citation`,
  },
  // A fixed, uncommon port so the dev server and preview never collide with
  // the other projects on a developer's machine (4321, 3000, 5173, 8080 are
  // all taken somewhere). 5144 is the page number of Saldana-Lopez et al.
  // 2021, MNRAS 507, 5144, the paper the whole engine starts from.
  server: { port: 5144, host: '127.0.0.1' },
  markdown: {
    // Astro 7 configures the Markdown pipeline through a processor object.
    // KaTeX renders at build time to HTML + MathML: no client JavaScript,
    // and the formulas are readable to crawlers and language models.
    processor: unified({
      remarkPlugins: [remarkMath, remarkChangelog, remarkHeadingIds],
      rehypePlugins: [[rehypeKatex, { output: 'htmlAndMathml' }], rehypeFaqSchema, [rehypeBaseLinks, { base }]],
    }),
  },
  integrations: [
    // Starlight would add this integration itself; configuring it here adds
    // what a bilingual site with untranslated pages needs. Pages that exist
    // only as an English fallback under /zh-cn/ are left out (they are
    // `noindex`, see src/components/Head.astro), and every entry carries the
    // date of its last commit so crawlers can tell what changed.
    sitemap({
      i18n: { defaultLocale: 'root', locales: { root: 'en', 'zh-cn': 'zh-CN' } },
      // The print views the PDF manual is made from are not pages to index.
      filter: (page) => !isFallbackPath(pathOf(page)) && !pathOf(page).includes('/print/'),
      serialize: (item) => {
        const dates = datesForKey(keyForPath(pathOf(item.url)));
        return dates ? { ...item, lastmod: dates.modified.toISOString() } : item;
      },
    }),
    starlight({
      title: 'CosmoEBL',
      description:
        'Joint modelling of blazar SEDs, PAge or flat LambdaCDM cosmological distances and EBL absorption, with the S21 extragalactic background light recalibrated to the cosmology being fitted.',
      favicon: '/favicon.svg',
      logo: { light: './src/assets/mark.svg', dark: './src/assets/mark-dark.svg', alt: 'CosmoEBL' },
      // Links into the repository only once a visitor can open it (project.mjs).
      social: REPO_IS_PUBLIC ? [{ icon: 'github', label: 'GitHub', href: REPO }] : [],
      editLink: REPO_IS_PUBLIC ? { baseUrl: `${REPO}/edit/main/site/` } : {},
      lastUpdated: true,
      sidebar,
      routeMiddleware: './src/route-middleware.ts',
      customCss: ['./src/styles/custom.css'],
      components: {
        Head: './src/components/Head.astro',
        Hero: './src/components/HomeHero.astro',
        Header: './src/components/Header.astro',
        MarkdownContent: './src/components/MarkdownContent.astro',
      },
      // Code frames take their colours from the site tokens instead of a
      // third palette.
      expressiveCode: { useStarlightUiThemeColors: true },
      defaultLocale: 'root',
      locales: {
        root: { label: 'English', lang: 'en' },
        'zh-cn': { label: '简体中文', lang: 'zh-CN' },
      },
      // Everything else in <head> is assembled in src/components/Head.astro.
      head: [{ tag: 'meta', attrs: { name: 'theme-color', content: '#0f6e8c' } }],
      plugins: [
        starlightPydocs({
          components: {
            ModuleDoc: './src/components/ApiModuleDoc.astro',
            DocstringSections: './src/components/ApiDocstringSections.astro',
          },
          packages: [
            {
              ...pydocsPackage,
              extensions: [
                { name: 'scripts/api_reference.py:ConciseReference', options: { fingerprint: referenceFingerprint } },
              ],
            },
            {
              ...pydocsPackage,
              base: 'zh-cn/api/cosmoebl',
              label: 'cosmoebl (zh-CN)',
              extensions: [
                { name: 'scripts/api_reference.py:ChineseReference', options: {
                  fingerprint: referenceFingerprint,
                  translation_fingerprint: translationFingerprint,
                } },
              ],
              // The extension reads the translations with PyYAML, which uvx
              // does not otherwise give griffe.
              extraRequirements: ['pyyaml'],
            },
          ],
          runner: python ? { python } : undefined,
          inventories: [
            'python',
            { url: 'https://numpy.org/doc/stable/objects.inv' },
            // scipy's inventory is not listed: docs.scipy.org resets connections
            // from non-browser clients (seen from GitHub Actions and from a
            // developer machine on 2026-09-05), which made every build warn.
            // Re-add https://docs.scipy.org/doc/scipy/objects.inv once it answers.
            { url: 'https://docs.astropy.org/en/stable/objects.inv' },
          ],
        }),
        starlightLlmsTxt({
          projectName: 'CosmoEBL',
          description:
            'CosmoEBL (Python package `cosmoebl`) implements PAge or flat LambdaCDM + Syn + SSC + EBL: it constrains the selected expansion history with H(z), Pantheon+ supernova and quasar data, re-derives the Saldana-Lopez et al. (2021) extragalactic background light and the gamma-gamma optical depth tau(E, z) under that history, and fits the multiwavelength SEDs of BL Lac objects by joint-likelihood MCMC.',
          details: [
            'Core engine (cosmology, EBL, opacity) depends on numpy and scipy only. Optional layers: one-zone synchrotron/SSC blazar forward model (agnpy), likelihoods for H(z), supernova, quasar and SED data, and an emcee sampler behind a convergence gate. Python >= 3.11, BSD-3-Clause. Developed at the School of Physics and Astronomy, China West Normal University.',
            PAPER.arxiv &&
              `To cite CosmoEBL: ${PAPER.authors.map((a) => `${a.family}, ${a.initials}`).join(', ')} ${PAPER.year}, "${PAPER.title.en}", [arXiv:${PAPER.arxiv}](https://arxiv.org/abs/${PAPER.arxiv}).`,
            // Each page as Markdown (src/pages/[...slug].md.ts); the API tree has its own llms.txt, below.
            [
              'Pages, as Markdown:',
              '',
              ...NAV.filter((item) => item.id !== 'api').map(
                (item) => `- [${item.label.en}](${site}${base}/${item.link === '/' ? 'index' : item.link.slice(1, -1)}.md)`,
              ),
            ].join('\n'),
          ]
            .filter(Boolean)
            .join('\n\n'),
          optionalLinks: [
            {
              label: 'API reference',
              url: `${site}${base}/api/cosmoebl/llms.txt`,
              description:
                'Every module, class and function of the cosmoebl package, generated from the docstrings (not part of the files above)',
            },
            {
              label: 'Chinese documentation',
              url: `${site}${base}/zh-cn/`,
              description: 'The same documentation in Simplified Chinese',
            },
            ...(REPO_IS_PUBLIC
              ? [
                  { label: 'Source code', url: REPO, description: 'GitHub repository' },
                  { label: 'Issues', url: `${REPO}/issues` },
                ]
              : []),
          ],
          promote: ['index*', 'modules*'],
          // The Chinese pages translate the English ones; the small file
          // should not carry every page twice, nor the calculator page, whose
          // prose is about controls a text file does not have. (`exclude`
          // applies to llms-small.txt only.)
          exclude: ['zh-cn/**', 'demo'],
          // The calculator and the home page's SED lab are labels,
          // placeholders and an empty code block once converted to text; their
          // pages keep their prose without them.
          customSelectors: { all: ['.ce-lab', '.ce-ssc'] },
        }),
        // A broken internal link fails the build rather than shipping.
        starlightLinksValidator({
          // Chinese pages are written with English paths, which
          // src/components/MarkdownContent.astro points under /zh-cn/ when it
          // renders them, and some of what they reach there is a fallback
          // page for a translation that does not exist yet; neither is an error.
          errorOnFallbackPages: false,
          errorOnInconsistentLocale: false,
          // The API pages are injected by starlight-pydocs, outside the
          // content collection the validator reads; the CI docs job asserts
          // that they exist in the build output instead.
          exclude: ['/api', '/api/**', '/zh-cn/api', '/zh-cn/api/**'].map((pattern) => `${base}${pattern}`),
        }),
      ],
    }),
  ],
});
