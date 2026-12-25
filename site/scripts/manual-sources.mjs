// What the PDF manual is made from, and a fingerprint of it.
//
// scripts/manual-pdf.mjs records the fingerprint beside the PDFs it writes
// (public/downloads/manual.json); scripts/pending.mjs recomputes it after every
// build and says so when the pages have changed since the PDFs were printed.
import { createHash } from 'node:crypto';
import { existsSync, readdirSync, readFileSync, statSync } from 'node:fs';
import path from 'node:path';
import { SITE_ROOT } from '../project-root.mjs';
import { NAV, NOT_IN_MANUAL } from '../sections.mjs';

/** Every file under `dir` (relative to the site) whose name passes `keep`, in a stable order. */
function filesUnder(dir, keep = () => true) {
  const root = path.join(SITE_ROOT, dir);
  if (!existsSync(root)) return [];
  return readdirSync(root, { recursive: true })
    .map((name) => path.posix.join(dir, String(name).split(path.sep).join('/')))
    .filter((file) => statSync(path.join(SITE_ROOT, file)).isFile() && keep(file))
    .sort();
}

/** The content files of the pages the manual prints, in both languages ('/install/' -> install.mdx). */
const pages = NAV.filter((item) => item.id !== 'api' && !NOT_IN_MANUAL.includes(item.id)).flatMap((item) => {
  const slug = item.link.replace(/^\/|\/$/g, '') || 'index';
  return ['', 'zh-cn/'].flatMap((locale) =>
    ['mdx', 'md'].map((ext) => `src/content/docs/${locale}${slug}.${ext}`).filter((file) => existsSync(path.join(SITE_ROOT, file))),
  );
});

/** Every file whose content ends up in the manual, relative to the site. */
export const MANUAL_SOURCES = [
  'project.mjs',
  'sections.mjs',
  ...pages,
  'src/components/ManualPrint.astro',
  'src/components/Roadmap.astro',
  'src/components/ParameterTable.astro',
  'src/components/Citation.astro',
  'src/components/ApiModuleDoc.astro',
  'src/components/ApiDocstringSections.astro',
  'src/lib/manual-html.ts',
  'src/generated/parameters.json',
  'src/assets/mark.svg',
  ...filesUnder('src/styles'),
  ...filesUnder('public/images'),
  // The API chapter: the docstrings and signatures, and what the site's
  // extensions make of them (astro.config.mjs).
  ...filesUnder('api-reference'),
  ...filesUnder('api-zh-cn'),
  'scripts/api_reference.py',
  'scripts/api_zh.py',
  ...filesUnder('../src/cosmoebl', (file) => file.endsWith('.py') && !file.includes('/legacy_compat/reference/')),
];

export const MANUAL_RECORD = path.join(SITE_ROOT, 'public', 'downloads', 'manual.json');

const TEXT = /\.(?:mjs|js|ts|astro|mdx?|css|json|ya?ml|py|svg)$/;

/** sha256 over the sources, with line endings normalised so a checkout on any OS agrees. */
export function manualFingerprint() {
  const hash = createHash('sha256');
  for (const file of MANUAL_SOURCES) {
    const content = readFileSync(path.join(SITE_ROOT, file));
    hash.update(file);
    hash.update(TEXT.test(file) ? content.toString('utf8').replace(/\r\n/g, '\n') : content);
  }
  return hash.digest('hex');
}
