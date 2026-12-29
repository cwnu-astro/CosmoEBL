// Audits the built site (dist/) for what search engines, social cards and
// language-model crawlers read: one title, description and canonical per
// page, hreflang and Open Graph targets that actually exist in the build,
// valid JSON-LD, a single h1, a sitemap whose entries are all real pages.
// And for what a reader follows: every link, image, script and style that
// points into the site must be in the build, under the path the site is
// served from, and an anchor must be on the page it names.
//
// Anything that would send a reader or a crawler to a 404 or make a page
// unindexable is an error and fails the run (CI calls this after
// `npm run build`). Length advice and other soft signals are warnings.
//
//   node scripts/seo-audit.mjs            # summary + issues
//   node scripts/seo-audit.mjs --leads    # also print each English page's title and first paragraph
//   node scripts/seo-audit.mjs --pages    # also print one line per page

import { existsSync, readdirSync, readFileSync, statSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const DIST = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..', 'dist');
const flags = new Set(process.argv.slice(2));

if (!existsSync(path.join(DIST, 'index.html'))) {
  console.error(`${DIST} has no index.html; run \`npm run build\` first.`);
  process.exit(2);
}

/** Every page in the build: each index.html under dist/, plus the 404 page. */
function listPages(dir) {
  const out = [];
  for (const name of readdirSync(dir)) {
    const full = path.join(dir, name);
    if (statSync(full).isDirectory()) out.push(...listPages(full));
    else if (name === 'index.html' || (dir === DIST && name === '404.html')) out.push(full);
  }
  return out;
}

/** '/x/y/' for dist/x/y/index.html, '/404/' for dist/404.html. */
function routeOf(file) {
  const rel = path.relative(DIST, file).split(path.sep).join('/');
  if (rel === '404.html') return '/404/';
  return `/${rel.replace(/index\.html$/, '')}`;
}

/** Parse the attributes of one start tag into an object (lower-cased names). */
function attrsOf(tag) {
  const attrs = {};
  const re = /([\w:-]+)(?:\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s"'>]+)))?/g;
  const body = tag.replace(/^<[\w-]+/, '').replace(/\/?>$/, '');
  let m;
  while ((m = re.exec(body)) !== null) attrs[m[1].toLowerCase()] = m[2] ?? m[3] ?? m[4] ?? '';
  return attrs;
}

/** Everything in <head> we care about, as plain data. */
function parseHead(html) {
  const head = /<head>([\s\S]*?)<\/head>/.exec(html)?.[1] ?? '';
  const meta = [];
  const link = [];
  for (const m of head.matchAll(/<(meta|link)\b(?:[^>"']|"[^"]*"|'[^']*')*>/g)) {
    (m[1] === 'meta' ? meta : link).push(attrsOf(m[0]));
  }
  const title = /<title>([\s\S]*?)<\/title>/.exec(head)?.[1]?.trim();
  const titles = (head.match(/<title>/g) ?? []).length;
  const jsonLd = [...head.matchAll(/<script type="application\/ld\+json">([\s\S]*?)<\/script>/g)].map((m) => m[1]);
  return { head, meta, link, title, titles, jsonLd };
}

/** Text of an element, tags stripped, whitespace collapsed. */
function text(html) {
  return html
    .replace(/<[^>]+>/g, ' ')
    .replace(/&amp;/g, '&')
    .replace(/&lt;/g, '<')
    .replace(/&gt;/g, '>')
    .replace(/&#39;/g, "'")
    .replace(/&quot;/g, '"')
    .replace(/\s+/g, ' ')
    .trim();
}

// Where the build is served from, as its home page says: the origin, and '' or
// '/CosmoEBL' (SITE_URL, see astro.config.mjs). A route is written without it.
const HOME = parseHead(readFileSync(path.join(DIST, 'index.html'), 'utf8')).link.find((l) => l.rel === 'canonical')?.href;
if (!HOME) {
  console.error('The home page has no canonical address.');
  process.exit(1);
}
const ORIGIN = new URL(HOME).origin;
const BASE = new URL(HOME).pathname.replace(/\/$/, '');

/** '/x/y/' for an address of this site, undefined for any other. */
function pathInSite(href) {
  const url = URL.canParse(href, HOME) ? new URL(href, HOME) : undefined;
  if (url?.origin !== ORIGIN || !url.pathname.startsWith(`${BASE}/`)) return undefined;
  return decodeURIComponent(url.pathname.slice(BASE.length));
}

/** The file in dist/ an address of this site is answered with, or undefined. */
function fileFor(href) {
  const pathname = pathInSite(href);
  if (pathname === undefined) return undefined;
  const candidates = pathname.endsWith('/')
    ? [path.join(DIST, pathname, 'index.html')]
    : [path.join(DIST, pathname), path.join(DIST, pathname, 'index.html')];
  return candidates.find((file) => existsSync(file) && statSync(file).isFile());
}
const existsInDist = (href) => fileFor(href) !== undefined;

const anchors = new Map();
/** Is there an element with this id on the page a file holds? */
function hasAnchor(file, id) {
  if (!anchors.has(file)) {
    anchors.set(file, new Set([...readFileSync(file, 'utf8').matchAll(/\sid=(?:"([^"]+)"|'([^']+)')/g)].map((m) => m[1] ?? m[2])));
  }
  return anchors.get(file).has(id);
}

/** What is wrong with a link into this site on the page a file holds, or undefined; a link out of it is not looked at. */
function linkProblem(href, page) {
  const address = `${ORIGIN}${BASE}${routeOf(page)}`;
  if (!URL.canParse(href, address)) return 'link-malformed';
  const url = new URL(href, address);
  if (url.origin !== ORIGIN) return undefined;
  // The usual cause: a component that links to '/x/' without withBase().
  if (pathInSite(url.href) === undefined) return 'link-outside-base';
  const file = href.startsWith('#') ? page : fileFor(url.href);
  if (!file) return 'link-broken';
  const id = decodeURIComponent(url.hash.slice(1));
  return id && file.endsWith('.html') && !hasAnchor(file, id) ? 'link-anchor-broken' : undefined;
}

/** Every start tag of a page. Not what a script contains, nor markup inside an attribute (the labs carry their texts in one). */
function startTags(html) {
  return html.replace(/(<script\b[^>]*>)[\s\S]*?<\/script>/g, '$1').match(/<[a-z](?:[^>"']|"[^"]*"|'[^']*')*>/gi) ?? [];
}

const pages = listPages(DIST).sort();
const issues = []; // { level: 'error' | 'warn', kind, route, detail }
const add = (level, kind, route, detail = '') => issues.push({ level, kind, route, detail });

if (process.env.SITE_URL && HOME !== process.env.SITE_URL)
  add('error', 'home-address', '/', `${HOME}, but SITE_URL is ${process.env.SITE_URL}`);

let linksChecked = 0;
const records = [];

for (const file of pages) {
  const route = routeOf(file);
  const html = readFileSync(file, 'utf8');
  // Astro emits static redirects without a <head> wrapper. Validate their
  // destination instead of requiring the metadata of a full content page.
  const redirectMeta = [...html.matchAll(/<meta\b(?:[^>"']|"[^"]*"|'[^']*')*>/g)]
    .map((match) => attrsOf(match[0]));
  const refresh = redirectMeta.find((meta) => meta['http-equiv']?.toLowerCase() === 'refresh');
  if (refresh) {
    const target = /^\s*0\s*;\s*url=(.+)\s*$/i.exec(refresh.content ?? '')?.[1];
    if (!redirectMeta.some((meta) => meta.name === 'robots' && /noindex/i.test(meta.content ?? '')))
      add('error', 'redirect-indexable', route);
    if (!target?.startsWith('/') || target.startsWith('//') || !existsInDist(target)) {
      add('error', 'redirect-target-broken', route, target ?? 'missing immediate redirect target');
    } else {
      if (pathInSite(target) === route) add('error', 'redirect-self', route, target);
      if (linkProblem(target, file)) add('error', 'redirect-anchor-broken', route, target);
    }
    continue;
  }
  const { meta, link, title, titles, jsonLd } = parseHead(html);
  const lang = /<html[^>]*\slang="([^"]*)"/.exec(html)?.[1];
  const byName = (name) => meta.filter((m) => m.name === name);
  const byProp = (prop) => meta.filter((m) => m.property === prop);
  const canonical = link.filter((l) => l.rel === 'canonical');
  const robots = byName('robots')[0]?.content ?? '';
  const noindex = /noindex/i.test(robots);
  const is404 = /\/404\/$/.test(route);

  // --- title / description / canonical -----------------------------------
  // Length advice follows what search results display: about 60 Latin
  // characters of title and 160 of description. Chinese says the same in
  // fewer characters, so its bounds are lower.
  const isZh = /^zh/i.test(lang ?? '');
  const [descMin, descMax] = isZh ? [20, 90] : [50, 160];
  if (titles !== 1) add('error', 'title-count', route, `${titles} <title> tags`);
  // An API page's title is its dotted module path, generated rather than
  // written, so its length is a fact about the code and not advice anyone can
  // act on without renaming a module.
  const generatedTitle = /^\/(zh-cn\/)?api\//.test(route);
  if (title && title.length > 60 && !generatedTitle)
    add('warn', 'title-long', route, `${title.length} chars: ${title}`);
  const description = byName('description')[0]?.content;
  if (!description) add('error', 'description-missing', route);
  else if (noindex) {
    // Fallback pages carry the English page's description under a Chinese
    // URL; nothing indexes them, so their lengths are not advice anyone can act on.
  } else if (description.length > descMax) add('warn', 'description-long', route, `${description.length} chars`);
  // A Chinese API page's description translates the first line of a module
  // docstring, which is held to the English bounds on the English page; padding
  // the translation to reach a length would make it say more than the code does.
  else if (description.length < descMin && !(isZh && generatedTitle))
    add('warn', 'description-short', route, `${description.length} chars`);
  // A 404 page has no address of its own, so it carries no canonical.
  if (is404) {
    if (canonical.length !== 0) add('error', 'canonical-on-404', route);
    if (!noindex) add('error', '404-indexable', route);
  } else if (canonical.length !== 1) add('error', 'canonical-count', route, `${canonical.length} canonical links`);
  else if (canonical[0].href !== `${ORIGIN}${BASE}${route}`) add('error', 'canonical-mismatch', route, canonical[0].href);
  if (!lang) add('error', 'html-lang-missing', route);

  // --- duplicates ------------------------------------------------------------
  const seen = new Map();
  for (const m of meta) {
    const key = m.name ? `name=${m.name}` : m.property ? `property=${m.property}` : null;
    if (!key || key === 'name=generator' || key === 'property=og:locale:alternate') continue;
    seen.set(key, (seen.get(key) ?? 0) + 1);
  }
  for (const [key, n] of seen) if (n > 1) add('error', 'meta-duplicate', route, `${key} ×${n}`);

  // --- references that must resolve inside the build ---------------------
  for (const l of link.filter((l) => l.rel === 'alternate' && l.hreflang)) {
    if (!existsInDist(l.href)) add('error', 'hreflang-broken', route, `${l.hreflang} → ${l.href}`);
  }
  for (const l of link.filter((l) => l.rel === 'alternate' && l.type === 'text/markdown')) {
    if (!existsInDist(l.href)) add('error', 'markdown-alternate-broken', route, l.href);
  }
  const markdownAlternates = link.filter((l) => l.rel === 'alternate' && l.type === 'text/markdown');
  if (markdownAlternates.length > 1) add('error', 'markdown-alternate-duplicate', route, `${markdownAlternates.length} links`);
  for (const m of [...byProp('og:image'), ...byName('twitter:image')]) {
    if (!existsInDist(m.content)) add('error', 'og-image-broken', route, m.content);
  }
  for (const l of link.filter((l) => ['manifest', 'apple-touch-icon', 'icon', 'shortcut icon'].includes(l.rel))) {
    if (!existsInDist(l.href)) add('error', 'icon-broken', route, `${l.rel} → ${l.href}`);
  }
  const broken = new Map();
  for (const tag of startTags(html)) {
    if (!/^<(?:a|link|img|script|source|video|track|iframe)\b/i.test(tag)) continue;
    const { href, src, poster } = attrsOf(tag);
    for (const raw of [href, src, poster]) {
      if (!raw) continue;
      linksChecked += 1;
      const address = raw.replace(/&#38;|&amp;/g, '&');
      const problem = linkProblem(address, file);
      if (problem) broken.set(address, problem);
    }
  }
  for (const [address, problem] of broken) add('error', problem, route, address);

  // --- Open Graph completeness (a 404 page has no URL to share) ----------
  for (const prop of ['og:title', 'og:description', 'og:url', 'og:type', 'og:image', 'og:locale', 'og:site_name']) {
    if (is404 && prop === 'og:url') continue;
    if (byProp(prop).length === 0) add('warn', 'og-missing', route, prop);
  }
  const ogLocale = byProp('og:locale')[0]?.content;
  if (ogLocale && !/^[a-z]{2}_[A-Z]{2}$/.test(ogLocale)) add('warn', 'og-locale-format', route, ogLocale);

  // --- JSON-LD -----------------------------------------------------------
  const types = [];
  for (const raw of jsonLd) {
    try {
      const data = JSON.parse(raw);
      const list = Array.isArray(data) ? data : [data];
      for (const d of list) {
        if (d['@context'] !== 'https://schema.org') add('warn', 'jsonld-context', route, String(d['@context']));
        // Either one entity per script, or a graph of entities sharing the context.
        const entities = Array.isArray(d['@graph']) ? d['@graph'] : [d];
        for (const entity of entities) {
          if (!entity['@type']) add('error', 'jsonld-no-type', route);
          types.push(entity['@type']);
        }
      }
    } catch (error) {
      add('error', 'jsonld-invalid', route, error.message);
    }
  }
  if (jsonLd.length === 0) add('warn', 'jsonld-missing', route);

  // --- body --------------------------------------------------------------
  const main = /<main[\s\S]*?<\/main>/.exec(html)?.[0] ?? html;
  const h1s = (main.match(/<h1[\s>]/g) ?? []).length;
  if (h1s !== 1) add('error', 'h1-count', route, `${h1s} h1 in <main>`);
  const imgsNoAlt = [...main.matchAll(/<img\b[^>]*>/g)].filter((m) => !/\salt=/.test(m[0])).length;
  if (imgsNoAlt > 0) add('error', 'img-no-alt', route, `${imgsNoAlt} images`);
  const afterH1 = main.slice(main.search(/<h1[\s>]/));
  const lead = text(/<p\b[^>]*>([\s\S]*?)<\/p>/.exec(afterH1)?.[1] ?? '');

  records.push({ route, lang, title, description, noindex, robots, types, lead, h1s });
}

// --- sitemap -----------------------------------------------------------------
const sitemapFile = path.join(DIST, 'sitemap-0.xml');
const sitemapRoutes = new Set();
if (!existsSync(sitemapFile)) add('error', 'sitemap-missing', '/sitemap-0.xml');
else {
  const xml = readFileSync(sitemapFile, 'utf8');
  for (const m of xml.matchAll(/<loc>([^<]+)<\/loc>/g)) {
    const loc = m[1];
    sitemapRoutes.add(pathInSite(loc) ?? loc);
    if (!existsInDist(loc)) add('error', 'sitemap-broken', loc, 'listed but not built');
  }
  for (const m of xml.matchAll(/<xhtml:link[^>]*href="([^"]+)"/g)) {
    if (!existsInDist(m[1])) add('error', 'sitemap-hreflang-broken', m[1]);
  }
  const withLastmod = (xml.match(/<lastmod>/g) ?? []).length;
  if (withLastmod === 0) add('warn', 'sitemap-no-lastmod', '/sitemap-0.xml', 'no <lastmod> on any entry');
  for (const r of records) {
    const indexable = !r.noindex && r.route !== '/404/';
    if (indexable && !sitemapRoutes.has(r.route)) add('error', 'sitemap-omits-page', r.route, 'indexable page not in sitemap');
    if (!indexable && sitemapRoutes.has(r.route)) add('error', 'sitemap-lists-noindex', r.route);
  }
}

// --- crawler files -----------------------------------------------------------
for (const f of ['robots.txt', 'sitemap-index.xml', 'llms.txt', 'llms-full.txt', 'llms-small.txt']) {
  if (!existsSync(path.join(DIST, f))) add('error', 'file-missing', `/${f}`);
}
if (existsSync(path.join(DIST, 'robots.txt'))) {
  const robots = readFileSync(path.join(DIST, 'robots.txt'), 'utf8');
  if (!/^Sitemap:\s*\S+/m.test(robots)) add('error', 'robots-no-sitemap', '/robots.txt');
}

// --- Markdown twins ------------------------------------------------------------
// MDX that src/pages/[...slug].md.ts did not turn into text: a component whose
// content is missing, an expression, an import. The API's twins are generated.
for (const r of records.filter((r) => !/^\/(zh-cn\/)?api\//.test(r.route) && r.route !== '/404/')) {
  const twin = path.join(DIST, `${r.route === '/' || r.route === '/zh-cn/' ? `${r.route}index` : r.route.slice(0, -1)}.md`);
  if (!existsSync(twin)) continue; // reported above
  const prose = readFileSync(twin, 'utf8').replace(/^\s*```[\s\S]*?^\s*```/gm, '');
  const left = /^\s*(?:import\s.*['"].*|\{\/\*.*|<\/?[A-Z]\w*.*)$|\\\{#[^\n]*|>\{[^\n]*\}</m.exec(prose);
  if (left) add('error', 'markdown-has-mdx', r.route, left[0].trim().slice(0, 80));
}

// --- report ------------------------------------------------------------------
const indexable = records.filter((r) => !r.noindex && r.route !== '/404/');
const zh = records.filter((r) => r.route.startsWith('/zh-cn/'));
console.log(`served from: ${HOME}  links checked: ${linksChecked}`);
console.log(`pages: ${records.length}  indexable: ${indexable.length}  noindex: ${records.length - indexable.length}  zh-cn: ${zh.length}  in sitemap: ${sitemapRoutes.size}`);
const typeCounts = {};
for (const r of records) for (const t of r.types) typeCounts[t] = (typeCounts[t] ?? 0) + 1;
console.log(`json-ld types: ${Object.entries(typeCounts).map(([k, v]) => `${k} ${v}`).join(', ') || 'none'}`);

const errors = issues.filter((i) => i.level === 'error');
const warns = issues.filter((i) => i.level === 'warn');
const grouped = (list) => {
  const byKind = new Map();
  for (const i of list) (byKind.get(i.kind) ?? byKind.set(i.kind, []).get(i.kind)).push(i);
  return byKind;
};
for (const [label, list] of [['errors', errors], ['warnings', warns]]) {
  console.log(`\n${label}: ${list.length}`);
  for (const [kind, items] of grouped(list)) {
    console.log(`  ${kind} ×${items.length}`);
    const shown = flags.has('--all') ? items : items.slice(0, 4);
    for (const i of shown) console.log(`      ${i.route}${i.detail ? `  ${i.detail}` : ''}`);
    if (shown.length < items.length) console.log(`      … ${items.length - shown.length} more (--all)`);
  }
}

if (flags.has('--pages')) {
  console.log('\npages:');
  for (const r of records) {
    console.log(`  ${r.noindex ? 'noindex ' : '        '}${r.lang?.padEnd(5)} ${r.route}  [${r.types.join(',')}]  ${r.title}`);
  }
}
if (flags.has('--leads')) {
  console.log('\nleads (English pages):');
  for (const r of records.filter((r) => r.lang === 'en' && !r.route.startsWith('/api/'))) {
    console.log(`\n  ${r.route}\n    title: ${r.title}\n    desc:  ${r.description}\n    lead:  ${r.lead.slice(0, 220)}${r.lead.length > 220 ? '…' : ''}`);
  }
}

process.exit(errors.length > 0 ? 1 : 0);
