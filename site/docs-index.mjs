// Which pages exist in which language, read from the content directory.
//
// Starlight renders every English page under /zh-cn/ as well, as a fallback
// with a notice, when no translation exists. Those fallback pages are useful
// to a reader who arrived on the Chinese site, but to a search engine they are
// the English page a second time under a Chinese URL. Everything that tells
// crawlers about the site (the sitemap, hreflang, the noindex meta) therefore
// needs to know whether a translation is real, and this is the one place that
// answers. It reads the file system rather than `astro:content` so that
// astro.config.mjs (where the sitemap is configured) can use it too.
import { readdirSync, statSync } from 'node:fs';
import path from 'node:path';
import { SITE_ROOT } from './project-root.mjs';

const DOCS = path.join(SITE_ROOT, 'src', 'content', 'docs');

/** Locale directories other than the root locale; keep in step with astro.config.mjs. */
export const LOCALE_DIRS = ['zh-cn'];

/** @type {Set<string> | undefined} */
let ids;

/**
 * Content collection ids of every page: 'how-to/fetch-data', 'how-to' (for
 * how-to/index.mdx), 'index' (the root page), 'zh-cn' (the Chinese root).
 */
export function contentIds() {
  if (ids) return ids;
  ids = new Set();
  const walk = (dir) => {
    for (const name of readdirSync(dir)) {
      const full = path.join(dir, name);
      if (statSync(full).isDirectory()) walk(full);
      else if (/\.mdx?$/.test(name)) {
        const rel = path.relative(DOCS, full).split(path.sep).join('/').replace(/\.mdx?$/, '');
        ids.add(rel === 'index' ? 'index' : rel.replace(/\/index$/, ''));
      }
    }
  };
  walk(DOCS);
  return ids;
}

/** The collection id for a page key as page-key.ts defines keys ('zh-cn/index' -> 'zh-cn'). */
function idForKey(key) {
  return key === 'index' ? 'index' : key.replace(/\/index$/, '');
}

/** The key with any locale prefix removed: 'zh-cn/how-to/fetch-data' -> 'how-to/fetch-data'. */
export function stripLocale(key) {
  for (const dir of LOCALE_DIRS) {
    if (key === `${dir}/index`) return 'index';
    if (key.startsWith(`${dir}/`)) return key.slice(dir.length + 1);
  }
  return key;
}

/** True for a key or path under the API reference ('api/cosmoebl/ebl'), locale removed. */
const isApiKey = (base) => base === 'api' || base.startsWith('api/');

/**
 * True when a page has content written in that locale ('root' for English).
 * API pages are injected by starlight-pydocs, outside the collection, in
 * English and in Chinese alike (astro.config.mjs).
 */
export function existsInLocale(key, locale) {
  const base = stripLocale(key);
  if (isApiKey(base)) return true;
  if (locale === 'root') return contentIds().has(idForKey(base));
  return contentIds().has(idForKey(base === 'index' ? `${locale}/index` : `${locale}/${base}`));
}

/**
 * A root-relative link as a page in `locale` should write it: '/science/' on a
 * Chinese page becomes '/zh-cn/science/'. Pages link to each other by their
 * English paths, and Starlight serves every English page under the locale
 * prefix too (translated, or as a fallback), so the localized link reaches the
 * same page without switching the interface back to English; the API
 * reference has a Chinese copy of its own. Links with no page under the
 * prefix (files such as /llms.txt) and links that already carry a locale come
 * back unchanged.
 */
export function localizeHref(href, locale) {
  if (!locale || locale === 'root' || !href.startsWith('/') || href.startsWith('//')) return href;
  const [, pathname, rest] = /^([^?#]*)(.*)$/s.exec(href);
  const clean = pathname.replace(/^\/+|\/+$/g, '');
  if (LOCALE_DIRS.some((d) => clean === d || clean.startsWith(`${d}/`))) return href;
  if (!isApiKey(clean) && !contentIds().has(clean === '' ? 'index' : clean)) return href;
  return `/${locale}${pathname}${rest}`;
}

/**
 * True for a URL path that Starlight serves only as a fallback: a locale
 * prefix in front of a page that has no translation. '/zh-cn/how-to/fetch-data/'
 * is one while the Chinese how-to guides are unwritten.
 */
export function isFallbackPath(pathname) {
  const clean = pathname.replace(/^\/+|\/+$/g, '');
  const dir = LOCALE_DIRS.find((d) => clean === d || clean.startsWith(`${d}/`));
  if (!dir) return false;
  const key = clean === dir ? `${dir}/index` : clean;
  return !existsInLocale(key, dir);
}
