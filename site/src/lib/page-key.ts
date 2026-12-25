// One stable key per documentation page, shared by everything that derives a
// file name from a page: the Open Graph image route (/og/<key>.png), the
// Markdown twin (/<key>.md) and the <head> that points at both.
//
// The two id conventions in play disagree at the roots: Starlight's route data
// gives the site root the id '' and a locale root 'zh-cn', while the content
// collection gives them 'index' and 'zh-cn'. Both are mapped here to 'index'
// and 'zh-cn/index'.

/** Locale directory names other than the root locale (see astro.config.mjs). */
const LOCALE_DIRS = ['zh-cn'];

export function pageKey(id: string): string {
  const clean = id.replace(/^\/+|\/+$/g, '');
  if (clean === '' || clean === 'index') return 'index';
  if (LOCALE_DIRS.includes(clean)) return `${clean}/index`;
  return clean;
}

/** The page's canonical path for a key: 'index' -> '/', 'zh-cn/index' -> '/zh-cn/'. */
export function pagePath(key: string): string {
  if (key === 'index') return '/';
  return `/${key.replace(/\/index$/, '')}/`;
}

/**
 * Where the Open Graph route (src/pages/og/) writes a key's image.
 * astro-og-canvas collapses a trailing `/index` segment, so 'zh-cn/index'
 * becomes /og/zh-cn.png while the site root stays /og/index.png.
 */
export function ogImagePath(key: string): string {
  if (key === 'index') return '/og/index.png';
  return `/og/${key.replace(/\/index$/, '')}.png`;
}

export function isHomeKey(key: string): boolean {
  return key === 'index' || LOCALE_DIRS.some((dir) => key === `${dir}/index`);
}
