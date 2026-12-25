// Where this build of the site is served from. GitHub Pages serves a project's
// site under the repository's name (/CosmoEBL/); a domain of its own, or a
// preview on this machine, serves it from the root. astro.config.mjs reads
// which from SITE_URL.
//
// Pages, project.mjs and sections.mjs write every link from the site's root
// (`/install/`) either way. The links in the pages' own text are completed by
// src/plugins/rehype-base-links.mjs; a component passes what it links to, loads
// or fetches through withBase(). `npm run seo` fails on a link that was missed.

/** '' at the root of a domain, '/CosmoEBL' on GitHub Pages. */
const BASE: string = import.meta.env.BASE_URL.replace(/\/$/, '');

/** A path written from the site's root, as this build serves it. A full URL or an `#anchor` comes back unchanged. */
export function withBase(href: string): string {
  return /^\/(?!\/)/.test(href) ? `${BASE}${href}` : href;
}

/** The reverse of withBase(): a path this build serves, written from the site's root. */
export function withoutBase(href: string): string {
  return BASE !== '' && href.startsWith(`${BASE}/`) ? href.slice(BASE.length) : href;
}

/** The public address of a path written from the site's root, for what is read outside the page: canonical and social links, robots.txt. */
export function publicUrl(path: string): URL {
  return new URL(withBase(path), import.meta.env.SITE);
}
