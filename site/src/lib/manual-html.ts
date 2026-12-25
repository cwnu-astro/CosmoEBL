// The print view of the manual as one self-contained document
// (src/components/ManualPrint.astro renders it, scripts/manual-pdf.mjs prints it).
//
// Its chapters are site pages rendered one after another, and what works
// across a website breaks inside one PDF:
//
// - heading anchors repeat between pages (`#configuration`, `#outputs`), so a
//   page chapter's anchors get its key as a prefix: `tutorials--outputs`;
// - a link between pages names a URL the PDF does not have. A page or API
//   object the manual contains becomes a jump inside it; anything else (a
//   download, a page the manual leaves out) goes to the website when it has an
//   address of its own (SITE_URL) and is kept as plain text while it has not,
//   rather than printed as a link that leads nowhere;
// - the contents lists the sections of each page, but not the ones that only
//   work on screen (`ce-web-only`, hidden by the print rules in custom.css).
//
// The API chapter keeps its anchors: they are dotted object paths, unique
// across the package. A package page documents in full what it re-exports
// from its submodules, which the submodules' own pages document again; in
// print each object is documented once, where it is defined, and the
// package's member tables and every link to a re-export jump there.

export interface ManualChapter {
  /** The navigation id (sections.mjs): `install`, `api`. */
  key: string;
  /** Site path of the page without the locale (`/install/`), or the API root (`/api/cosmoebl/`). */
  path: string;
  kind: 'page' | 'api';
}

export interface ManualOptions {
  chapters: ManualChapter[];
  /** The site's own address without a trailing slash, or undefined while it has none. */
  site: string | undefined;
  /**
   * Re-exports to print only where they are defined: the dotted path a package
   * page documents an object at -> the path of its definition, which another
   * page of the API chapter documents.
   */
  reexports: Map<string, string>;
}

/** Anchor of a chapter. */
export const chapterAnchor = (key: string) => `ch-${key}`;
/** Anchor a page chapter gives one of its page's headings. */
export const sectionAnchor = (key: string, id: string) => `${key}--${id}`;
/** Anchor of an API module's heading. */
export const moduleAnchor = (dottedPath: string) => `mod-${dottedPath}`;

/** Locale directories in front of a page path (see astro.config.mjs). */
const LOCALE_PREFIX = /^\/zh-cn(?=\/|$)/;

const CHAPTER_OPEN = /<section\b[^>]*\bdata-chapter="([^"]+)"[^>]*>/g;
const WEB_ONLY_OPEN = /<div\b[^>]*\bclass="[^"]*\bce-web-only\b[^"]*"[^>]*>/g;
const ID = /\sid="([^"]+)"/;
/** Lines of code past which a listing may break across pages rather than move to the next one whole. */
const LONG_LISTING = 25;

function decodeAnchor(anchor: string): string {
  try {
    return decodeURIComponent(anchor);
  } catch {
    return anchor;
  }
}

/** End of the `<tag>` element whose content starts at `from`. */
function closing(html: string, from: number, tag: 'div' | 'section'): number {
  const pattern = new RegExp(`<(/?)${tag}\\b[^>]*>`, 'g');
  pattern.lastIndex = from;
  let depth = 1;
  for (let match = pattern.exec(html); match; match = pattern.exec(html)) {
    depth += match[1] ? -1 : 1;
    if (depth === 0) return match.index + match[0].length;
  }
  throw new Error(`ManualPrint: a <${tag}> is never closed`);
}

/** Ids of the elements inside `ce-web-only` blocks, which print as nothing. */
function idsOnScreenOnly(html: string): Set<string> {
  const ids = new Set<string>();
  for (const match of html.matchAll(WEB_ONLY_OPEN)) {
    const block = html.slice(match.index, closing(html, match.index + match[0].length, 'div'));
    for (const [, id] of block.matchAll(/\sid="([^"]+)"/g)) ids.add(id);
  }
  return ids;
}

/** The API chapter without the full documentation of the members in `paths` (starlight-pydocs' ObjectDoc). */
function dropMembers(html: string, paths: Set<string>): string {
  const open = /<section\b[^>]*\bdata-pydocs-path="([^"]+)"[^>]*>/g;
  let kept = '';
  let from = 0;
  for (let match = open.exec(html); match; match = open.exec(html)) {
    if (!paths.has(match[1])) continue;
    const end = closing(html, match.index + match[0].length, 'section');
    kept += html.slice(from, match.index);
    from = end;
    open.lastIndex = end;
  }
  return kept + html.slice(from);
}

/**
 * Gives a page chapter's anchors its prefix: the headings' ids and empty
 * `<span id>` anchors (the overview's `#citation`), and the in-page links to
 * them. Other ids are left alone: inline SVG refers to its markers by id.
 */
function prefixAnchors(html: string, key: string, own: Map<string, string>): string {
  const rename = (attributes: string) =>
    attributes.replace(ID, (_, id: string) => {
      const renamed = sectionAnchor(key, id);
      own.set(decodeAnchor(id), renamed);
      return ` id="${renamed}"`;
    });
  return html
    .replace(/<(h[1-6])\b([^>]*)>/g, (_, tag: string, attributes: string) => `<${tag}${rename(attributes)}>`)
    .replace(/<span\b([^>]*)><\/span>/g, (_, attributes: string) => `<span${rename(attributes)}></span>`)
    .replace(/(<a\b[^>]*?\shref=")#([^"]*)"/g, (whole, head: string, anchor: string) => {
      const renamed = own.get(decodeAnchor(anchor));
      return renamed ? `${head}#${renamed}"` : whole;
    });
}

/** Rewrites the rendered manual (cover, contents and chapters) into one document. */
export function rewriteManual(html: string, { chapters, site, reexports }: ManualOptions): string {
  /** The anchor an API object is printed at: its definition's, for a re-export (members included). */
  const defined = (anchor: string) => {
    for (const [path, definition] of reexports) {
      if (anchor === path || anchor.startsWith(`${path}.`)) return definition + anchor.slice(path.length);
    }
    return anchor;
  };

  const starts = [...html.matchAll(CHAPTER_OPEN)];
  const parts = [html.slice(0, starts[0]?.index ?? html.length)];
  /** Original heading id -> anchor in the manual, per page chapter. */
  const anchors = new Map<string, Map<string, string>>();
  starts.forEach((match, i) => {
    let part = html.slice(match.index, starts[i + 1]?.index ?? html.length);
    const chapter = chapters.find((candidate) => candidate.key === match[1]);
    if (chapter?.kind === 'page') {
      const own = new Map<string, string>();
      part = prefixAnchors(part, chapter.key, own);
      anchors.set(chapter.key, own);
    } else if (chapter?.kind === 'api') {
      part = dropMembers(part, new Set(reexports.keys())).replace(
        /(<a\b[^>]*?\shref=")#([^"]*)"/g,
        (_, head: string, anchor: string) => `${head}#${defined(decodeAnchor(anchor))}"`,
      );
    }
    parts.push(part);
  });
  let document = parts.join('');

  const hidden = idsOnScreenOnly(document);
  const ids = new Set([...document.matchAll(/\sid="([^"]+)"/g)].map(([, id]) => id));
  const printed = (id: string) => ids.has(id) && !hidden.has(id);

  /** The anchor a site path leads to inside the manual, if the manual has it. */
  const resolve = (href: string): string | undefined => {
    const url = new URL(href, 'https://manual.invalid');
    let pathname = url.pathname.replace(LOCALE_PREFIX, '') || '/';
    if (!pathname.endsWith('/')) pathname += '/';
    const hash = decodeAnchor(url.hash.slice(1));
    for (const chapter of chapters) {
      if (chapter.kind === 'api' && pathname.startsWith(chapter.path)) {
        const module = ['cosmoebl', ...pathname.slice(chapter.path.length).split('/').filter(Boolean)].join('.');
        if (hash && printed(defined(hash))) return defined(hash);
        return printed(moduleAnchor(module)) ? moduleAnchor(module) : undefined;
      }
      if (chapter.kind === 'page' && pathname === chapter.path) {
        const anchor = hash ? anchors.get(chapter.key)?.get(hash) : undefined;
        return anchor && printed(anchor) ? anchor : chapterAnchor(chapter.key);
      }
    }
    return undefined;
  };

  // Links into the site: `/install/`, `/zh-cn/api/cosmoebl/ebl/#...`, `/downloads/...`.
  document = document.replace(
    /<a\b([^>]*?)\shref="(\/(?!\/)[^"]*)"([^>]*)>([\s\S]*?)<\/a>/g,
    (_, before: string, href: string, after: string, inner: string) => {
      const anchor = resolve(href.replace(/&amp;/g, '&'));
      const attributes = (text: string) => text.replace(/\s(?:target|rel|download)(?![\w-])(?:="[^"]*")?/g, '');
      if (anchor) return `<a${attributes(before)} href="#${anchor}"${attributes(after)}>${inner}</a>`;
      if (site) return `<a${before} href="${site}${href}"${after}>${inner}</a>`;
      return `<span class="ce-manual__offline">${inner}</span>`;
    },
  );

  // The contents: an entry whose section is not printed goes, and a
  // third-level entry stays only to stand in for a second-level one that went
  // (the overview's citation and licence follow its on-screen test).
  document = document.replace(/<li\b[^>]*\bdata-toc-target="([^"]+)"[^>]*>[\s\S]*?<\/li>/g, (entry, target: string) => {
    if (!ids.has(target)) throw new Error(`ManualPrint: the contents lists #${target}, which no heading carries`);
    if (hidden.has(target)) return '';
    const parent = /\bdata-toc-parent="([^"]+)"/.exec(entry)?.[1];
    return parent && printed(parent) ? '' : entry;
  });

  return (
    document
      // Folded details print open; lazy images might not have loaded when Chrome prints.
      .replace(/<details(?=[\s>])/g, '<details open')
      .replace(/\sloading="lazy"/g, ' loading="eager"')
      // A listing longer than this may break across pages (ManualPrint.astro's print rules).
      .replace(/<figure class="frame\b([^"]*)"([\s\S]*?)<\/figure>/g, (frame, classes: string, rest: string) =>
        (rest.match(/class="ec-line\b/g)?.length ?? 0) > LONG_LISTING ? `<figure class="frame${classes} ce-manual__long"${rest}</figure>` : frame,
      )
  );
}
