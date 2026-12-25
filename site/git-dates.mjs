// When each page was first published and last changed, from git.
//
// Feeds the sitemap's <lastmod> and the datePublished / dateModified of the
// JSON-LD on every page. Search engines use lastmod only if it is reliably
// accurate, so the dates come from commits, not from the build clock, and are
// omitted entirely when the history is not there to read: no git, or a
// shallow clone whose only commit would date every page to the last deploy.
//
// One `git log` for the whole repository, parsed once per process, instead of
// one subprocess per page.
import { execFileSync } from 'node:child_process';
import { REPO_ROOT } from './project-root.mjs';

/** Where the pages come from, relative to the repository root. */
const TRACKED = ['site/src/content/docs', 'src/cosmoebl', 'CHANGELOG.md'];

/** @type {Map<string, { published: Date, modified: Date }> | undefined} */
let dates;

function git(args) {
  return execFileSync('git', args, { cwd: REPO_ROOT, encoding: 'utf8', maxBuffer: 64 * 1024 * 1024 }).trim();
}

function load() {
  if (dates) return dates;
  dates = new Map();
  try {
    if (git(['rev-parse', '--is-shallow-repository']) === 'true') return dates;
    // Newest commit first; a record's "modified" is the first date seen for
    // the file, "published" the last. Committer dates, as Starlight's own
    // "last updated" uses, so the two never disagree on a page.
    const log = git(['log', '--format=%x01%cI', '--name-only', '--diff-filter=AMR', '--', ...TRACKED]);
    let current;
    for (const line of log.split('\n')) {
      if (line.startsWith('\x01')) {
        current = new Date(line.slice(1));
        continue;
      }
      const file = line.trim();
      if (!file || !current) continue;
      const record = dates.get(file);
      if (record) record.published = current;
      else dates.set(file, { published: current, modified: current });
    }
  } catch {
    // No git on this machine or in this build environment: the pages simply
    // carry no dates, which is better than wrong ones.
  }
  return dates;
}

/** Repository-relative files a page is rendered from; the first that exists in git is the one. */
function sourcesFor(key) {
  const api = /^(zh-cn\/)?api\/cosmoebl(?:\/(.*))?$/.exec(key);
  if (api) {
    const [, zh, module = ''] = api;
    const files =
      module === '' ? ['src/cosmoebl/__init__.py'] : [`src/cosmoebl/${module}.py`, `src/cosmoebl/${module}/__init__.py`];
    // A Chinese API page changes with its translations too (scripts/api_zh.py).
    if (zh) files.push(`site/api-zh-cn/${module === '' ? 'cosmoebl' : module.split('/')[0]}.yaml`);
    return files;
  }
  const base = `site/src/content/docs/${key}`;
  const files = [`${base}.md`, `${base}.mdx`, `${base}/index.md`, `${base}/index.mdx`];
  if (/(^|\/)project\/changelog$/.test(key)) files.push('CHANGELOG.md');
  return files;
}

/**
 * Dates for a page key as page-key.ts defines keys ('index', 'zh-cn/index',
 * 'how-to/fetch-data', 'api/cosmoebl/ebl'). `undefined` when unknown.
 * The changelog page takes the later of its own file and CHANGELOG.md.
 * @returns {{ published: Date, modified: Date } | undefined}
 */
export function datesForKey(key) {
  const found = sourcesFor(key)
    .map((file) => load().get(file))
    .filter((record) => record !== undefined);
  if (found.length === 0) return undefined;
  return {
    published: new Date(Math.min(...found.map((r) => r.published.getTime()))),
    modified: new Date(Math.max(...found.map((r) => r.modified.getTime()))),
  };
}

/** The key for a URL path: '/' -> 'index', '/zh-cn/' -> 'zh-cn/index', '/how-to/x/' -> 'how-to/x'. */
export function keyForPath(pathname) {
  const clean = pathname.replace(/^\/+|\/+$/g, '');
  if (clean === '') return 'index';
  if (/^[a-z]{2}(-[a-z]{2})?$/.test(clean)) return `${clean}/index`;
  return clean;
}
