// Where the site and the repository are on disk, for code that runs both in
// astro.config.mjs (a real file, so `import.meta.url` is its own path) and
// inside components at build time, where Astro has bundled the module into
// dist/.prerender/chunks/ and a path relative to `import.meta.url` points at
// nothing. Walking up to the directory that holds astro.config.mjs gives the
// same answer in both cases.
import { existsSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

function findSiteRoot() {
  let dir = path.dirname(fileURLToPath(import.meta.url));
  for (;;) {
    if (existsSync(path.join(dir, 'astro.config.mjs'))) return dir;
    const parent = path.dirname(dir);
    if (parent === dir) return process.cwd();
    dir = parent;
  }
}

/** The site directory (the one with astro.config.mjs and package.json). */
export const SITE_ROOT = findSiteRoot();

/** The repository root: pyproject.toml, src/cosmoebl, CHANGELOG.md. */
export const REPO_ROOT = path.dirname(SITE_ROOT);
