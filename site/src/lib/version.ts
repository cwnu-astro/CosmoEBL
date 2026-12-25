// What the site says about the package's version, read once at build time from
// the places it is defined: `__version__` in src/cosmoebl/__init__.py
// (pyproject.toml declares the version dynamic and hatch reads the same line)
// and `requires-python` in pyproject.toml.
import { readFileSync } from 'node:fs';
import path from 'node:path';
import { REPO_ROOT } from '../../project-root.mjs';

function readFirst(file: string, pattern: RegExp, fallback: string): string {
  try {
    return pattern.exec(readFileSync(path.join(REPO_ROOT, file), 'utf8'))?.[1] ?? fallback;
  } catch {
    return fallback;
  }
}

export const PACKAGE_VERSION: string = readFirst(
  path.join('src', 'cosmoebl', '__init__.py'),
  /__version__\s*=\s*"([^"]+)"/,
  '0.0.0',
);

/** `>=3.11` as a reader would write it: `≥ 3.11`. */
export const PYTHON_REQUIREMENT: string = readFirst('pyproject.toml', /requires-python\s*=\s*"([^"]+)"/, '')
  .replace('>=', '≥ ')
  .trim();

/**
 * Whether this version is a final release (`0.1.0`), by PEP 440: any
 * development, alpha, beta or release-candidate suffix makes it a pre-release.
 * This describes the version format, not whether it has been uploaded to PyPI.
 */
export const IS_RELEASED: boolean = /^\d+(\.\d+)*(\.post\d+)?$/.test(PACKAGE_VERSION);
