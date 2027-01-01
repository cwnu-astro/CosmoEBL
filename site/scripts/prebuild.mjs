// Runs scripts/prebuild.py with the same interpreter astro.config.mjs hands
// to starlight-pydocs, so one environment variable (COSMOEBL_PYTHON) steers
// both, then scripts/ssc-prefit.ts on what it wrote, and fetches the videos kept
// in a GitHub Release (scripts/fetch-video.mjs). Kept in JavaScript only so
// `npm run build` works from a clean shell.
import { spawnSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import path from 'node:path';
import { fetchVideos } from './fetch-video.mjs';

const here = path.dirname(fileURLToPath(import.meta.url));
const python =
  process.env.COSMOEBL_PYTHON ??
  (process.platform === 'win32' ? path.join(here, '..', '..', '.venv', 'Scripts', 'python.exe') : 'python3');

const result = spawnSync(python, [path.join(here, 'prebuild.py')], { stdio: 'inherit' });
if (result.error) {
  console.error(`prebuild: cannot run ${python}: ${result.error.message}`);
  console.error('prebuild: set COSMOEBL_PYTHON to an interpreter that has `build` installed (pip install build).');
  process.exit(1);
}
if (result.status !== 0) process.exit(result.status ?? 1);

// TypeScript straight from Node: type stripping is on by default from 22.18
// and behind this flag from 22.6, which .node-version's 22 covers.
const prefit = spawnSync(process.execPath, ['--experimental-strip-types', '--no-warnings', path.join(here, 'ssc-prefit.ts')], {
  stdio: 'inherit',
});
if (prefit.status !== 0) process.exit(prefit.status ?? 1);

await fetchVideos();
