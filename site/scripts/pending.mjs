// Runs after every build (`postbuild` in package.json) and lists what the
// site is still waiting for: the slots in project.mjs the authors have not
// filled yet, and a PDF manual printed from older pages than these. It only
// reports; an empty slot shows as "in preparation" on the page (a video is left
// out) and is not an error while those materials do not exist.
import { spawnSync } from 'node:child_process';
import { existsSync, readFileSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { DATA_PRODUCTS, PAPER, REPO_IS_PUBLIC, TUTORIAL_VIDEO, VIDEO } from '../project.mjs';
import { MANUAL_RECORD, manualFingerprint } from './manual-sources.mjs';

const here = path.dirname(fileURLToPath(import.meta.url));
const pending = [];
if (!VIDEO) pending.push('the video introduction (VIDEO in project.mjs)');
if (!TUTORIAL_VIDEO) pending.push('the usage tutorial video (TUTORIAL_VIDEO in project.mjs)');
const empty = DATA_PRODUCTS.filter((product) => !product.title).map((product) => product.id);
if (empty.length > 0) pending.push(`data products ${empty.join(', ')} (DATA_PRODUCTS in project.mjs)`);
if (!PAPER.journal)
  pending.push('the published reference of the paper (PAPER in project.mjs): it gives ' + (PAPER.arxiv ? `arXiv:${PAPER.arxiv}` : '"in preparation"'));
if (!REPO_IS_PUBLIC) pending.push('no page links to the repository (REPO_IS_PUBLIC in project.mjs)');

const record = existsSync(MANUAL_RECORD) ? JSON.parse(readFileSync(MANUAL_RECORD, 'utf8')) : null;
if (!record) pending.push('the PDF manual has never been printed: run `npm run manual`');
else if (record.fingerprint !== manualFingerprint()) {
  if (record.sourceFiles) {
    pending.push(`the supplied PDF manuals were updated on ${record.updatedAt.slice(0, 10)}; check them against the current website sources`);
  } else {
    pending.push(`the PDF manual was printed (${record.printed.slice(0, 10)}) from older pages: run \`npm run manual\``);
  }
}

// Docstrings changed or added since they were translated show in English on
// the Chinese API pages. The same interpreter prebuild.mjs uses; without one,
// the report just leaves this out.
const python =
  process.env.COSMOEBL_PYTHON ??
  (process.platform === 'win32' ? path.join(here, '..', '..', '.venv', 'Scripts', 'python.exe') : 'python3');
const translations = spawnSync(python, [path.join(here, 'api_zh.py'), 'check', '--summary'], { encoding: 'utf8' });
if (translations.status === 0 && translations.stdout.trim()) pending.push(translations.stdout.trim());

if (pending.length > 0) {
  console.log('\nStill to come:');
  for (const item of pending) console.log(`  - ${item}`);
}
