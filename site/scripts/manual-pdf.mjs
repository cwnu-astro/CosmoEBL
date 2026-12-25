// Prints the user manual to PDF, in English and Chinese, from this site's own
// pages, so the PDF says exactly what the web says:
//
//   npm run manual
//
// 1. builds the site once more with the print views switched on
//    (COSMOEBL_PRINT=1, src/pages/print/) into .manual-build/;
// 2. serves that directory on a free local port;
// 3. prints /print/manual/ and /zh-cn/print/manual/ with headless Chrome,
//    reads from each PDF the page every entry of the contents landed on,
//    writes those numbers into the built page and prints it again, until a
//    print agrees with the numbers it was given (twice, unless filling them
//    in moved something);
// 4. writes public/downloads/CosmoEBL-User-Manual-{en,zh}.pdf and, beside
//    them, manual.json with the fingerprint of the sources
//    (scripts/manual-sources.mjs), which every later build checks.
//
// The PDFs are committed, so building the site needs no browser. Run
// `npm run prebuild` first if src/generated/ or public/lab/ is missing.
// Chrome is found at its standard install path, or set CHROME.
//
// Since 2026-12-01 the published PDFs are the author's own LaTeX manuals
// (manual.json then lists them under sourceFiles). This script refuses to
// overwrite those unless run as `npm run manual -- --replace-supplied`.
import { spawn, spawnSync } from 'node:child_process';
import { createReadStream, existsSync, mkdtempSync, readFileSync, rmSync, statSync, writeFileSync } from 'node:fs';
import { createServer } from 'node:http';
import os from 'node:os';
import path from 'node:path';
import { SITE_ROOT } from '../project-root.mjs';
import { MANUAL_RECORD, manualFingerprint } from './manual-sources.mjs';

const OUT = path.join(SITE_ROOT, '.manual-build');
const DOWNLOADS = path.join(SITE_ROOT, 'public', 'downloads');
const MANUALS = [
  { route: '/print/manual/', file: 'CosmoEBL-User-Manual-en.pdf' },
  { route: '/zh-cn/print/manual/', file: 'CosmoEBL-User-Manual-zh.pdf' },
];
const TYPES = {
  '.html': 'text/html; charset=utf-8',
  '.css': 'text/css',
  '.js': 'text/javascript',
  '.mjs': 'text/javascript',
  '.json': 'application/json',
  '.svg': 'image/svg+xml',
  '.png': 'image/png',
  '.woff2': 'font/woff2',
  '.woff': 'font/woff',
  '.ttf': 'font/ttf',
  '.pdf': 'application/pdf',
};

function findChrome() {
  const candidates = [
    process.env.CHROME,
    'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe',
    'C:\\Program Files (x86)\\Google\\Chrome\\Application\\chrome.exe',
    '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
    '/usr/bin/google-chrome',
    '/usr/bin/chromium',
  ].filter(Boolean);
  const found = candidates.find((candidate) => existsSync(candidate));
  if (!found) throw new Error('manual-pdf: Chrome not found; set CHROME to its executable.');
  return found;
}

/** A static file server over the build, closed when the printing is done. */
function serve(root) {
  const server = createServer((request, response) => {
    let pathname = decodeURIComponent(new URL(request.url, 'http://localhost').pathname);
    if (pathname.endsWith('/')) pathname += 'index.html';
    const file = path.join(root, pathname);
    if (!file.startsWith(root) || !existsSync(file) || !statSync(file).isFile()) {
      response.writeHead(404).end();
      return;
    }
    response.writeHead(200, { 'content-type': TYPES[path.extname(file)] ?? 'application/octet-stream' });
    createReadStream(file).pipe(response);
  });
  return new Promise((resolve) => server.listen(0, '127.0.0.1', () => resolve(server)));
}

/** Headless Chrome, one process per PDF, in a throwaway profile; resolves when it exits. */
function print(chrome, url, target) {
  const profile = mkdtempSync(path.join(os.tmpdir(), 'cosmoebl-manual-'));
  const args = [
    '--headless',
    '--disable-gpu',
    '--no-first-run',
    '--no-default-browser-check',
    `--user-data-dir=${profile}`,
    '--run-all-compositor-stages-before-draw',
    // Time for the web fonts and KaTeX's fonts to arrive before printing.
    '--virtual-time-budget=20000',
    '--no-pdf-header-footer',
    '--generate-pdf-document-outline',
    `--print-to-pdf=${target}`,
    url,
  ];
  return new Promise((resolve, reject) => {
    const child = spawn(chrome, args, { stdio: 'ignore' });
    const timer = setTimeout(() => child.kill(), 300_000);
    child.on('error', reject);
    child.on('exit', (code) => {
      clearTimeout(timer);
      rmSync(profile, { recursive: true, force: true });
      code === 0 && existsSync(target) ? resolve() : reject(new Error(`Chrome exited with ${code} for ${url}`));
    });
  });
}

/**
 * The page, from 1, of every named destination in a PDF Chrome printed: the
 * targets of the document's internal links, the contents' among them.
 *
 * Chrome (Skia) writes a classic cross-reference table, plain object
 * dictionaries and the destinations as one `/Dests` dictionary in the catalog,
 * which is all this reads. Anything else is reported rather than guessed at.
 */
function destinationPages(file) {
  const pdf = readFileSync(file).toString('latin1');
  const fail = (what) => {
    throw new Error(`manual-pdf: cannot read the page numbers from ${path.basename(file)} (${what})`);
  };
  const xref = Number(/startxref\s+(\d+)\s+%%EOF\s*$/.exec(pdf)?.[1] ?? fail('no startxref'));
  if (!pdf.startsWith('xref', xref)) fail('no cross-reference table');
  const offsets = new Map();
  const table = /\s*(\d+) (\d+)\s*\n((?:\d{10} \d{5} [nf]\s*\n?)+)/y;
  table.lastIndex = xref + 'xref'.length;
  for (let section = table.exec(pdf); section; section = table.exec(pdf)) {
    [...section[3].matchAll(/(\d{10}) \d{5} ([nf])/g)].forEach(([, offset, kind], i) => {
      if (kind === 'n') offsets.set(Number(section[1]) + i, Number(offset));
    });
  }
  const object = (number) => {
    const start = offsets.get(Number(number)) ?? fail(`no object ${number}`);
    return pdf.slice(start, pdf.indexOf('endobj', start));
  };
  const trailer = pdf.slice(pdf.indexOf('trailer', xref));
  const catalog = object(/\/Root (\d+) 0 R/.exec(trailer)?.[1] ?? fail('no catalog'));
  const order = [];
  const walk = (number) => {
    const node = object(number);
    if (!/\/Type\s*\/Pages\b/.test(node)) return void order.push(number);
    for (const [, kid] of (/\/Kids\s*\[([^\]]*)\]/.exec(node)?.[1] ?? '').matchAll(/(\d+) 0 R/g)) walk(Number(kid));
  };
  walk(Number(/\/Pages (\d+) 0 R/.exec(catalog)?.[1] ?? fail('no page tree')));
  const pageOf = new Map(order.map((number, i) => [number, i + 1]));
  const pages = new Map();
  const dests = /\/Dests (\d+) 0 R/.exec(catalog)?.[1];
  if (dests === undefined) return pages;
  // A name escapes the bytes outside its regular characters as #xx, and
  // Chrome names a destination by its URL fragment: `环境` is %E7%8E%AF%E5%A2%83.
  const name = (raw) => {
    const fragment = Buffer.from(raw.replace(/#([0-9A-Fa-f]{2})/g, (_, hex) => String.fromCharCode(parseInt(hex, 16))), 'latin1').toString('utf8');
    try {
      return decodeURIComponent(fragment);
    } catch {
      return fragment;
    }
  };
  for (const [, raw, target] of object(dests).matchAll(/\/((?:[^\s/[\]<>(){}%#]|#[0-9A-Fa-f]{2})+)\s*\[\s*(\d+) 0 R/g)) {
    pages.set(name(raw), pageOf.get(Number(target)));
  }
  return pages;
}

const decodeEntities = (text) =>
  text.replace(/&(?:#(\d+)|#x([0-9a-f]+)|(amp|lt|gt|quot));/gi, (_, dec, hex, named) =>
    dec ? String.fromCodePoint(Number(dec)) : hex ? String.fromCodePoint(parseInt(hex, 16)) : { amp: '&', lt: '<', gt: '>', quot: '"' }[named.toLowerCase()],
  );

/** The contents' page-number slots in a built print view (ManualPrint.astro). */
const PAGE_SLOT = /(<span\b[^>]*\bdata-toc-page="([^"]+)"[^>]*>)[^<]*(<\/span>)/g;

/** The built print view with the contents' page numbers written in. */
const withPageNumbers = (html, pages) =>
  html.replace(PAGE_SLOT, (_, open, target, close) => `${open}${pages.get(decodeEntities(target)) ?? ''}${close}`);

/** In-document links of a built print view whose target no element carries. */
function danglingLinks(html) {
  const ids = new Set([...html.matchAll(/\sid="([^"]+)"/g)].map(([, id]) => decodeEntities(id)));
  const links = [...html.matchAll(/<a\b[^>]*?\shref="#([^"]+)"/g)].map(([, href]) => decodeEntities(href));
  return [...new Set(links.filter((href) => !ids.has(href)))];
}

/** Prints one manual until the page numbers its contents gives are where its sections landed. */
async function printManual(chrome, port, manual) {
  const page = path.join(OUT, ...manual.route.split('/').filter(Boolean), 'index.html');
  const html = readFileSync(page, 'utf8');
  const target = path.join(DOWNLOADS, manual.file);
  const dangling = danglingLinks(html);
  if (dangling.length > 0) {
    console.warn(`manual-pdf: ${manual.file}: ${dangling.length} link(s) inside the manual lead nowhere: ${dangling.slice(0, 8).join(', ')}`);
  }
  const targets = [...html.matchAll(PAGE_SLOT)].map(([, , slot]) => decodeEntities(slot));
  let pages = new Map();
  for (let pass = 1; ; pass++) {
    writeFileSync(page, withPageNumbers(html, pages));
    await print(chrome, `http://127.0.0.1:${port}${manual.route}`, target);
    let printed;
    try {
      printed = destinationPages(target);
    } catch (error) {
      console.warn(`${error.message}; its contents has no page numbers`);
      return;
    }
    if (targets.every((slot) => printed.get(slot) === pages.get(slot))) break;
    if (pass === 3) {
      console.warn(`manual-pdf: ${manual.file}: the contents' page numbers still moved after ${pass} prints`);
      break;
    }
    pages = printed;
  }
  const missing = targets.filter((slot) => pages.get(slot) === undefined);
  if (missing.length > 0) console.warn(`manual-pdf: ${manual.file}: no page for ${missing.join(', ')}`);
}

const record = existsSync(MANUAL_RECORD) ? JSON.parse(readFileSync(MANUAL_RECORD, 'utf8')) : null;
if (record?.sourceFiles && !process.argv.includes('--replace-supplied')) {
  console.error(
    'manual-pdf: public/downloads/ holds the author-supplied PDF manuals (manual.json, sourceFiles); ' +
      'printing would overwrite them. Run `npm run manual -- --replace-supplied` to replace them with the web print.',
  );
  process.exit(1);
}

const build = spawnSync(process.execPath, [path.join(SITE_ROOT, 'node_modules', 'astro', 'bin', 'astro.mjs'), 'build', '--outDir', OUT], {
  cwd: SITE_ROOT,
  stdio: 'inherit',
  env: { ...process.env, COSMOEBL_PRINT: '1' },
});
if (build.status !== 0) process.exit(build.status ?? 1);

const chrome = findChrome();
const server = await serve(OUT);
try {
  const { port } = server.address();
  for (const manual of MANUALS) {
    const target = path.join(DOWNLOADS, manual.file);
    await printManual(chrome, port, manual);
    console.log(`manual-pdf: ${path.relative(SITE_ROOT, target)} (${(statSync(target).size / 1024 / 1024).toFixed(2)} MB)`);
  }
  writeFileSync(
    MANUAL_RECORD,
    `${JSON.stringify({ fingerprint: manualFingerprint(), printed: new Date().toISOString() }, null, 2)}\n`,
  );
} finally {
  server.close();
  rmSync(OUT, { recursive: true, force: true });
}
