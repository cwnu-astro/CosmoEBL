// Which pages to announce to the search engines behind IndexNow (Bing, which
// ChatGPT and Copilot search draw on, Yandex, Naver, Seznam) after a deploy.
//
// Prints the request body as one line of JSON, or nothing when no page changed.
// The CI docs job runs it on the build it is about to publish, while the
// sitemap that is online is still the previous one: a page is announced when
// its entry is new or carries another <lastmod>. `--all`, which a run started by
// hand uses, announces every page.
//
//   node scripts/indexnow.mjs [--all]

import { readdirSync, readFileSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const SITE = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
// The protocol's proof of ownership is a public file named after the key. It
// covers the addresses below its own directory, here the whole site.
const key = readdirSync(path.join(SITE, 'public'))
  .map((name) => /^([0-9a-f]{32})\.txt$/.exec(name)?.[1])
  .find(Boolean);
if (!key) throw new Error('public/ has no IndexNow key file (<32 hex digits>.txt).');

/** Address -> lastmod of every entry of a sitemap. */
const entries = (xml) =>
  new Map(
    [...xml.matchAll(/<url>([\s\S]*?)<\/url>/g)].map(([, entry]) => [
      /<loc>([^<]+)<\/loc>/.exec(entry)?.[1],
      /<lastmod>([^<]+)<\/lastmod>/.exec(entry)?.[1] ?? '',
    ]),
  );

const index = readFileSync(path.join(SITE, 'dist', 'sitemap-index.xml'), 'utf8');
const sitemaps = [...index.matchAll(/<loc>([^<]+)<\/loc>/g)].map((match) => match[1]);
const built = new Map();
const online = new Map();
for (const address of sitemaps) {
  for (const [url, date] of entries(readFileSync(path.join(SITE, 'dist', path.basename(address)), 'utf8'))) built.set(url, date);
  if (process.argv.includes('--all')) continue;
  const response = await fetch(address, { signal: AbortSignal.timeout(30_000) });
  if (response.ok) for (const [url, date] of entries(await response.text())) online.set(url, date);
  else if (response.status !== 404) throw new Error(`${address}: HTTP ${response.status}`);
}

const urlList = [...built].filter(([url, date]) => online.get(url) !== date).map(([url]) => url);
if (urlList.length > 0) {
  const home = new URL('./', sitemaps[0]);
  console.log(JSON.stringify({ host: home.host, key, keyLocation: new URL(`${key}.txt`, home).href, urlList }));
}
