/** Check the built HTML, including aliases, against the source-checked contracts. */
import { readFileSync, readdirSync } from 'node:fs';
import path from 'node:path';
import { parse } from 'parse5';
import { fileURLToPath } from 'node:url';

const site = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const contracts = Object.assign({}, ...readdirSync(path.join(site, 'api-reference'))
  .filter((file) => file.endsWith('.json'))
  .map((file) => JSON.parse(readFileSync(path.join(site, 'api-reference', file), 'utf8'))));
const errors = [];
const counts = {};
function attr(node, name) { return node.attrs?.find((entry) => entry.name === name)?.value; }
function walk(node, visit) { visit(node); for (const child of node.childNodes ?? []) walk(child, visit); }
function text(node) { return node.nodeName === '#text' ? node.value : (node.childNodes ?? []).map(text).join(''); }
function find(node, predicate) { const results = []; walk(node, (item) => { if (predicate(item)) results.push(item); }); return results; }
function files(directory) { return readdirSync(directory, { withFileTypes: true }).flatMap((item) => item.isDirectory() ? files(path.join(directory, item.name)) : [path.join(directory, item.name)]); }

for (const [locale, root] of [['en', 'api/cosmoebl'], ['zh', 'zh-cn/api/cosmoebl']]) {
  const seen = new Set();
  let parameters = 0;
  const pages = files(path.join(site, 'dist', root)).filter((file) => file.endsWith('/index.html'));
  for (const file of pages) {
    const dom = parse(readFileSync(file, 'utf8'));
    const parts = find(dom, (node) => attr(node, 'data-api-canonical-path'));
    for (const part of parts) {
      const canonical = attr(part, 'data-api-canonical-path');
      const entry = contracts[canonical];
      if (!entry) { errors.push(`Unknown contract ${canonical}`); continue; }
      seen.add(canonical);
      const section = attr(part, 'data-pydocs-section');
      if (!section) {
        if (!text(part).trim()) errors.push(`Empty summary ${file}: ${canonical}`);
        continue;
      }
      const definitions = find(part, (node) => node.tagName === 'dt');
      const descriptions = find(part, (node) => node.tagName === 'dd');
      const expected = section === 'parameters' ? Object.keys(entry.parameters ?? {}) : (entry.returns?.items ?? [entry.returns]).map((item) => item?.name);
      const actual = definitions.map((node) => text(find(node, (item) => item.tagName === 'code')[0] ?? {}).replace(/^\*+/, ''));
      if (JSON.stringify(actual) !== JSON.stringify(expected)) errors.push(`${file}: ${canonical} ${section}: ${actual} != ${expected}`);
      const fields = section === 'parameters' ? Object.values(entry.parameters ?? {}) : (entry.returns?.items ?? [entry.returns]);
      if (descriptions.length !== expected.length || descriptions.some((node, i) => {
        const description = text(node).trim();
        const hasUnit = description.includes(locale === 'zh' ? '单位:' : 'Unit:');
        return !description || hasUnit !== (fields[i]?.unit !== '—');
      })) errors.push(`Incorrect descriptions/units ${canonical} ${section}`);
      if (definitions.some((node) => text(node).includes('[object Object]'))) errors.push(`Unrendered type/default ${canonical}`);
      if (section === 'parameters') parameters += definitions.length;
    }
    // No old theory sections or display equations remain in the API prose.
    if (find(dom, (node) => attr(node, 'class')?.split(' ').includes('katex-display')).length) errors.push(`Display equation remains in ${file}`);
  }
  const missing = Object.entries(contracts).filter(([key, entry]) => entry.parameters && !seen.has(key));
  for (const [key] of missing) errors.push(`Callable absent from ${locale} HTML: ${key}`);
  counts[locale] = { pages: pages.length, uniqueObjects: seen.size, renderedParametersIncludingAliases: parameters };
}
// The omission applies site-wide, including downloadable Markdown/text exports.
for (const file of files(path.join(site, 'dist')).filter((file) => /\.(html|md|txt)$/.test(file))) {
  const content = readFileSync(file, 'utf8');
  const plain = file.endsWith('.html') ? text(parse(content)) : content.replace(/\*/g, '');
  if (/单位\s*[:：]\s*不适用|Unit\s*:\s*not applicable/i.test(plain)) errors.push(`Inapplicable unit label remains in ${file}`);
}
console.log(JSON.stringify(counts, null, 2));
if (errors.length) { console.error(errors.join('\n')); process.exitCode = 1; }
else console.log('API coverage, parameter definitions, units and returns: passed.');
