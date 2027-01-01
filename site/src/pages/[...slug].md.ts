// Every documentation page is also served as Markdown at <path>.md, the
// convention agents and "copy page as Markdown" buttons have converged on
// (Vercel, Cloudflare and Mintlify docs all do this). Head.astro advertises
// it with <link rel="alternate" type="text/markdown">. starlight-pydocs does
// the same for the generated API pages on its own.
import type { APIRoute, GetStaticPaths } from 'astro';
import { getCollection } from 'astro:content';
import { publicUrl } from '../lib/base';
import { authors, bibtex, links, whereIn } from '../lib/citation';
import { isHomeKey, pageKey, pagePath } from '../lib/page-key';
import { DATA_PRODUCTS, FUNDING, PAPER, VIDEO } from '../../project.mjs';
import license from '../../../LICENSE?raw';

export const getStaticPaths = (async () => {
  const entries = await getCollection('docs');
  return entries.map((entry) => ({ params: { slug: pageKey(entry.id) }, props: { entry } }));
}) satisfies GetStaticPaths;

type Lang = 'en' | 'zh-CN';
const text = (value: string | { en?: string; 'zh-CN'?: string } | null, lang: Lang) =>
  value === null || typeof value === 'string' ? value : (value[lang] ?? value.en ?? null);

function citation(form: string, lang: Lang): string {
  if (form === 'bibtex') return ['```bibtex', bibtex, '```'].join('\n');
  const zh = lang === 'zh-CN';
  const where = whereIn(lang);
  const reference = `${authors} ${PAPER.year}, *${PAPER.title.en}*,${where ? ` ${where}` : ''}`;
  const addresses = links.map((link) => `[${link.label}](${link.href})`).join(', ');
  return `${zh ? '如在研究中使用 CosmoEBL，请引用：' : 'If you use CosmoEBL in your research, please cite '}${reference} ${addresses}${zh ? '。' : '.'}`;
}

function dataProducts(lang: Lang): string {
  return DATA_PRODUCTS.filter((product) => product.href)
    .map((product) => {
      const facts = [product.format, product.size].filter(Boolean).join(', ');
      return `- **${text(product.title, lang)}**: [${product.filename}](${product.href}) (${facts}). ${text(product.description, lang)}`;
    })
    .join('\n');
}

const MANUALS = [
  '- [CosmoEBL User Manual (PDF, English)](/downloads/CosmoEBL-User-Manual-en.pdf)',
  '- [CosmoEBL 使用说明书 (PDF, 简体中文)](/downloads/CosmoEBL-User-Manual-zh.pdf)',
].join('\n');

/** The components whose content a reader of the text needs, as Markdown. The others are interactive or pictures and are left out. */
function component(name: string, attributes: string, lang: Lang): string {
  if (name === 'Citation') return citation(/form="(\w+)"/.exec(attributes)?.[1] ?? 'sentence', lang);
  if (name === 'DataProducts') return dataProducts(lang);
  if (name === 'ManualDownload') return MANUALS;
  return '';
}

/**
 * The page's MDX as plain Markdown: components become the text they show,
 * imports, comments, layout tags and heading anchors go. Code blocks are left
 * as they are. `npm run seo` fails when MDX is left in a twin.
 */
function plainMarkdown(body: string, lang: Lang): string {
  let fenced = false;
  return body
    .split('\n')
    .flatMap((line) => {
      if (/^\s*```/.test(line)) fenced = !fenced;
      else if (!fenced) {
        if (/^\s*import\s(?:.+\sfrom\s+)?['"]/.test(line)) return [];
        if (/^\s*\{\/\*.*\*\/\}\s*$/.test(line)) return [];
        if (/^\s*(?:<\/?(?:div|section|span|figure)\b[^>]*>\s*)+$/.test(line)) return [];
        const tag = /^\s*<\/?([A-Z][\w.]*)(\s[^>]*)?\/?>\s*$/.exec(line);
        if (tag) return [component(tag[1], tag[2] ?? '', lang)];
        if (/^<pre\b[^>]*>\{license\}<\/pre>$/.test(line)) return ['```text', license.trim(), '```'];
        if (/^<p>\{FUNDING\b.*\}<\/p>$/.test(line)) return [FUNDING[lang]];
        return [line.replace(/\s*\\\{#[a-z0-9-]+\\?\}\s*$/, '')];
      }
      return [line];
    })
    .join('\n')
    .replace(/\n{3,}/g, '\n\n')
    // The source writes links from the site's root; a file read on its own needs the whole address.
    .replace(/(\]\(|\s(?:href|src)=")(\/[^)"\s]*)/g, (_, open: string, href: string) => `${open}${publicUrl(href).href}`)
    .trim();
}

export const GET: APIRoute = ({ props }) => {
  const { entry } = props as { entry: Awaited<ReturnType<typeof getCollection<'docs'>>>[number] };
  const canonical = publicUrl(pagePath(pageKey(entry.id))).href;
  const lang = entry.id === 'zh-cn' || entry.id.startsWith('zh-cn/') ? 'zh-CN' : 'en';
  const header = [
    `# ${entry.data.title}`,
    '',
    entry.data.description ? `${entry.data.description}\n` : '',
    `> Source: CosmoEBL documentation, ${canonical} (language: ${lang}; every page has a Markdown twin at <page>.md)`,
    '',
    // The home page shows the video in its hero, which is not in the page's MDX.
    ...(VIDEO && isHomeKey(pageKey(entry.id))
      ? [
          lang === 'zh-CN'
            ? `视频介绍（英文，${VIDEO.duration}）：${publicUrl(VIDEO.file).href}`
            : `Video introduction (English, ${VIDEO.duration}): ${publicUrl(VIDEO.file).href}`,
          '',
        ]
      : []),
    '',
  ].join('\n');
  return new Response(header + plainMarkdown(entry.body ?? '', lang) + '\n', {
    headers: { 'Content-Type': 'text/markdown; charset=utf-8' },
  });
};
