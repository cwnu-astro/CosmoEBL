// Every documentation page is also served as Markdown at <path>.md, the
// convention agents and "copy page as Markdown" buttons have converged on
// (Vercel, Cloudflare and Mintlify docs all do this). Head.astro advertises
// it with <link rel="alternate" type="text/markdown">. starlight-pydocs does
// the same for the generated API pages on its own.
import type { APIRoute, GetStaticPaths } from 'astro';
import { getCollection } from 'astro:content';
import { publicUrl, withBase } from '../lib/base';
import { pageKey, pagePath } from '../lib/page-key';

export const getStaticPaths = (async () => {
  const entries = await getCollection('docs');
  return entries.map((entry) => ({ params: { slug: pageKey(entry.id) }, props: { entry } }));
}) satisfies GetStaticPaths;

/**
 * Drop MDX-only lines (imports and component tags, indented or not) that mean
 * nothing outside the build, and un-indent what the tabs wrapped so fenced
 * code stays fenced code rather than becoming an indented block.
 */
function plainMarkdown(body: string): string {
  return body
    .split('\n')
    .filter((line) => !/^\s*import\s.+\sfrom\s+['"]/.test(line))
    .filter((line) => !/^\s*<\/?[A-Z][\w.]*(\s[^>]*)?\/?>\s*$/.test(line))
    .map((line) => line.replace(/^ {4}(?=\S)/, ''))
    .join('\n')
    .replace(/\n{3,}/g, '\n\n')
    // The source writes links from the site's root; here they lead where the page's do.
    .replace(/(\]\(|\s(?:href|src)=")(\/[^)"\s]*)/g, (_, open: string, href: string) => `${open}${withBase(href)}`)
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
    '',
  ].join('\n');
  return new Response(header + plainMarkdown(entry.body ?? '') + '\n', {
    headers: { 'Content-Type': 'text/markdown; charset=utf-8' },
  });
};
