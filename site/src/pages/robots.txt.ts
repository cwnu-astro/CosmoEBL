// Everything is public and meant to be found, by search engines and by the
// crawlers behind AI assistants alike. The AI user agents are listed
// explicitly so that the intent is on record, even though `*` already covers
// them. Names as documented by each vendor (checked 2026-09).
//
// Crawlers read robots.txt at the root of a host only, so under GitHub Pages'
// /CosmoEBL/ this file is a statement, not a rule; it takes effect on a domain
// of the site's own.
import type { APIRoute } from 'astro';
import { publicUrl, withBase } from '../lib/base';

const AI_AGENTS = [
  // OpenAI: training, search, user-triggered
  'GPTBot',
  'OAI-SearchBot',
  'ChatGPT-User',
  // Anthropic
  'ClaudeBot',
  'Claude-SearchBot',
  'Claude-User',
  // Perplexity
  'PerplexityBot',
  'Perplexity-User',
  // Google's Gemini training token (not a crawler, but honoured here)
  'Google-Extended',
  // Others
  'Applebot-Extended',
  'Bytespider',
  'CCBot',
  'DuckAssistBot',
  'meta-externalagent',
];

export const GET: APIRoute = () => {
  const lines = [
    'User-agent: *',
    'Allow: /',
    // The search index fragments are for the site's own search box; nothing
    // there is a page.
    `Disallow: ${withBase('/pagefind/')}`,
    '',
    ...AI_AGENTS.flatMap((agent) => [`User-agent: ${agent}`, 'Allow: /', '']),
    `Sitemap: ${publicUrl('/sitemap-index.xml').href}`,
    '',
    '# Machine-readable overviews of this documentation:',
    `#   ${publicUrl('/llms.txt').href}`,
    `#   ${publicUrl('/llms-full.txt').href}`,
    '# Every page is also available as Markdown at <page>.md',
    '',
  ];
  return new Response(lines.join('\n'), { headers: { 'Content-Type': 'text/plain; charset=utf-8' } });
};
