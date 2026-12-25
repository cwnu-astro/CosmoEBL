// One Open Graph image per page, rendered at build time: the documentation
// pages from the content collection and the API pages starlight-pydocs
// generates. Head.astro points og:image at /og/<page key>.png.
import { getCollection } from 'astro:content';
import { OGImageRoute } from 'astro-og-canvas';
import { listPydocsPages } from 'starlight-pydocs/pages';
import pydocs from 'virtual:starlight-pydocs/context';
import { pageKey } from '../../lib/page-key';

const entries = await getCollection('docs');

const pages = Object.fromEntries(
  entries.map((entry) => [
    pageKey(entry.id),
    {
      title: entry.data.title,
      description: entry.data.description ?? '',
      lang: entry.id.startsWith('zh-cn/') ? 'zh-CN' : 'en',
    },
  ]),
);

// The API pages' slugs already carry the site base ('api/cosmoebl/ebl',
// 'zh-cn/api/cosmoebl/ebl'), the same key Head.astro derives from their route id.
for (const page of await listPydocsPages(pydocs)) {
  pages[page.slug] = {
    title: page.title,
    description: page.description,
    lang: page.slug.startsWith('zh-cn/') ? 'zh-CN' : 'en',
  };
}

export const { getStaticPaths, GET } = await OGImageRoute({
  pages,
  getImageOptions: (_path, page) => ({
    title: page.title,
    description: page.description,
    // Graphite night sky, Cherenkov-blue rule on the leading edge: the site palette.
    bgGradient: [
      [12, 20, 27],
      [16, 48, 60],
    ],
    border: { color: [78, 195, 224], width: 14, side: 'inline-start' },
    padding: 72,
    font: {
      title: {
        size: page.lang === 'zh-CN' ? 64 : 72,
        lineHeight: 1.15,
        weight: 'SemiBold',
        color: [232, 240, 244],
        families: ['STIX Two Text', 'Noto Serif CJK SC', 'Georgia', 'serif'],
      },
      description: {
        size: 32,
        lineHeight: 1.35,
        color: [191, 233, 243],
        families: ['Atkinson Hyperlegible Next', 'Noto Sans CJK SC', 'Arial', 'sans-serif'],
      },
    },
  }),
});
