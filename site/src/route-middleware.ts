/**
 * Regroups the generated API tree in the sidebar.
 *
 * starlight-pydocs lists every subpackage of `cosmoebl` side by side, in
 * alphabetical order, so the modules the method is made of sit between
 * `constants` and `pipeline` and a reader looking for "the EBL code" has to
 * know its name. Here the first level keeps only those modules, in the order
 * the API overview introduces them, and everything else moves into one
 * collapsed group beneath them.
 *
 * The package is documented twice, in English under /api/cosmoebl/ and in
 * Chinese under /zh-cn/api/cosmoebl/ (astro.config.mjs), and starlight-pydocs
 * puts both trees into every sidebar and runs one prev/next sequence through
 * both. Each page keeps the tree of its own language, and its prev/next links
 * stop at that language's last page.
 *
 * starlight-pydocs replaces its sidebar placeholder in a route middleware of
 * its own, registered to run after this one; awaiting `next()` first lets that
 * happen before the tree is regrouped.
 */
import { defineRouteMiddleware } from '@astrojs/starlight/route-data';
import { API_CORE as CORE } from '../sections.mjs';
import { withBase } from './lib/base';

type SidebarEntry = App.Locals['starlightRoute']['sidebar'][number];
type SidebarGroup = Extract<SidebarEntry, { type: 'group' }>;

/** The label astro.config.mjs gives both generated trees. */
const API_LABEL = 'API reference';

const OTHER_LABEL = { en: 'Other modules', 'zh-CN': '其他模块' };
const API_LABELS = { en: 'API reference', 'zh-CN': 'API 参考' };
/** The package page, which starlight-pydocs calls "Overview", like the site's home in the same sidebar. */
const PACKAGE_LABEL = { en: 'Package overview', 'zh-CN': '包概览' };

/** Where a language's API pages live, as the generated links write it: '/api/cosmoebl/' or '/zh-cn/api/cosmoebl/', after the site's base. */
const apiRoot = (locale: string | undefined) => withBase(`${locale ? `/${locale}` : ''}/api/cosmoebl/`);

function firstHref(entry: SidebarEntry): string | undefined {
  return entry.type === 'link' ? entry.href : entry.entries.find((e) => e.type === 'link')?.href;
}

/** `ebl` for an entry pointing at <api root>ebl/ (or a group whose first link does). */
function moduleOf(entry: SidebarEntry, root: string): string | undefined {
  const href = firstHref(entry);
  if (!href?.startsWith(root)) return undefined;
  return href.slice(root.length).match(/^([^/]+)\/?$/)?.[1];
}

function containsCurrent(entry: SidebarEntry): boolean {
  return entry.type === 'link' ? entry.isCurrent : entry.entries.some(containsCurrent);
}

/** Keep the current module visible while folding unrelated submodule lists. */
function collapseInactive(entry: SidebarEntry): SidebarEntry {
  return entry.type === 'link' ? entry : {
    ...entry,
    collapsed: !containsCurrent(entry),
    entries: entry.entries.map(collapseInactive),
  };
}

function linksIn(entry: SidebarEntry): Extract<SidebarEntry, { type: 'link' }>[] {
  return entry.type === 'link' ? [entry] : entry.entries.flatMap(linksIn);
}

const isApiGroup = (entry: SidebarEntry): entry is SidebarGroup => entry.type === 'group' && entry.label === API_LABEL;

export const onRequest = defineRouteMiddleware(async (context, next) => {
  await next();
  const route = context.locals.starlightRoute;
  const zh = route.lang === 'zh-CN';
  const root = apiRoot(route.locale);
  const supportLabel = zh ? '基础与参考实现' : 'Base and reference implementations';

  if (context.url.pathname.replace(/\/$/, '') === `${root}cosmology` && route.toc) {
    route.toc.items = route.toc.items.filter((item) =>
      !/^cosmoebl\.cosmology\.(FlatCosmology|s21_fiducial)(\.|$)/.test(item.slug));
  }

  if (context.url.pathname.replace(/\/$/, '') === root.replace(/\/$/, '') && route.toc) {
    for (const item of route.toc.items) {
      if (item.slug === 'cosmoebl.__version__') {
        item.text = zh ? '当前软件版本' : 'Current software version';
        item.slug = 'current-software-version';
      }
    }
  }

  // A prev/next link into the other language's tree is the end of this one.
  const { pagination } = route;
  if (pagination && context.url.pathname.startsWith(root)) {
    if (pagination.prev && !pagination.prev.href.startsWith(root)) pagination.prev = undefined;
    if (pagination.next && !pagination.next.href.startsWith(root)) pagination.next = undefined;
  }

  const index = route.sidebar.findIndex((entry) => isApiGroup(entry) && firstHref(entry)?.startsWith(root));
  if (index === -1) return;
  const api = route.sidebar[index] as SidebarGroup;

  const overview = api.entries
    .filter((entry) => moduleOf(entry, root) === undefined)
    .map((entry) => (entry.type === 'link' ? { ...entry, label: zh ? PACKAGE_LABEL['zh-CN'] : PACKAGE_LABEL.en } : entry));
  const byModule = new Map(api.entries.map((entry) => [moduleOf(entry, root), entry]));
  const core = CORE.map((name) => byModule.get(name)).filter((entry) => entry !== undefined);
  const cosmology = core.find((entry) => moduleOf(entry, root) === 'cosmology');
  if (cosmology?.type === 'group') {
    const support = cosmology.entries.filter((entry) =>
      /\/cosmology\/(base)\/$/.test(firstHref(entry) ?? ''));
    if (support.length > 0) {
      cosmology.entries = [
        ...cosmology.entries.filter((entry) => !support.includes(entry)),
        { type: 'group', label: supportLabel, entries: support, collapsed: true, badge: undefined },
      ];
    }
  }
  const rest = api.entries.filter((entry) => {
    const name = moduleOf(entry, root);
    return name !== undefined && !CORE.includes(name);
  });

  const other: SidebarGroup = {
    type: 'group',
    label: zh ? OTHER_LABEL['zh-CN'] : OTHER_LABEL.en,
    entries: rest,
    collapsed: !rest.some(containsCurrent),
    badge: undefined,
  };
  const regrouped: SidebarGroup = {
    ...api,
    label: zh ? API_LABELS['zh-CN'] : API_LABELS.en,
    entries: [...overview, ...core, ...(rest.length > 0 ? [other] : [])].map(collapseInactive),
    collapsed: false,
  };
  route.sidebar = route.sidebar
    .map((entry, i) => (i === index ? regrouped : entry))
    .filter((entry) => entry === regrouped || !isApiGroup(entry));

  // Pagination must follow the visible tree, not the generator's alphabetical order.
  if (context.url.pathname.startsWith(root)) {
    const links = linksIn(regrouped).map((entry) => {
      const name = moduleOf(entry, root);
      return name ? { ...entry, label: name } : entry;
    });
    const current = links.findIndex((entry) => entry.isCurrent);
    if (current !== -1) {
      route.pagination = { prev: links[current - 1], next: links[current + 1] };
    }
  }
});
