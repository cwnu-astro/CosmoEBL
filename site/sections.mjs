// The navigation of the site, defined once. src/components/Header.astro
// renders it as the top navigation, astro.config.mjs as the sidebar (with the
// generated API tree as the last group), and src/components/Head.astro names
// breadcrumbs after it.
//
// The site is deliberately small: an overview with citation and acknowledgements,
// the user guides, the modules with the technical roadmap, the data products and
// the manual, and the API reference.

/** @type {{ id: string, label: Record<string, string>, link: string }[]} */
export const NAV = [
  { id: 'overview', label: { en: 'Overview', 'zh-CN': '概览' }, link: '/' },
  { id: 'install', label: { en: 'Installation', 'zh-CN': '安装教程' }, link: '/install/' },
  { id: 'sed-preparation', label: { en: 'SED Preparation', 'zh-CN': 'SED数据准备' }, link: '/sed-preparation/' },
  { id: 'tutorials', label: { en: 'Quick Start', 'zh-CN': '快速入门' }, link: '/tutorials/' },
  { id: 'configuration', label: { en: 'Configuration & Results', 'zh-CN': '配置参数及结果说明' }, link: '/configuration/' },
  { id: 'modules', label: { en: 'Modelling Workflow', 'zh-CN': '建模流程' }, link: '/modules/' },
  { id: 'data', label: { en: 'Data & Manual', 'zh-CN': '数据与说明书' }, link: '/data/' },
  { id: 'api', label: { en: 'API reference', 'zh-CN': 'API 参考' }, link: '/api/cosmoebl/' },
];

/**
 * The user manual covers overview, installation, SED preparation, quick start
 * and configuration/results. The remaining pages stay available on the site.
 */
export const NOT_IN_MANUAL = ['modules', 'data', 'api'];

/**
 * The five technical modules, in the API overview's reading order: the first
 * level of the API sidebar (src/route-middleware.ts) and the order of the API
 * chapter in the PDF manual (src/components/ManualPrint.astro).
 */
export const API_CORE = ['cosmology', 'sed', 'ebl', 'inference', 'likelihood'];

/** The navigation entry a page belongs to, from its route id. */
export function navFor(id) {
  const head = id.replace(/^zh-cn\/?/, '').split('/')[0];
  if (head === '' || head === 'index') return NAV[0];
  return NAV.find((item) => item.link === `/${head}/` || item.link.startsWith(`/${head}/`));
}
