// Everything the authors supply, in one place.
//
// The site is built before some of its content exists: the paper is on
// arXiv but not in a journal yet, and the usage tutorial video is still being
// prepared. Each of those is a slot here. While a slot is empty its page says "in preparation"
// or, for the videos, shows nothing; filling the slot is the only edit
// needed, and `npm run build` lists the slots still empty at the end of every
// build (scripts/pending.mjs) so none ships forgotten.
//
// Text that appears on the page carries both languages: { en, 'zh-CN' }.

/** The source repository. */
export const REPO = 'https://github.com/cwnu-astro/CosmoEBL';

/**
 * Whether pages link into the repository: the GitHub icon in the header,
 * "edit this page", the "source" links on the API pages, codeRepository in
 * the structured data, the source line on the manual's cover. Set to false to
 * take them all out at once.
 */
export const REPO_IS_PUBLIC = true;

/**
 * The paper that introduces the method, and the reference every user of the
 * software is asked to cite. Until it has a journal the citation and the BibTeX
 * entry give the arXiv number; fill `journal`, `volume`, `page`, `doi` (and `ads`)
 * once it is published. The same number is in `CITATION.cff`, both READMEs,
 * `pyproject.toml` and the PDF manuals.
 *
 * Citation titles are maintained here so the reference and BibTeX stay in sync.
 */
/**
 * @typedef {{
 *   authors: { family: string, given: string, initials: string }[],
 *   year: number,
 *   title: { en: string, 'zh-CN': string },
 *   journal: string | null, volume: string | null, page: string | null,
 *   doi: string | null, arxiv: string | null, arxivClass: string | null, ads: string | null,
 * }} Paper
 * @type {Paper}
 */
export const PAPER = {
  authors: [
    { family: 'Xiang', given: 'Yunchuan', initials: 'Y.' },
    { family: 'Li', given: 'Hui', initials: 'H.' },
    { family: 'Chen', given: 'Hao', initials: 'H.' },
    { family: 'Zhang', given: 'Ningfeng', initials: 'N.' },
  ],
  year: 2026,
  title: {
    en: 'CosmoEBL: Self-Consistent Joint Modeling of Cosmological Distances, BL Lac SEDs, and EBL Absorption',
    'zh-CN': 'CosmoEBL: 宇宙学距离、BL Lac SED 与 EBL 吸收的自洽联合建模',
  },
  /** e.g. 'The Astrophysical Journal' */
  journal: null,
  volume: null,
  page: null,
  /** e.g. '10.3847/xxxx' (no https://doi.org/ prefix) */
  doi: null,
  /** e.g. '2611.01234', and its primary category */
  arxiv: '2612.42633',
  arxivClass: 'astro-ph.HE',
  /** e.g. '2026ApJ...999....1X' */
  ads: null,
};

/**
 * The video introduction, or null. Two forms:
 *
 *   { file: '/media/cosmoebl-intro.mp4', poster: '/media/cosmoebl-intro.jpg',
 *     captions: { en: '/media/intro.en.vtt', 'zh-CN': '/media/intro.zh.vtt' },
 *     duration: '3:20' }
 *
 *   { embed: 'https://www.youtube-nocookie.com/embed/<id>', duration: '3:20' }
 *
 * A file goes in public/media/. One too large for the repository is an asset of
 * a GitHub Release instead: give its address as `release` with its `sha256` and
 * `size`, and scripts/fetch-video.mjs puts it in public/media/ before a build.
 * A per-language video can be given as { en: {...}, 'zh-CN': {...} }.
 */
/** @type {null | Record<string, string>} */
export const VIDEO = {
  file: '/media/cosmoebl-introduction.mp4',
  poster: '/media/cosmoebl-introduction.jpg',
  duration: '49:25',
  published: '2027-01-01',
  release: `${REPO}/releases/download/intro-video/cosmoebl-introduction.mp4`,
  sha256: 'cee092357a1b1938dbfc10c1bfb6ec144221cb16b0bcdc681f40d40b7d8cc71c',
  size: '127 MB',
};

/** The quick-start usage tutorial, configured in the same forms as VIDEO. */
/** @type {null | Record<string, string>} */
export const TUTORIAL_VIDEO = null;

/**
 * The data products supplied by the author, shown on /data/ in this order.
 * Files are served unchanged from public/downloads/data-products/.
 * Descriptions are localized; sizes are measured from the supplied files.
 */
/**
 * @typedef {string | { en?: string, 'zh-CN'?: string } | null} Text
 * @type {{ id: string, title: Text, description: Text, filename?: string, format: string | null, size: string | null, href: string | null }[]}
 */
export const DATA_PRODUCTS = [
  {
    "id": "(i)",
    "title": {
      "en": "High-redshift BL Lac sample catalogue",
      "zh-CN": "高红移 BL Lac 样本目录"
    },
    "description": {
      "en": "Source names, associated objects, adopted redshifts and references for 332 high-redshift BL Lac objects. This catalogue accompanies the SED data preparation section.",
      "zh-CN": "收录 332 个高红移 BL Lac 的源名称、对应天体名称、采用的红移值及参考来源，对应论文中的 SED 数据准备部分。"
    },
    "filename": "high-red-shift-332.xlsx",
    "format": "XLSX",
    "size": "20.7 KiB",
    "href": "/downloads/data-products/high-red-shift-332.xlsx?v=0e68fc07c5f8"
  },
  {
    "id": "(ii)",
    "title": {
      "en": "S1 fit results (Table 4)",
      "zh-CN": "S1 方案拟合结果（表 4）"
    },
    "description": {
      "en": "Syn+SSC and EBL fit parameters, derived jet quantities and SED fit statistics for 332 sources under S1. This scheme fixes cosmological and supernova/quasar relation parameters and fits 10 source-model parameters.",
      "zh-CN": "汇总 332 个源在 S1 方案下的 Syn+SSC 与 EBL 拟合参数、推导的喷流物理量及 SED 拟合统计量。S1 固定宇宙学及超新星、类星体关系参数，拟合 10 个源模型参数。"
    },
    "filename": "table4.xlsx",
    "format": "XLSX",
    "size": "102.3 KiB",
    "href": "/downloads/data-products/table4.xlsx"
  },
  {
    "id": "(iii)",
    "title": {
      "en": "S2 joint-fit results (Table 5)",
      "zh-CN": "S2 方案联合拟合结果（表 5）"
    },
    "description": {
      "en": "PAge, supernova, quasar, Syn+SSC and EBL parameters, derived jet quantities and SED fit statistics for 332 sources under S2. This scheme jointly fits all 18 parameters.",
      "zh-CN": "汇总 332 个源在 S2 方案下的 PAge、超新星、类星体、Syn+SSC 与 EBL 参数、推导的喷流物理量及 SED 拟合统计量。S2 联合拟合全部 18 个参数。"
    },
    "filename": "table5.xlsx",
    "format": "XLSX",
    "size": "129.5 KiB",
    "href": "/downloads/data-products/table5.xlsx"
  },
  {
    "id": "(iv)",
    "title": {
      "en": "S2 SED fit images",
      "zh-CN": "S2 方案 SED 拟合图集"
    },
    "description": {
      "en": "SED fit images for all 332 sources under S2, showing the observations and PAge+SED+EBL model spectra. These images accompany the analysis strategy section.",
      "zh-CN": "包含 S2 方案下全部 332 个源的 SED 拟合图，展示观测数据与 PAge+SED+EBL 模型能谱，对应论文中的分析策略部分。"
    },
    "filename": "best_fit_sed_images.zip",
    "format": "ZIP",
    "size": "32.9 MiB",
    "href": "/downloads/data-products/best_fit_sed_images.zip?v=ddadb635881a"
  },
  {
    "id": "(v)",
    "title": {
      "en": "SED comparison: fixed versus free δ_comp",
      "zh-CN": "固定与释放 δ_comp 的 SED 对照图"
    },
    "description": {
      "en": "SED comparisons for 27 representative sources under S1. The left panels fix δ_comp at 0, while the right panels fit it as a free parameter. These comparisons accompany the analysis of parameter bias and degeneracy.",
      "zh-CN": "展示 27 个代表性源在 S1 框架下的 SED 对照图：左侧固定 δ_comp = 0，右侧释放 δ_comp，对应论文中关于该参数偏差与简并的分析部分。"
    },
    "filename": "SED_free_vs_fixed.pdf",
    "format": "PDF",
    "size": "13.6 MiB",
    "href": "/downloads/data-products/SED_free_vs_fixed.pdf?v=c58a444ed273"
  },
  {
    "id": "(vi)",
    "title": {
      "en": "Fit comparison above 10 GeV",
      "zh-CN": "10 GeV 以上能段的拟合比较"
    },
    "description": {
      "en": "High-energy residual chi-square values at observed energies E > 10 GeV for 328 sources under S1, comparing fixed and free δ_comp fits. The difference is the chi-square of the fixed-parameter fit minus that of the free-parameter fit. These values accompany the high-energy residual comparison table.",
      "zh-CN": "收录 328 个源在 S1 框架下固定与释放 δ_comp 时，观测能量 E > 10 GeV 能段的残差卡方及其差值。差值定义为固定参数拟合的卡方减去自由参数拟合的卡方，对应论文中的高能残差比较表。"
    },
    "filename": "Fit_Comparison_above_10GeV.xlsx",
    "format": "XLSX",
    "size": "27.9 KiB",
    "href": "/downloads/data-products/Fit_Comparison_above_10GeV.xlsx"
  }
];

/**
 * Funding, as the acknowledgement in the overview prints it. The wording follows
 * the paper's acknowledgements (author's proposal, 2026-10-09), with the
 * university's official English name, China West Normal University.
 */
export const FUNDING = {
  en: 'This work is supported by the National Natural Science Foundation of China (NSFC, Grant No. 12303048).',
  'zh-CN': '本工作得到中国国家自然科学基金（NSFC，批准号 12303048）的资助。',
};

/** Contact for questions about the software and the data products. */
export const CONTACT = 'xiangyunchuan@cwnu.edu.cn';

/** The institution, as the site footer and the structured data name it. */
export const INSTITUTION = {
  en: 'China West Normal University',
  'zh-CN': '西华师范大学物理与天文学院',
};
