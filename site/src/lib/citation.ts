// The reference to cite, from PAPER in project.mjs, as text: what
// src/components/Citation.astro renders and src/pages/[...slug].md.ts writes
// into the Markdown twins.
import { PAPER } from '../../project.mjs';

export const authors = PAPER.authors.map((a) => `${a.family}, ${a.initials}`).join(', ');
const published = Boolean(PAPER.journal);

/** Where the paper appeared, or null when the arXiv link says it. */
export function whereIn(lang: 'en' | 'zh-CN'): string | null {
  if (published) return [PAPER.journal, PAPER.volume, PAPER.page].filter(Boolean).join(', ');
  if (PAPER.arxiv) return null;
  return lang === 'zh-CN' ? '准备中' : 'in preparation';
}

export const links: { label: string; href: string }[] = [];
if (PAPER.doi) links.push({ label: `doi:${PAPER.doi}`, href: `https://doi.org/${PAPER.doi}` });
if (PAPER.arxiv) links.push({ label: `arXiv:${PAPER.arxiv}`, href: `https://arxiv.org/abs/${PAPER.arxiv}` });
if (PAPER.ads) links.push({ label: 'ADS', href: `https://ui.adsabs.harvard.edu/abs/${PAPER.ads}` });

export const key = `${PAPER.authors[0].family}${PAPER.year}`;
const bibAuthors = PAPER.authors.map((a) => `${a.family}, ${a.given}`).join(' and ');
export const bibtex = [
  `@article{${key},`,
  `  author  = {${bibAuthors}},`,
  `  title   = {{${PAPER.title.en}}},`,
  ...[
    published && `  journal = {${PAPER.journal}},`,
    published && PAPER.volume && `  volume  = {${PAPER.volume}},`,
    published && PAPER.page && `  pages   = {${PAPER.page}},`,
    PAPER.doi && `  doi     = {${PAPER.doi}},`,
    !published && PAPER.arxiv && '  journal = {arXiv e-prints},',
    PAPER.arxiv && `  eprint  = {${PAPER.arxiv}},`,
    PAPER.arxiv && '  archivePrefix = {arXiv},',
    PAPER.arxiv && PAPER.arxivClass && `  primaryClass = {${PAPER.arxivClass}},`,
    !published && !PAPER.arxiv && '  note    = {in preparation},',
  ].filter(Boolean),
  `  year    = {${PAPER.year}}`,
  '}',
].join('\n');
