// FAQPage structured data for the FAQ pages, generated from their headings.
//
// Each `##` heading is a question and everything up to the next heading is
// its answer, so the JSON-LD is always the page itself and never a second
// copy to keep in step. Google no longer shows FAQ rich results for sites
// like this one, but assistants that answer from structured data still read
// FAQPage, and the page loses nothing by carrying it.
//
// Runs only on files named project/faq.md (in any locale); other pages are
// untouched.

const FAQ_FILE = /[\\/]project[\\/]faq\.mdx?$/;

/** Plain text of a hast node. KaTeX output is read from its TeX source, once. */
function text(node) {
  if (node.type === 'text') return node.value;
  if (node.type !== 'element') return '';
  const classes = node.properties?.className ?? [];
  if (classes.includes('katex')) {
    const tex = findAnnotation(node);
    return tex ? `$${tex}$` : '';
  }
  return node.children.map(text).join('');
}

function findAnnotation(node) {
  if (node.type !== 'element') return undefined;
  if (node.tagName === 'annotation') return node.children.map(text).join('');
  for (const child of node.children ?? []) {
    const found = findAnnotation(child);
    if (found !== undefined) return found;
  }
  return undefined;
}

export default function rehypeFaqSchema() {
  return (tree, file) => {
    const source = file.path ?? file.history?.[0] ?? '';
    if (!FAQ_FILE.test(source)) return;

    const items = [];
    let current;
    for (const node of tree.children) {
      if (node.type !== 'element') continue;
      if (node.tagName === 'h2') {
        current = { question: text(node).trim(), answer: [] };
        items.push(current);
        continue;
      }
      if (current) {
        const t = text(node).replace(/\s+/g, ' ').trim();
        if (t) current.answer.push(t);
      }
    }
    if (items.length === 0) return;

    const data = {
      '@context': 'https://schema.org',
      '@type': 'FAQPage',
      mainEntity: items.map((item) => ({
        '@type': 'Question',
        name: item.question,
        acceptedAnswer: { '@type': 'Answer', text: item.answer.join('\n\n') },
      })),
    };
    tree.children.push({
      type: 'element',
      tagName: 'script',
      properties: { type: 'application/ld+json' },
      // '<' escaped so no answer text can ever close the script element.
      children: [{ type: 'text', value: JSON.stringify(data).replace(/</g, '\\u003c') }],
    });
  };
}
