// Fixed anchors for headings: `## PAge cosmology \{#cosmology\}` becomes an
// <h2 id="cosmology"> reading "PAge cosmology".
//
// Anchors are normally slugs of the heading text, so the English and Chinese
// versions of a page would have different ones, and a link into a section
// (the roadmap's boxes link to the module that computes them) would work in
// one language only. Astro keeps an id that is already set, and the table of
// contents uses it. The braces are escaped because MDX reads a bare {...} as
// a JavaScript expression.

const ANCHOR = /\s*\{#([a-z0-9-]+)\}\s*$/;

export default function remarkHeadingIds() {
  return (tree) => {
    const visit = (node) => {
      if (node.type === 'heading') {
        const last = node.children.at(-1);
        const match = last?.type === 'text' ? ANCHOR.exec(last.value) : null;
        if (match) {
          last.value = last.value.slice(0, match.index);
          node.data = { ...node.data, hProperties: { ...node.data?.hProperties, id: match[1] } };
        }
        return;
      }
      for (const child of node.children ?? []) visit(child);
    };
    visit(tree);
  };
}
