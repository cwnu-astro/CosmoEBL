// Completes the links and images in the pages' own text with the path the site
// is served from: a page says `/install/`, and on GitHub Pages, which serves
// this site under /CosmoEBL/, the reader gets `/CosmoEBL/install/`. Whoever
// edits a page never has to think of it. Components do the same for what they
// render themselves with withBase() (src/lib/base.ts).
//
// Runs before starlight-links-validator collects the links, so the validator
// checks the address the reader gets.

const LINKS = ['href', 'src'];

/**
 * The buttons of a page with a hero are in its frontmatter. HomeHero.astro
 * completes the ones it renders; this copy is the one the validator reads.
 */
function completeButtons(data, complete) {
  const frontmatter = data.astro?.frontmatter;
  const hero = frontmatter?.hero;
  if (!hero?.actions) return;
  const actions = hero.actions.map((action) => ({ ...action, link: complete(action.link) }));
  data.astro.frontmatter = { ...frontmatter, hero: { ...hero, actions } };
}

/** @param {{ base: string }} options `''` at the root of a domain, `/CosmoEBL` on GitHub Pages */
export default function rehypeBaseLinks({ base }) {
  const complete = (value) => (typeof value === 'string' && /^\/(?!\/)/.test(value) ? `${base}${value}` : value);
  return (tree, file) => {
    if (base === '') return;
    completeButtons(file.data, complete);
    const visit = (node) => {
      if (node.type === 'element') {
        for (const name of LINKS) {
          if (node.properties?.[name] !== undefined) node.properties[name] = complete(node.properties[name]);
        }
      } else if (node.type === 'mdxJsxFlowElement' || node.type === 'mdxJsxTextElement') {
        // HTML written out in a page. What a component (<Citation>) does with its props is its own business.
        if (node.name && !/^[A-Z]/.test(node.name)) {
          for (const attribute of node.attributes) {
            if (attribute.type === 'mdxJsxAttribute' && LINKS.includes(attribute.name)) attribute.value = complete(attribute.value);
          }
        }
      }
      for (const child of node.children ?? []) visit(child);
    };
    visit(tree);
  };
}
