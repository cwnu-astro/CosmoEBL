// The changelog page imports the repository's CHANGELOG.md and renders it
// inside a Starlight page that already has a title. Without this the file's
// own `# Changelog` heading became a second <h1> on the page, which is wrong
// for readers of assistive technology and for search engines alike (hiding
// it with CSS left it in the document). Here the title and the preamble
// before the first version heading are dropped from that one file, so the
// page keeps a single h1 and the version headings become its sections.

const CHANGELOG_FILE = /[\\/]CHANGELOG\.md$/;

export default function remarkChangelog() {
  return (tree, file) => {
    const source = file.path ?? file.history?.[0] ?? '';
    if (!CHANGELOG_FILE.test(source)) return;
    const firstSection = tree.children.findIndex((node) => node.type === 'heading' && node.depth === 2);
    if (firstSection > 0) tree.children.splice(0, firstSection);
  };
}
