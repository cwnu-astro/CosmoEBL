// Renders the PNG icons the web manifest and Apple devices need from the one
// SVG mark in public/favicon.svg. Run once after changing the mark:
//
//   node scripts/icons.mjs
//
// The results are committed (public/icons/, public/apple-touch-icon.png) so
// the build does not depend on this step.
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import sharp from 'sharp';

const PUBLIC = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..', 'public');
const svg = readFileSync(path.join(PUBLIC, 'favicon.svg'), 'utf8');

// iOS masks its own corners and Android's maskable icons are cropped to a
// circle, so those two variants get a square background, and the maskable one
// keeps the mark inside the 80% safe zone by adding a margin around it.
const square = svg.replace('rx="12"', 'rx="0"');
const maskable = svg
  .replace('viewBox="0 0 64 64"', 'viewBox="-10 -10 84 84"')
  .replace('<rect width="64" height="64" rx="12" fill="#0c141b"/>', '<rect x="-10" y="-10" width="84" height="84" fill="#0c141b"/>');

async function render(source, size, file) {
  await sharp(Buffer.from(source), { density: 72 * (size / 64) })
    .resize(size, size)
    .png()
    .toFile(file);
  console.log(`${path.relative(PUBLIC, file)}  ${size}x${size}`);
}

mkdirSync(path.join(PUBLIC, 'icons'), { recursive: true });
await render(svg, 32, path.join(PUBLIC, 'icons', 'icon-32.png'));
await render(svg, 192, path.join(PUBLIC, 'icons', 'icon-192.png'));
await render(svg, 512, path.join(PUBLIC, 'icons', 'icon-512.png'));
await render(maskable, 512, path.join(PUBLIC, 'icons', 'icon-maskable-512.png'));
await render(square, 180, path.join(PUBLIC, 'apple-touch-icon.png'));

// Addresses in a manifest are read from where the manifest is, so these hold
// at the root of a domain and under GitHub Pages' /CosmoEBL/ alike.
const manifest = {
  name: 'CosmoEBL',
  short_name: 'CosmoEBL',
  description: 'Cosmology-consistent extragalactic background light and gamma-gamma opacity for Python.',
  lang: 'en',
  start_url: './',
  scope: './',
  // A documentation site, not an app: no install prompt, no standalone window.
  display: 'browser',
  background_color: '#f9fbfc',
  theme_color: '#0f6e8c',
  icons: [
    { src: 'icons/icon-192.png', sizes: '192x192', type: 'image/png' },
    { src: 'icons/icon-512.png', sizes: '512x512', type: 'image/png' },
    { src: 'icons/icon-maskable-512.png', sizes: '512x512', type: 'image/png', purpose: 'maskable' },
  ],
};
writeFileSync(path.join(PUBLIC, 'site.webmanifest'), `${JSON.stringify(manifest, null, 2)}\n`);
console.log('site.webmanifest');
