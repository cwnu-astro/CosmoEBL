// Puts the videos that are assets of a GitHub Release (`release` in
// project.mjs) into public/media/, where GitHub Pages serves them to the player
// with the right type and seeking. They are not in the repository, so a clone
// stays small. A file whose checksum already matches is not fetched again.
// A build that publishes the site must have them; a local one can do without.
import { createHash } from 'node:crypto';
import { createReadStream, existsSync } from 'node:fs';
import { mkdir, rename, rm, writeFile } from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { TUTORIAL_VIDEO, VIDEO } from '../project.mjs';

const PUBLIC = path.join(path.dirname(fileURLToPath(import.meta.url)), '..', 'public');

/** @param {string} file */
async function sha256(file) {
  const hash = createHash('sha256');
  for await (const chunk of createReadStream(file)) hash.update(chunk);
  return hash.digest('hex');
}

export async function fetchVideos() {
  for (const video of [VIDEO, TUTORIAL_VIDEO]) {
    if (!video?.release) continue;
    const target = path.join(PUBLIC, video.file);
    if (existsSync(target) && (await sha256(target)) === video.sha256) continue;
    const partial = `${target}.part`;
    try {
      console.log(`fetch-video: ${video.release} (${video.size})`);
      const response = await fetch(video.release, { signal: AbortSignal.timeout(15 * 60_000) });
      if (!response.ok || !response.body) throw new Error(`HTTP ${response.status}`);
      await mkdir(path.dirname(target), { recursive: true });
      await writeFile(partial, response.body);
      if ((await sha256(partial)) !== video.sha256) throw new Error('the checksum differs from project.mjs');
      await rename(partial, target);
    } catch (error) {
      await rm(partial, { force: true });
      console.error(`fetch-video: ${video.file} is missing: ${error instanceof Error ? error.message : error}`);
      if (process.env.CI) process.exit(1);
    }
  }
}
