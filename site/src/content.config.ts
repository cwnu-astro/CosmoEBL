import { defineCollection } from 'astro:content';
import { docsLoader, i18nLoader } from '@astrojs/starlight/loaders';
import { docsSchema, i18nSchema } from '@astrojs/starlight/schema';

export const collections = {
  docs: defineCollection({ loader: docsLoader(), schema: docsSchema() }),
  // Starlight ships zh-CN UI strings of its own. src/content/i18n/zh-CN.json
  // (named by the BCP-47 tag, case included: Starlight looks files up by it)
  // holds starlight-pydocs' labels for the Chinese API pages. The plugin ships
  // them under `zh`, which Starlight does not match to this site's `zh-CN`, so
  // the file is that `zh` table copied under this name (starlight-pydocs 0.2.1).
  i18n: defineCollection({ loader: i18nLoader(), schema: i18nSchema() }),
};
