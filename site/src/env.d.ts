// Starlight resolves these modules through its Vite plugin at runtime.
// Give the standalone Astro checker the matching public component/config types.
declare module 'virtual:starlight/user-config' {
  const config: import('@astrojs/starlight/types').StarlightConfig;
  export default config;
}

declare module 'virtual:starlight/components/LanguageSelect' {
  export { default } from '@astrojs/starlight/components/LanguageSelect.astro';
}
declare module 'virtual:starlight/components/Search' {
  export { default } from '@astrojs/starlight/components/Search.astro';
}
declare module 'virtual:starlight/components/SiteTitle' {
  export { default } from '@astrojs/starlight/components/SiteTitle.astro';
}
declare module 'virtual:starlight/components/SocialIcons' {
  export { default } from '@astrojs/starlight/components/SocialIcons.astro';
}
declare module 'virtual:starlight/components/ThemeSelect' {
  export { default } from '@astrojs/starlight/components/ThemeSelect.astro';
}
