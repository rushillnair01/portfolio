import { defineConfig } from 'astro/config';

// THEME=darkroom|index|field picks the design direction; OUT sets the output folder.
export default defineConfig({
  site: 'https://rushillnair01.github.io/portfolio',
  outDir: process.env.OUT || './dist',
  build: { inlineStylesheets: 'always', assets: 'assets' },
  compressHTML: true,
});
