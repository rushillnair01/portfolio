// Make built asset URLs relative so the site works from any sub-path or static host.
import { readFileSync, writeFileSync, readdirSync } from 'node:fs';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
const dist = fileURLToPath(new URL('../' + (process.env.OUT || 'dist').replace(/^\.\//, '') + '/', import.meta.url));
const html = join(dist, 'index.html');
writeFileSync(html, readFileSync(html, 'utf8').replaceAll('"/assets/', '"./assets/').replaceAll('(/assets/', '(./assets/'));
for (const f of readdirSync(join(dist, 'assets'))) {
  if (!/\.(css|js)$/.test(f)) continue;
  const p = join(dist, 'assets', f);
  writeFileSync(p, readFileSync(p, 'utf8').replaceAll('/assets/', './'));
}
console.log('relativized asset paths');
