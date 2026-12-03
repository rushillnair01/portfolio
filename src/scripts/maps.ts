// The hero's attention maps, reused as design elements across the page.
//   <canvas data-map="layer:5">   one map (layer 1-12 or head 1-6)
//   <div data-map-ribbon>         a drifting ribbon of every layer and head
//   <div data-map-scroll>         a small map that develops layer by layer as the page scrolls
//   <canvas data-map-bg>          a large, soft map used as a texture

type Data = { grid: number; layers: number; heads: number; cls: string; headsLast?: string };
type Gallery = { grid: number; layers: number; heads: number; items: { label: string; cls: string; headsLast?: string }[] };
type Src = { label: string; cls: Uint8Array; heads: Uint8Array | null; L: number; H: number };
const b64 = (s: string) => Uint8Array.from(atob(s), (c) => c.charCodeAt(0));
const hex = (s: string) => { const h = s.trim().replace('#', ''); return [0, 2, 4].map((i) => parseInt(h.slice(i, i + 2), 16)); };

export async function startMaps() {
  const els = document.querySelectorAll('[data-map], [data-map-ribbon], [data-map-scroll], [data-map-bg]');
  if (!els.length) return;
  let data: Data;
  try { data = await (await fetch('./model/data.json')).json(); } catch { return; }
  const N = data.grid, P = N * N;
  // the portrait plus other images (gallery.json), so the maps are not all of one face
  const srcs: Src[] = [{ label: 'portrait', cls: b64(data.cls), heads: data.headsLast ? b64(data.headsLast) : null, L: data.layers, H: data.heads }];
  let drums: Src | null = null;   // kept for the reading map, which ends the page on the drum kit
  try {
    const g: Gallery = await (await fetch('./model/gallery.json')).json();
    if (g.grid === N) for (const it of g.items) {
      const src: Src = { label: it.label, cls: b64(it.cls), heads: it.headsLast ? b64(it.headsLast) : null, L: g.layers, H: g.heads };
      if (it.label === 'drums') drums = src; else srcs.push(src);
    }
  } catch { /* portrait only */ }
  // a fresh order each visit; the portrait is just one of the set
  for (let i = srcs.length - 1; i > 0; i--) { const j = Math.floor(Math.random() * (i + 1)); [srcs[i], srcs[j]] = [srcs[j], srcs[i]]; }
  let next = 0;
  const nextSrc = () => srcs[next++ % srcs.length];
  const L = srcs[0].L;
  const layerOf = (s: Src, l: number) => s.cls.subarray(Math.min(l, s.L - 1) * P, (Math.min(l, s.L - 1) + 1) * P);
  const headOf = (s: Src, k: number) => (s.heads ? s.heads.subarray(Math.min(k, s.H - 1) * P, (Math.min(k, s.H - 1) + 1) * P) : layerOf(s, s.L - 1));

  const cs = getComputedStyle(document.documentElement);
  const bg = hex(cs.getPropertyValue('--bg') || '#0f0f13');
  const acc = hex(cs.getPropertyValue('--accent') || '#7b93ff');
  const ink = hex(cs.getPropertyValue('--ink') || '#ece8df');
  // background -> cobalt -> bone, so the strongest attention glows
  const colour = (v: number, alpha: boolean) => {
    const t = Math.pow(v, 1.15);
    const c = t < 0.6 ? bg.map((b, i) => b + (acc[i] - b) * (t / 0.6)) : acc.map((a, i) => a + (ink[i] - a) * ((t - 0.6) / 0.4));
    return [...c.map(Math.round), alpha ? Math.round(255 * Math.min(1, t * 1.6)) : 255];
  };

  const small = document.createElement('canvas'); small.width = N; small.height = N;
  const sctx = small.getContext('2d')!;
  const paint = (cv: HTMLCanvasElement, vals: ArrayLike<number>, alpha = false, size = 0) => {
    const im = sctx.createImageData(N, N);
    let lo = 255, hi = 0;
    for (let i = 0; i < P; i++) { if (vals[i] < lo) lo = vals[i]; if (vals[i] > hi) hi = vals[i]; }
    const span = Math.max(1, hi - lo);
    for (let i = 0; i < P; i++) im.data.set(colour((vals[i] - lo) / span, alpha), i * 4);
    sctx.putImageData(im, 0, 0);
    const s = size || Math.max(56, Math.round(cv.clientWidth * Math.min(devicePixelRatio || 1, 2)));
    if (cv.width !== s) { cv.width = s; cv.height = s; }
    const c = cv.getContext('2d')!;
    c.clearRect(0, 0, s, s);
    c.imageSmoothingEnabled = true; c.imageSmoothingQuality = 'high';
    c.drawImage(small, 0, 0, s, s);
  };
  const pick = (spec: string, src: Src) => {
    const [kind, n] = spec.split(':');
    const i = Math.max(1, Number(n) || 1) - 1;
    return kind === 'head' ? headOf(src, i) : layerOf(src, i);
  };

  document.querySelectorAll<HTMLCanvasElement>('canvas[data-map]').forEach((cv) => paint(cv, pick(cv.dataset.map!, nextSrc())));
  document.querySelectorAll<HTMLCanvasElement>('canvas[data-map-bg]').forEach((cv) => paint(cv, pick(cv.dataset.mapBg || 'layer:12', nextSrc()), true, 256));

  // ribbon: every layer, then every head, twice over so it can drift without a gap
  const reduced = matchMedia('(prefers-reduced-motion: reduce)').matches;
  document.querySelectorAll<HTMLElement>('[data-map-ribbon]').forEach((rib) => {
    const track = document.createElement('div'); track.className = 'track';
    // each tile from a different image, cycling through the set
    const specs = [...Array.from({ length: L }, (_, i) => `layer:${i + 1}`), ...Array.from({ length: data.heads }, (_, i) => `head:${i + 1}`)];
    const tiles = specs.map((s, i) => [s, srcs[(next + i) % srcs.length]] as const);
    for (let r = 0; r < 2; r++) for (const [s, src] of tiles) {
      const cv = document.createElement('canvas'); track.appendChild(cv);
      requestAnimationFrame(() => paint(cv, pick(s, src), false, 160));
    }
    rib.appendChild(track);
    if (reduced) return;
    let raf = 0;
    const move = () => {
      raf = 0;
      const r = rib.getBoundingClientRect();
      const p = (innerHeight - r.top) / (innerHeight + r.height);
      track.style.transform = `translate3d(${-p * track.scrollWidth * 0.35}px, 0, 0)`;
    };
    addEventListener('scroll', () => { if (!raf) raf = requestAnimationFrame(move); }, { passive: true });
    move();
  });

  // reading map: the page's own scroll walks through the layers
  document.querySelectorAll<HTMLElement>('[data-map-scroll]').forEach((box) => {
    const cv = box.querySelector('canvas')!;
    const foot = document.querySelector<HTMLElement>('.foot .small');
    const src = drums || nextSrc();
    const layer = (l: number) => layerOf(src, l);
    const mix = new Uint8Array(P);
    let raf = 0, last = -1;
    const update = () => {
      raf = 0;
      const max = document.documentElement.scrollHeight - innerHeight;
      const p = Math.min(1, Math.max(0, scrollY / Math.max(1, max)));
      box.classList.toggle('on', scrollY > innerHeight * 0.6);
      // at the very bottom, rise above the footer's last line instead of covering it
      if (foot) {
        const fr = foot.getBoundingClientRect(), b = box.getBoundingClientRect();
        const bottom = innerHeight - 20, top = bottom - b.height;
        const lift = fr.top < bottom && fr.bottom > top ? bottom - fr.top + 12 : 0;
        box.style.translate = lift ? `0 ${-lift}px` : '';
      }
      const f = p * (L - 1);
      if (Math.abs(f - last) < 0.02) return;
      last = f;
      const a = layer(Math.floor(f)), b = layer(Math.min(L - 1, Math.floor(f) + 1)), t = f - Math.floor(f);
      for (let i = 0; i < P; i++) mix[i] = a[i] + (b[i] - a[i]) * t;
      paint(cv, mix, false, 160);
    };
    addEventListener('scroll', () => { if (!raf) raf = requestAnimationFrame(update); }, { passive: true });
    addEventListener('resize', () => { last = -1; if (!raf) raf = requestAnimationFrame(update); });
    update();
  });
}
