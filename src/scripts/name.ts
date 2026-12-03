// The name at the top, lettered in DINO attention maps.
// Each letter is cut out of a live attention map (the portrait's or one of the gallery images'), in the
// page background's own colours (its cobalt, violet, teal and ember glows drift along the word). On the way in, every letter walks its
// map from the first layer (diffuse) to the last (sharp), sweeping from the left; after that the letters
// keep drifting between the last layer's heads, and now and then one passes to another image.
// Nothing is drawn outside the letterforms.

import { glowCentres, glowColour } from './palette';

type MapData = { grid: number; layers: number; heads: number; cls: string; headsLast?: string };
type Gallery = { grid: number; layers: number; heads: number; items: { label: string; cls: string; headsLast?: string }[] };
type Src = { cls: Uint8Array; heads: Uint8Array | null; L: number; H: number };

const b64 = (s: string) => Uint8Array.from(atob(s), (c) => c.charCodeAt(0));
const hex = (s: string) => { const h = s.trim().replace('#', ''); return [0, 2, 4].map((i) => parseInt(h.slice(i, i + 2), 16)); };
const clamp = (x: number, a = 0, b = 1) => Math.min(b, Math.max(a, x));
const smooth = (x: number) => { x = clamp(x); return x * x * (3 - 2 * x); };
const ASC = 0.878, DESC = 0.21;   // Archivo's vertical metrics (per em)
const WALK = 2.4, SWEEP = 1.8, DELAY = 0.6, HOLD = 3.4, SWAP = 9, XFADE = 1.4;   // seconds

export async function startName(h1: HTMLElement) {
  const spans = [...h1.querySelectorAll<HTMLElement>('.line span')];
  if (!spans.length) return;
  const get = async <T,>(u: string): Promise<T | null> => { try { return await (await fetch(u)).json(); } catch { return null; } };
  const [portrait, gallery] = await Promise.all([get<MapData>('./model/data.json'), get<Gallery>('./model/gallery.json')]);
  if (!portrait) return;

  // the maps the letters are made of
  const N = portrait.grid, P = N * N;
  const srcs: Src[] = [{ cls: b64(portrait.cls), heads: portrait.headsLast ? b64(portrait.headsLast) : null, L: portrait.layers, H: portrait.heads }];
  if (gallery && gallery.grid === N) for (const it of gallery.items)
    srcs.push({ cls: b64(it.cls), heads: it.headsLast ? b64(it.headsLast) : null, L: gallery.layers, H: gallery.heads });
  for (let i = srcs.length - 1; i > 0; i--) { const j = Math.floor(Math.random() * (i + 1)); [srcs[i], srcs[j]] = [srcs[j], srcs[i]]; }
  const layerOf = (s: Src, l: number) => { const k = clamp(l, 0, s.L - 1); return s.cls.subarray(k * P, (k + 1) * P); };
  const headOf = (s: Src, k: number) => (s.heads ? s.heads.subarray((k % s.H) * P, ((k % s.H) + 1) * P) : layerOf(s, s.L - 1));

  const css = getComputedStyle(document.documentElement);
  const deep = hex(css.getPropertyValue('--accent-deep') || '#2747d6');
  const ink = hex(css.getPropertyValue('--ink') || '#ece8df'), paper = hex(css.getPropertyValue('--bg') || '#0f0f13');
  const glowPx = new Float32Array(3);
  // phones letter the name in one breathing gradient of the same background glows, rather than the maps
  const phone = matchMedia('(max-width: 860px)');

  // one small canvas per letter, one pixel per patch
  const glyphSpans = spans.filter((sp) => sp.textContent!.trim());
  const tiles = glyphSpans.map((_, i) => {
    const c = document.createElement('canvas'); c.width = N; c.height = N;
    const x = c.getContext('2d')!;
    return { c, x, img: x.createImageData(N, N), src: i % srcs.length, prev: -1, swapped: 0, nextSwap: 0 };
  });
  let nextSrc = tiles.length;
  const mix = new Float32Array(P), cur = new Float32Array(P), prevVals = new Float32Array(P);

  const cv = document.createElement('canvas');
  cv.className = 'name-map'; cv.setAttribute('aria-hidden', 'true');
  h1.appendChild(cv);
  const ctx = cv.getContext('2d')!;
  const letters = document.createElement('canvas');
  const lctx = letters.getContext('2d')!;

  await document.fonts.ready;
  // make sure the heavy cut is loaded for the canvas too (the name may still be hidden behind the intro)
  try { await document.fonts.load(`800 100px ${getComputedStyle(h1).fontFamily}`); } catch { /* fall back to whatever is there */ }
  let fs = 0, masked = true;
  let boxes: { ch: string; x: number; y: number; sx: number; cx: number; cy: number; s: number; col: number }[] = [];
  // the page sets the name at width 125%; canvases do not all honour font-stretch (Safari), so set what they can
  // and then stretch each letter to the page's own advance, measured from the page itself
  const setFont = (c: CanvasRenderingContext2D) => {
    const family = getComputedStyle(h1).fontFamily;
    c.font = `800 expanded ${fs}px ${family}`;
    if (!c.font.includes(`${Math.round(fs)}px`) && !c.font.includes(`${fs}px`)) c.font = `800 ${fs}px ${family}`;
    if ('fontStretch' in c) (c as CanvasRenderingContext2D & { fontStretch: string }).fontStretch = 'expanded';
  };
  const layout = () => {
    fs = parseFloat(getComputedStyle(h1).fontSize);
    const bleed = Math.round(fs * 0.25);
    const dpr = Math.min(devicePixelRatio || 1, 2);
    const W = h1.clientWidth, H = h1.clientHeight + bleed * 2;
    cv.style.top = `${-bleed}px`;
    cv.style.width = `${W}px`; cv.style.height = `${H}px`;
    cv.width = letters.width = Math.round(W * dpr); cv.height = letters.height = Math.round(H * dpr);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0); lctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    const first = spans[0], last = spans[spans.length - 1];
    const left = first.offsetLeft, right = last.offsetLeft + last.offsetWidth;
    const baseline = first.offsetTop + (first.offsetHeight - (ASC + DESC) * fs) / 2 + ASC * fs + bleed;
    setFont(lctx);
    // each letter gets a square map, centred on the letter and big enough to cover it
    boxes = glyphSpans.map((sp) => {
      const w = sp.offsetWidth + 0.045 * fs;
      const s = Math.max(w * 1.1, fs * 0.86);
      const got = lctx.measureText(sp.textContent!).width;
      const sx = got > 0 ? clamp(w / got, 0.7, 1.6) : 1;
      return { ch: sp.textContent!, x: sp.offsetLeft, y: baseline, sx, cx: sp.offsetLeft + w / 2, cy: baseline - 0.36 * fs, s, col: (sp.offsetLeft - left) / Math.max(1, right - left) };
    });
    // only while the name is laid out (it is hidden during the intro; the observer lays it out again when it shows)
    masked = W > 0 && first.offsetWidth > 0;
    h1.classList.toggle('dino-mask', masked);
    // each page letter fades out as the sweep reaches it, handing over to the canvas
    glyphSpans.forEach((sp, i) => sp.style.setProperty('--fade', `${(DELAY + boxes[i].col * SWEEP + 0.15).toFixed(2)}s`));
  };

  const reduced = matchMedia('(prefers-reduced-motion: reduce)').matches;
  let t0 = -1;
  layout();
  new ResizeObserver(() => { layout(); draw(performance.now()); }).observe(h1);

  // a letter's map at time t (seconds on its own clock), normalised to 0..1 like the map tiles
  const mapAt = (s: Src, t: number, phase: number, out: Float32Array) => {
    if (t < WALK) {
      const f = smooth(t / WALK) * (s.L - 1), a = Math.floor(f), w = f - a;
      const A = layerOf(s, a), B = layerOf(s, a + 1);
      for (let i = 0; i < P; i++) mix[i] = A[i] + (B[i] - A[i]) * w;
    } else {
      // drift back and forth through the middle-to-late layers (the richest maps), with a head mixed in
      const u = (t - WALK) / HOLD + phase, k = Math.floor(u), w = smooth((u - k) * 1.5 - 0.25);
      const f = s.L - 1 - (0.5 - 0.5 * Math.cos(((t - WALK) / (HOLD * 3) + phase) * Math.PI)) * (s.L * 0.5), a = Math.floor(f), lw = f - a;
      const La = layerOf(s, a), Lb = layerOf(s, a + 1), A = headOf(s, k), B = headOf(s, k + 1);
      for (let i = 0; i < P; i++) mix[i] = 0.65 * (La[i] + (Lb[i] - La[i]) * lw) + 0.35 * (A[i] + (B[i] - A[i]) * w);
    }
    let lo = 255, hi = 0;
    for (let i = 0; i < P; i++) { if (mix[i] < lo) lo = mix[i]; if (mix[i] > hi) hi = mix[i]; }
    const span = Math.max(1, hi - lo);
    // lifted, so the strokes run the whole black -> cobalt -> bone range rather than sitting in the dark
    for (let i = 0; i < P; i++) out[i] = Math.pow((mix[i] - lo) / span, 0.5);
    return out;
  };

  const draw = (now: number) => {
    const T = t0 < 0 ? -DELAY : reduced ? 1e3 : (now - t0) / 1000 - DELAY;
    const W = cv.width, H = cv.height;
    ctx.save(); ctx.setTransform(1, 0, 0, 1, 0, 0); ctx.clearRect(0, 0, W, H); ctx.restore();
    if (t0 < 0) return;   // nothing before the hero hands over: no early outlines of the name
    ctx.imageSmoothingEnabled = true; ctx.imageSmoothingQuality = 'high';

    if (!masked) return;

    // the letters, each cut out of its own live attention map
    lctx.save(); lctx.setTransform(1, 0, 0, 1, 0, 0); lctx.clearRect(0, 0, W, H); lctx.restore();
    lctx.globalCompositeOperation = 'source-over';
    lctx.fillStyle = '#fff'; setFont(lctx); lctx.textBaseline = 'alphabetic';
    const glyph = (b: (typeof boxes)[number], stroke: boolean) => {
      lctx.save(); lctx.translate(b.x, b.y); lctx.scale(b.sx, 1);
      if (stroke) lctx.strokeText(b.ch, 0, 0); else lctx.fillText(b.ch, 0, 0);
      lctx.restore();
    };
    if (phone.matches) {
      // on phones: one breathing gradient of the background's glows drifting along the word, cut out of the letters
      boxes.forEach((b) => { lctx.globalAlpha = smooth((T - b.col * SWEEP) / 0.5); glyph(b, false); });
      lctx.globalAlpha = 1;
      lctx.globalCompositeOperation = 'source-atop';
      const cw = cv.clientWidth, ch = cv.clientHeight;
      const time = reduced ? 0 : now / 1000, amp = 0.88 + 0.12 * Math.sin(time * 1.7);
      const centres = glowCentres(time * 1.6, 0.55, 0.3);
      const g = lctx.createLinearGradient(0, ch * 0.1, cw, ch * 0.9);
      for (let s = 0; s <= 12; s++) {
        const x = s / 12;
        const wave = 0.5 + 0.5 * Math.sin(2 * Math.PI * (x * 1.15 - time * 0.11));
        glowColour(x, 0.5, centres, glowPx, 0, 0.025, 0.6);
        // brighter where a slow wave passes, and the whole word breathes; a touch of bone at the crest
        const a = (0.78 + 0.22 * wave) * amp, lift = 1.05 + 0.6 * a, peak = 0.2 * clamp((wave * amp - 0.82) / 0.18);
        const c = [0, 1, 2].map((q) => { const v = paper[q] + (Math.min(255, glowPx[q] * lift) - paper[q]) * a; return Math.round(v + (ink[q] - v) * peak); });
        g.addColorStop(x, `rgb(${c.join(',')})`);
      }
      lctx.fillStyle = g;
      lctx.fillRect(0, 0, cw, ch);
    } else {
    for (const b of boxes) glyph(b, false);
    lctx.globalCompositeOperation = 'source-atop';   // paint only inside the letters, keep what is already there
    lctx.imageSmoothingEnabled = true; lctx.imageSmoothingQuality = 'high';
    // the background's glows drift along the word; each patch of each map takes whichever glow is passing over it
    const centres = glowCentres(reduced ? 0 : now / 1000, 0.55, 0.3), cw = cv.clientWidth || 1, chh = cv.clientHeight || 1;
    tiles.forEach((tile, i) => {
      const b = boxes[i];
      if (!b) return;
      const t = T - b.col * SWEEP;                       // this letter's own clock
      const fade = smooth(t / 0.5);
      // now and then a letter passes to another image
      if (!reduced && t > WALK + 2) {
        if (!tile.nextSwap) tile.nextSwap = now + (2 + Math.random() * SWAP) * 1000;
        else if (now > tile.nextSwap) {
          tile.prev = tile.src; tile.src = nextSrc++ % srcs.length; tile.swapped = now;
          tile.nextSwap = now + (SWAP + Math.random() * SWAP) * 1000;
        }
      }
      const phase = i * 0.37;
      mapAt(srcs[tile.src], Math.max(0, t), phase, cur);
      const xf = tile.prev >= 0 ? smooth((now - tile.swapped) / 1000 / XFADE) : 1;
      if (xf < 1) mapAt(srcs[tile.prev], Math.max(0, t), phase, prevVals);
      for (let j = 0; j < P; j++) {
        const v = xf < 1 ? prevVals[j] + (cur[j] - prevVals[j]) * xf : cur[j];
        const a = Math.pow(clamp(v), 0.8) * fade;
        glowColour((b.cx - b.s / 2 + ((j % N) + 0.5) / N * b.s) / cw, (b.cy - b.s / 2 + (Math.floor(j / N) + 0.5) / N * b.s) / chh, centres, glowPx, 0, 0.05, 0.6);
        // dark where the map is quiet, the passing glow where it is lit, a touch of bone only at its brightest
        const lift = 1 + 0.75 * a, peak = 0.4 * clamp((a - 0.8) / 0.2);
        for (let q = 0; q < 3; q++) {
          const g = Math.min(255, glowPx[q] * lift), c = paper[q] + (g - paper[q]) * a;
          tile.img.data[j * 4 + q] = c + (ink[q] - c) * peak;
        }
        tile.img.data[j * 4 + 3] = 255;
      }
      tile.x.putImageData(tile.img, 0, 0);
      // keep each map to its own letter, so a neighbour's square does not cut across it
      const half = (b.cx - b.x) + fs * 0.03;
      lctx.save(); lctx.beginPath(); lctx.rect(b.cx - half, b.cy - fs, half * 2, fs * 2); lctx.clip();
      lctx.drawImage(tile.c, b.cx - b.s / 2, b.cy - b.s / 2, b.s, b.s);
      lctx.restore();
    });
    }
    // a fine cobalt rim, on the inside of the outline only, keeps every letter legible where its map runs dark
    lctx.lineWidth = Math.max(1.5, fs * 0.016);
    lctx.strokeStyle = `rgba(${deep.join(',')},0.95)`;
    for (const b of boxes) glyph(b, true);
    lctx.globalCompositeOperation = 'source-over';
    ctx.save(); ctx.setTransform(1, 0, 0, 1, 0, 0); ctx.drawImage(letters, 0, 0); ctx.restore();
  };

  let raf = 0, visible = true;
  const loop = (now: number) => {
    raf = 0;
    draw(now);
    if (visible && !reduced) raf = requestAnimationFrame(loop);
  };
  new IntersectionObserver(([e]) => {
    visible = e.isIntersecting;
    if (visible && t0 >= 0 && !raf) raf = requestAnimationFrame(loop);
  }).observe(h1);

  const go = () => {
    if (t0 >= 0) return;
    t0 = performance.now();
    h1.classList.add('dino-on');
    raf = requestAnimationFrame(loop);
  };
  // start as the letters come in (the hero marks the page `hero-done`)
  const html = document.documentElement;
  if (html.classList.contains('hero-done')) go();
  else new MutationObserver((_, mo) => { if (html.classList.contains('hero-done')) { mo.disconnect(); go(); } })
    .observe(html, { attributes: true, attributeFilter: ['class'] });
}
