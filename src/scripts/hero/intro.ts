// The intro's panels: while the hero runs, the operations behind it play around the portrait,
// all from the stored model data, with no captions. They arrive one after another in the first moments
// and keep moving for the whole intro; a dotted link runs from whichever matches what the portrait shows.
//
//   left:  patchify (grid + token stream) · embedding (feature PCA + scatter) · self-attention matrix, row by row
//   right: the last layer's six heads · [CLS] attention, layer by layer

import { attentionRamp } from '../palette';

export type IntroData = {
  N: number; L: number; H: number; D: number;
  cls: Uint8Array; heads: Uint8Array; pca: Uint8Array; feat: Int8Array; norms: Float32Array; image: HTMLImageElement;
};

const clamp = (x: number, a = 0, b = 1) => Math.min(b, Math.max(a, x));
const ease = (x: number) => (x < 0.5 ? 4 * x * x * x : 1 - Math.pow(-2 * x + 2, 3) / 2);
const pingpong = (x: number) => { const f = x % 2; return f < 1 ? f : 2 - f; };

// when each panel arrives (ms), and when it is the one the portrait is showing (the link), on the hero's timeline
const ENTER = { patch: 0, heads: 250, embed: 500, layers: 750, matrix: 1000 } as const;
const LIVE = { patch: [0, 1700], embed: [1700, 5000], heads: [5000, 6700], layers: [6700, 9500], matrix: [9500, 12100] } as const;

export function createIntro(cv: HTMLCanvasElement, stage: HTMLElement, d: IntroData) {
  const ctx = cv.getContext('2d')!;
  const host = cv.parentElement!;
  const css = getComputedStyle(document.documentElement);
  const ink = css.getPropertyValue('--ink').trim() || '#ece8df';
  const rule = css.getPropertyValue('--rule').trim() || '#2b2a2f';
  const accent = css.getPropertyValue('--accent').trim() || '#7b93ff';
  const bg = css.getPropertyValue('--bg').trim() || '#0f0f13';
  const ramp = attentionRamp();
  const { N, L, H, D } = d, P = N * N;

  const mapCanvas = (vals: ArrayLike<number>, w: number, h = w) => {
    const c = document.createElement('canvas'); c.width = w; c.height = h;
    const x = c.getContext('2d')!, im = x.createImageData(w, h);
    let lo = Infinity, hi = -Infinity;
    for (let i = 0; i < w * h; i++) { if (vals[i] < lo) lo = vals[i]; if (vals[i] > hi) hi = vals[i]; }
    for (let i = 0; i < w * h; i++) {
      const k = Math.round(((vals[i] - lo) / Math.max(1e-6, hi - lo)) * 255) * 4;
      im.data.set(ramp.subarray(k, k + 4), i * 4);
    }
    x.putImageData(im, 0, 0);
    return c;
  };

  // embedding: first principal component of the features, through the ramp
  const pcaCv = mapCanvas(Float32Array.from({ length: P }, (_, i) => d.pca[i * 3]), N);
  // self-attention between 14 x 14 pooled tokens, softmax(cos / tau) row by row
  const M = N / 2, MP = M * M;
  const pooled = new Float32Array(MP * D);
  for (let r = 0; r < N; r++) for (let c = 0; c < N; c++) {
    const i = r * N + c, j = (r >> 1) * M + (c >> 1);
    for (let k = 0; k < D; k++) pooled[j * D + k] += d.feat[i * D + k] / d.norms[i];
  }
  for (let j = 0; j < MP; j++) {
    let n = 0; for (let k = 0; k < D; k++) n += pooled[j * D + k] ** 2;
    n = Math.sqrt(n) || 1; for (let k = 0; k < D; k++) pooled[j * D + k] /= n;
  }
  const att = new Float32Array(MP * MP);
  for (let i = 0; i < MP; i++) {
    let mx = -Infinity;
    for (let j = 0; j < MP; j++) { let s = 0; for (let k = 0; k < D; k++) s += pooled[i * D + k] * pooled[j * D + k]; att[i * MP + j] = s / 0.22; if (att[i * MP + j] > mx) mx = att[i * MP + j]; }
    let z = 0; for (let j = 0; j < MP; j++) { att[i * MP + j] = Math.exp(att[i * MP + j] - mx); z += att[i * MP + j]; }
    let rm = 0; for (let j = 0; j < MP; j++) { att[i * MP + j] /= z; rm = Math.max(rm, att[i * MP + j]); }
    for (let j = 0; j < MP; j++) att[i * MP + j] = Math.sqrt(att[i * MP + j] / rm);   // each row to its own peak, for display
  }
  const matCv = mapCanvas(att, MP);
  const rowCv = document.createElement('canvas'); rowCv.width = M; rowCv.height = M;
  const rowCtx = rowCv.getContext('2d')!, rowImg = rowCtx.createImageData(M, M);
  // heads and layers
  const headCvs = Array.from({ length: H }, (_, k) => mapCanvas(d.heads.subarray(k * P, (k + 1) * P), N));
  const layerCvs = Array.from({ length: L }, (_, l) => mapCanvas(d.cls.subarray(l * P, (l + 1) * P), N));

  let cw = 0, ch = 0;
  const resize = () => {
    const dpr = Math.min(devicePixelRatio || 1, 2);
    cw = host.clientWidth; ch = host.clientHeight;
    cv.width = Math.round(cw * dpr); cv.height = Math.round(ch * dpr);
    cv.style.width = `${cw}px`; cv.style.height = `${ch}px`;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  };
  new ResizeObserver(resize).observe(host);
  resize();

  const img = (c: CanvasImageSource, x: number, y: number, w: number, h = w, smooth = true) => {
    ctx.imageSmoothingEnabled = smooth; ctx.imageSmoothingQuality = 'high'; ctx.drawImage(c, x, y, w, h);
  };

  const draw = (t: number) => {
    ctx.clearRect(0, 0, cw, ch);
    const hr = host.getBoundingClientRect(), sr = stage.getBoundingClientRect();
    const sx = sr.left - hr.left, sy = sr.top - hr.top, sw = sr.width;
    // the photo occupies the middle 72% of the stage
    const px0 = sx + sw * 0.14, px1 = sx + sw * 0.86, py0 = sy + sw * 0.14, py1 = sy + sw * 0.86;
    const now = performance.now() / 1000;

    const gap = 40, rightX = sx + sw * 0.9 + gap;
    const colW = Math.min(290, sx + sw * 0.1 - gap - 8, cw - rightX - 8);
    if (colW < 190) return;   // no room beside the portrait (narrow screens): the portrait alone
    const lx = sx + sw * 0.1 - gap - colW, rx = rightX;
    const top = py0 - 10, avail = py1 - py0 + 20, vgap = 26;
    const cl = Math.min((avail - 2 * vgap) / 3, colW * 0.6);      // left panels: three stacked
    const cr = Math.min((avail - vgap) / 2, colW * 0.6);          // right panels: two stacked
    const ly = [0, 1, 2].map((i) => top + (avail - 3 * cl - 2 * vgap) / 2 + i * (cl + vgap));
    const ry = [0, 1].map((i) => top + (avail - 2 * cr - vgap) / 2 + i * (cr + vgap));

    const since = (k: keyof typeof ENTER) => (t - ENTER[k]) / 1000;              // seconds since the panel arrived
    const alpha = (k: keyof typeof ENTER) => clamp(since(k) / 0.4);
    const live = (k: keyof typeof LIVE) => t >= LIVE[k][0] && t < LIVE[k][1];
    const link = (fromX: number, y: number, toX: number, a: number) => {
      // a thin dotted line from the panel into the portrait, with a pulse running along it
      ctx.globalAlpha = 0.35 * a; ctx.strokeStyle = ink; ctx.lineWidth = 1;
      ctx.setLineDash([2, 4]); ctx.beginPath(); ctx.moveTo(fromX, y); ctx.lineTo(toX, y); ctx.stroke(); ctx.setLineDash([]);
      const f = (now * 0.9) % 1, x = fromX + (toX - fromX) * f;
      ctx.globalAlpha = a; ctx.fillStyle = accent; ctx.beginPath(); ctx.arc(x, y, 2.5, 0, Math.PI * 2); ctx.fill();
    };

    // patchify: the grid draws over the photo while the patches stream out as a token sequence, on a loop
    if (since('patch') >= 0) {
      const a = alpha('patch'), s = since('patch'), y = ly[0], c = cl, p = ease(clamp(s / 1.5));
      ctx.globalAlpha = a; img(d.image, lx, y, c);
      ctx.strokeStyle = ink; ctx.lineWidth = 0.5; ctx.globalAlpha = a * 0.45;
      ctx.beginPath();
      for (let k = 0; k <= N; k++) { const o = (k / N) * c, e = clamp(p * 2 - k / N); ctx.moveTo(lx + o, y); ctx.lineTo(lx + o, y + c * e); ctx.moveTo(lx, y + o); ctx.lineTo(lx + c * e, y + o); }
      ctx.stroke();
      const n = Math.floor(s * 420) % P, tx = lx + c + 10, tw = colW - c - 10, per = Math.max(1, Math.floor(tw / 9)), rows = Math.floor(c / 9);
      const first = Math.max(0, n - per * rows), sz = d.image.naturalWidth / N;
      for (let k = first; k < n; k++) {
        const q = k - first;
        ctx.globalAlpha = a * (0.35 + 0.65 * ((k - first) / Math.max(1, n - first)));
        ctx.drawImage(d.image, (k % N) * sz, Math.floor(k / N) * sz, sz, sz, tx + (q % per) * 9, y + Math.floor(q / per) * 9, 8, 8);
      }
      if (n > 0) { ctx.globalAlpha = a; ctx.strokeStyle = ink; ctx.lineWidth = 1; ctx.strokeRect(lx + ((n - 1) % N) * c / N, y + Math.floor((n - 1) / N) * c / N, c / N, c / N); }
      if (live('patch')) link(lx + colW + 6, y + c / 2, px0, a);
    }

    // embedding: the feature map fills in, and every token turns slowly in feature space
    if (since('embed') >= 0) {
      const a = alpha('embed'), s = since('embed'), y = ly[1], c = cl, p = clamp(s / 1.6);
      ctx.globalAlpha = a; ctx.fillStyle = bg; ctx.fillRect(lx, y, c, c);
      ctx.save(); ctx.beginPath(); ctx.rect(lx, y, c, Math.ceil(p * N) / N * c); ctx.clip(); img(pcaCv, lx, y, c, c, false); ctx.restore();
      const tx = lx + c + 10, tw = colW - c - 10, sh = Math.min(tw, c), spin = s * 0.6;
      ctx.globalAlpha = a * 0.9; ctx.strokeStyle = rule; ctx.lineWidth = 1; ctx.strokeRect(tx, y, tw, sh);
      for (let i = 0; i < P * p; i += 2) {
        const u = d.pca[i * 3] / 255 - 0.5, v = d.pca[i * 3 + 1] / 255 - 0.5, w = d.pca[i * 3 + 2] / 255 - 0.5;
        const X = u * Math.cos(spin) + w * Math.sin(spin), k = d.pca[i * 3] * 4;
        ctx.fillStyle = `rgb(${ramp[k]},${ramp[k + 1]},${ramp[k + 2]})`;
        ctx.fillRect(tx + tw / 2 + X * tw * 0.85 - 1, y + sh / 2 + v * sh * 0.85 - 1, 2, 2);
      }
      if (live('embed')) link(lx + colW + 6, y + c / 2, px0, a);
    }

    // self-attention: the matrix fills row by row, then a scan keeps running over it;
    // beside it, the current row folded back into the image (where that token looks)
    if (since('matrix') >= 0) {
      const a = alpha('matrix'), s = since('matrix'), y = ly[2], c = cl;
      const fill = clamp(s / 4), row = Math.min(MP - 1, Math.floor((fill < 1 ? fill : (s - 4) / 6 % 1) * MP));
      ctx.globalAlpha = a; ctx.fillStyle = bg; ctx.fillRect(lx, y, c, c);
      ctx.save(); ctx.beginPath(); ctx.rect(lx, y, c, (fill < 1 ? (row + 1) / MP : 1) * c); ctx.clip(); img(matCv, lx, y, c, c, false); ctx.restore();
      ctx.fillStyle = ink; ctx.fillRect(lx - 4, y + ((row + 0.5) / MP) * c - 0.5, c + 8, 1);
      for (let j = 0; j < MP; j++) { const k = Math.round(att[row * MP + j] * 255) * 4; rowImg.data.set(ramp.subarray(k, k + 4), j * 4); }
      rowCtx.putImageData(rowImg, 0, 0);
      const tx = lx + c + 10, rs = Math.min(colW - c - 10, c * 0.6);
      img(rowCv, tx, y, rs, rs, true);
      ctx.strokeStyle = ink; ctx.lineWidth = 1; ctx.strokeRect(tx + ((row % M) / M) * rs, y + (Math.floor(row / M) / M) * rs, rs / M, rs / M);
      if (live('matrix')) link(lx + colW + 6, y + c / 2, px0, a);
    }

    // heads: the six of the last layer light up in turn, then the highlight keeps moving between them
    if (since('heads') >= 0) {
      const a = alpha('heads'), s = since('heads'), y = ry[0], c = cr;
      const sz = Math.min((colW - 16) / 3, (c - 8) / 2), cur = Math.floor(s / 0.7) % H;
      for (let k = 0; k < H; k++) {
        const hx = rx + (k % 3) * (sz + 8), hy = y + (c - (2 * sz + 8)) / 2 + Math.floor(k / 3) * (sz + 8);
        const lit = clamp((s - k * 0.28) / 0.3);
        ctx.globalAlpha = a * (0.15 + 0.85 * lit) * (k === cur ? 1 : 0.8); img(headCvs[k], hx, hy, sz);
        if (k === cur && lit >= 1) { ctx.globalAlpha = a; ctx.strokeStyle = ink; ctx.lineWidth = 1; ctx.strokeRect(hx - 0.5, hy - 0.5, sz + 1, sz + 1); }
      }
      if (live('heads')) link(rx - 6, y + c / 2, px1, a);
    }

    // layers: [CLS] attention walks from layer 1 to 12, then keeps sweeping back and forth
    if (since('layers') >= 0) {
      const a = alpha('layers'), s = since('layers'), y = ry[1], c = cr;
      const f = (s < 2.3 ? ease(s / 2.3) : 1 - pingpong((s - 2.3) / 2.5) * 0.999) * (L - 1);
      const l0 = Math.min(L - 1, Math.floor(f)), w = f - l0;
      ctx.globalAlpha = a; img(layerCvs[l0], rx, y, c);
      if (l0 + 1 < L) { ctx.globalAlpha = a * w; img(layerCvs[l0 + 1], rx, y, c); }
      const tx = rx + c + 10, bh = (c - 11 * 3) / 12, curL = Math.round(f);
      for (let l = 0; l < L; l++) {
        ctx.globalAlpha = a * (l <= curL ? 1 : 0.25);
        ctx.fillStyle = l === curL ? ink : accent;
        ctx.fillRect(tx, y + l * (bh + 3), l === curL ? 26 : 14, bh);
      }
      if (live('layers')) link(rx - 6, y + c / 2, px1, a);
    }
    ctx.globalAlpha = 1;
  };

  return { draw, clear: () => ctx.clearRect(0, 0, cw, ch) };
}
