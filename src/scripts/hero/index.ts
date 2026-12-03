import { VERT, FRAG, LINE_VERT, LINE_FRAG } from './shaders';
import { attentionRamp } from '../palette';
import { createIntro } from './intro';

type Box = { label: string; score: number | null; box: [number, number, number, number] };
type ModelData = {
  grid: number; layers: number; heads: number; dim: number; image: string;
  cls: string; pca: string; feat: string; headsLast?: string; mask?: string; boxes?: Box[]; nn?: string;
};

const FOV = (28 * Math.PI) / 180;
const DIST = 5.6;

// timeline in ms: [start, end]
const T = {
  assemble: [0, 1500],
  gapOpen: [1300, 1800],
  cloudIn: [1700, 2800],
  embedIn: [1750, 2400],
  edges: [2500, 3200],
  cloudOut: [4300, 5100],
  fanIn: [5000, 5700],
  fanOut: [6300, 6900],
  attIn: [6700, 7200],
  liftIn: [6800, 7300],
  layers: [6900, 8900],
  beams: [6900, 7500],
  settle: [8800, 9600],
  detect: [9500, 10500],
  photo: [11100, 12000],
  done: 11500,
  end: 12100,
} as const;

const clamp = (x: number, a = 0, b = 1) => Math.min(b, Math.max(a, x));
const ease = (x: number) => (x < 0.5 ? 4 * x * x * x : 1 - Math.pow(-2 * x + 2, 3) / 2);
const out3 = (x: number) => 1 - Math.pow(1 - x, 3);
const prog = (t: number, [a, b]: readonly [number, number], f = ease) => f(clamp((t - a) / (b - a)));
const b64 = (s: string) => Uint8Array.from(atob(s), (c) => c.charCodeAt(0));
const hex = (s: string) => { const h = s.trim().replace('#', ''); return [0, 2, 4].map((i) => parseInt(h.slice(i, i + 2), 16) / 255); };

function perspective(fov: number, aspect: number, near: number, far: number) {
  const f = 1 / Math.tan(fov / 2), nf = 1 / (near - far);
  return new Float32Array([f / aspect, 0, 0, 0, 0, f, 0, 0, 0, 0, (far + near) * nf, -1, 0, 0, 2 * far * near * nf, 0]);
}
function rotation(rx: number, ry: number) {
  const cx = Math.cos(rx), sx = Math.sin(rx), cy = Math.cos(ry), sy = Math.sin(ry);
  return new Float32Array([cy, 0, -sy, sy * sx, cx, cy * sx, sy * cx, -sx, cy * cx]);
}

export async function startHero(root: HTMLElement) {
  const canvas = root.querySelector<HTMLCanvasElement>('canvas.gl')!;
  const overlay = root.querySelector<HTMLCanvasElement>('canvas.links');
  const strip = root.parentElement?.querySelector<HTMLElement>('[data-strip]') || null;
  const base = root.dataset.model || './model/';
  const html = document.documentElement;
  const css = getComputedStyle(html);
  const bg = hex(css.getPropertyValue('--bg') || '#f2efe8'), ink = hex(css.getPropertyValue('--ink') || '#141414');
  const accent = hex(css.getPropertyValue('--accent') || '#2747d6');
  const inkCss = css.getPropertyValue('--ink').trim(), bgCss = css.getPropertyValue('--bg').trim();
  const bodyFont = css.getPropertyValue('--body').trim() || 'system-ui';
  const reduced = matchMedia('(prefers-reduced-motion: reduce)').matches;
  // the end of the intro: the stage morphs back into its column as the name and text arrive
  const setIntro = (on: boolean, extra?: () => void) => {
    const apply = () => { html.classList.toggle('hero-intro', on); extra?.(); };
    const vt = (document as Document & { startViewTransition?: (cb: () => void) => unknown }).startViewTransition;
    if (reduced || !vt || html.classList.contains('hero-intro') === on) apply();
    else vt.call(document, apply);
  };
  const finish = () => setIntro(false, () => html.classList.add('hero-done'));
  const gl = canvas.getContext('webgl2', { antialias: true, premultipliedAlpha: true, alpha: true });
  const fallback = (img?: string) => {
    root.classList.add('is-fallback');
    if (img) { const el = new Image(); el.src = img; el.alt = ''; el.className = 'hero-fallback'; root.appendChild(el); }
    finish();
  };

  let data: ModelData, image: HTMLImageElement;
  try {
    data = await (await fetch(base + 'data.json')).json();
    image = new Image(); image.decoding = 'async'; image.src = base + data.image;
    await image.decode();
  } catch { return fallback(); }
  if (!gl) return fallback(base + data.image);

  const N = data.grid, P = N * N, L = data.layers, D = data.dim;
  const cls = b64(data.cls), pca = b64(data.pca);
  const H = data.headsLast ? data.heads : 1;
  const heads = data.headsLast ? b64(data.headsLast) : cls.slice((L - 1) * P, L * P);
  const last = cls.subarray((L - 1) * P, L * P);
  let mask: Uint8Array;
  if (data.mask) mask = b64(data.mask);
  else {
    const thr = [...last].sort((a, b) => a - b)[Math.floor(P * 0.6)];
    mask = Uint8Array.from(last, (v) => (v >= thr ? 255 : 0));
  }
  const boxes = data.boxes || [];

  const sh = (type: number, src: string) => {
    const s = gl.createShader(type)!; gl.shaderSource(s, src); gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s) || 'shader');
    return s;
  };
  const link = (vs: string, fs: string) => {
    const p = gl.createProgram()!;
    gl.attachShader(p, sh(gl.VERTEX_SHADER, vs)); gl.attachShader(p, sh(gl.FRAGMENT_SHADER, fs)); gl.linkProgram(p);
    if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p) || 'link');
    return p;
  };
  let tiles: WebGLProgram, lines: WebGLProgram;
  try { tiles = link(VERT, FRAG); lines = link(LINE_VERT, LINE_FRAG); }
  catch (e) { console.warn(e); return fallback(base + data.image); }

  // tiles: one quad, instanced per patch (x heads when they fan out)
  const tileVao = gl.createVertexArray(); gl.bindVertexArray(tileVao);
  const quad = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, quad);
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-0.5, -0.5, 0.5, -0.5, -0.5, 0.5, 0.5, 0.5]), gl.STATIC_DRAW);
  gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
  const inst = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, inst);
  gl.bufferData(gl.ARRAY_BUFFER, Float32Array.from({ length: P * H }, (_, i) => i), gl.STATIC_DRAW);
  gl.enableVertexAttribArray(1); gl.vertexAttribPointer(1, 1, gl.FLOAT, false, 0, 0); gl.vertexAttribDivisor(1, 1);

  // lines: nearest neighbours in feature space (the embedding graph) and [CLS] -> patch beams
  const feat = new Int8Array(b64(data.feat).buffer);
  const norms = Float32Array.from({ length: P }, (_, i) => { let s = 0; for (let k = 0; k < D; k++) s += feat[i * D + k] ** 2; return Math.sqrt(s) || 1; });
  const K = 2, edgePairs = new Float32Array(P * K * 2);
  const nn = data.nn ? new Uint16Array(b64(data.nn).buffer) : null;
  if (nn) for (let i = 0; i < P; i++) edgePairs.set([i, nn[i * 2], i, nn[i * 2 + 1]], i * 4);
  else for (let i = 0; i < P; i++) {
    let b1 = -1, b2 = -1, s1 = -2, s2 = -2;
    for (let j = 0; j < P; j++) {
      if (j === i) continue;
      let s = 0; for (let k = 0; k < D; k++) s += feat[i * D + k] * feat[j * D + k];
      s /= norms[i] * norms[j];
      if (s > s1) { s2 = s1; b2 = b1; s1 = s; b1 = j; } else if (s > s2) { s2 = s; b2 = j; }
    }
    edgePairs.set([i, b1, i, b2], i * 4);
  }
  // the panels around the portrait during the intro
  const panels = root.closest('.hero')?.querySelector<HTMLCanvasElement>('.intro-panels');
  let intro: ReturnType<typeof createIntro> | null = null;
  if (panels && !reduced) {
    try { intro = createIntro(panels, root, { N, L, H, D, cls, heads, pca, feat, norms, image }); } catch (e) { console.warn(e); }
  }
  const beamPairs = Float32Array.from({ length: P * 2 }, (_, k) => (k % 2 === 0 ? -1 : (k - 1) / 2));
  const pairVao = (arr: Float32Array) => {
    const v = gl.createVertexArray(); gl.bindVertexArray(v);
    const b = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, b); gl.bufferData(gl.ARRAY_BUFFER, arr, gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0); gl.vertexAttribDivisor(0, 1);
    return v;
  };
  const edgeVao = pairVao(edgePairs), beamVao = pairVao(beamPairs);
  gl.bindVertexArray(null);

  // data texture
  gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
  const rows = L + 2 + H;
  const tex = new Uint8Array(P * rows * 4);
  for (let l = 0; l < L; l++) for (let i = 0; i < P; i++) tex[(l * P + i) * 4] = cls[l * P + i];
  for (let i = 0; i < P; i++) {
    for (let c = 0; c < 3; c++) tex[(L * P + i) * 4 + c] = pca[i * 3 + c];
    tex[(L * P + i) * 4 + 3] = mask[i];
  }
  for (let k = 0; k < H; k++) for (let i = 0; i < P; i++) tex[((L + 2 + k) * P + i) * 4] = heads[k * P + i];
  gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, gl.createTexture());
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, P, rows, 0, gl.RGBA, gl.UNSIGNED_BYTE, tex);
  gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D, gl.createTexture());
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, image);
  gl.generateMipmap(gl.TEXTURE_2D);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);

  // uniforms shared by both programs
  const common = ['uData', 'uProj', 'uRot', 'uDist', 'uGrid', 'uLayers', 'uHeads', 'uTime', 'uAssemble', 'uCloud', 'uSpin', 'uFan', 'uLift', 'uLayer', 'uSpread'];
  const loc = (p: WebGLProgram, names: string[]) => Object.fromEntries(names.map((n) => [n, gl.getUniformLocation(p, n)]));
  const UT = loc(tiles, [...common, 'uImage', 'uGap', 'uBg', 'uInk', 'uAccent', 'wEmbed', 'wHead', 'wAtt', 'uSettle', 'uPhoto', 'uGrid', 'uDark']);
  const UL = loc(lines, [...common, 'uKind', 'uInkL', 'uAccentL', 'uEdges', 'uBeams']);
  const greyInk = bg.map((b, i) => b + (ink[i] - b) * 0.55);
  gl.useProgram(tiles);
  gl.uniform1i(UT.uData, 0); gl.uniform1i(UT.uImage, 1);
  gl.uniform3fv(UT.uBg, bg); gl.uniform3fv(UT.uInk, greyInk); gl.uniform3fv(UT.uAccent, accent);
  gl.uniform1f(UT.uDark, (bg[0] + bg[1] + bg[2]) / 3 < 0.5 ? 1 : 0);
  gl.useProgram(lines);
  gl.uniform1i(UL.uData, 0);
  gl.uniform3fv(UL.uInkL, ink); gl.uniform3fv(UL.uAccentL, accent);
  for (const [U, p] of [[UT, tiles], [UL, lines]] as const) {
    gl.useProgram(p);
    gl.uniform1f(U.uDist, DIST); gl.uniform1f(U.uGrid, N); gl.uniform1f(U.uLayers, L); gl.uniform1f(U.uHeads, H);
  }
  gl.enable(gl.BLEND); gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA); gl.disable(gl.DEPTH_TEST);

  // attention across the layers: one small map per layer, drawn once
  const stripCells: HTMLElement[] = [];
  if (strip) {
    const holder = strip.querySelector<HTMLElement>('[data-maps]')!;
    const small = document.createElement('canvas'); small.width = N; small.height = N;
    const sctx = small.getContext('2d')!;
    for (let l = 0; l < L; l++) {
      const im = sctx.createImageData(N, N);
      for (let i = 0; i < P; i++) {
        const v = Math.pow(cls[l * P + i] / 255, 1.2);
        // low attention in the paper colour, high in cobalt
        for (let c = 0; c < 3; c++) im.data[i * 4 + c] = Math.round((bg[c] + (accent[c] - bg[c]) * v) * 255);
        im.data[i * 4 + 3] = 255;
      }
      sctx.putImageData(im, 0, 0);
      const fig = document.createElement('figure');
      const cv = document.createElement('canvas'); cv.width = 84; cv.height = 84;
      const c2 = cv.getContext('2d')!; c2.imageSmoothingEnabled = true; c2.imageSmoothingQuality = 'high';
      c2.drawImage(small, 0, 0, 84, 84);
      fig.append(cv); holder.append(fig); stripCells.push(fig);
    }
  }

  let aspect = 1, fovNow = FOV, spread = 1, cssW = 1, cssH = 1;
  const octx = overlay?.getContext('2d') || null;
  const resize = () => {
    const dpr = Math.min(devicePixelRatio || 1, 2);
    cssW = canvas.clientWidth; cssH = canvas.clientHeight;
    canvas.width = Math.max(1, Math.round(cssW * dpr)); canvas.height = Math.max(1, Math.round(cssH * dpr));
    if (overlay) { overlay.width = canvas.width; overlay.height = canvas.height; }
    aspect = cssW / Math.max(1, cssH);
    gl.viewport(0, 0, canvas.width, canvas.height);
    const baseF = cssW < 600 ? FOV * 0.86 : FOV;
    spread = cssW < 600 ? 0.74 : 1;
    fovNow = Math.min(aspect < 1 ? 2 * Math.atan(Math.tan(baseF / 2) / aspect) : baseF, 1.4);
    const pm = perspective(fovNow, aspect, 0.1, 40);
    for (const [U, p] of [[UT, tiles], [UL, lines]] as const) { gl.useProgram(p); gl.uniformMatrix4fv(U.uProj, false, pm); gl.uniform1f(U.uSpread, spread); }
  };
  new ResizeObserver(resize).observe(canvas);
  resize();

  const toPx = (u: number, v: number) => {
    const f = 1 / Math.tan(fovNow / 2);
    const wx = (u - 0.5) * 2, wy = (0.5 - v) * 2;
    return [((wx * f) / (DIST * aspect) * 0.5 + 0.5) * cssW, (0.5 - (wy * f) / DIST * 0.5) * cssH];
  };

  // detection boxes: outline traced around, label tag in ink
  const drawBox = (b: Box, p: number, a: number) => {
    if (!octx) return;
    const [x0, y0] = toPx(b.box[0], b.box[1]), [x1, y1] = toPx(b.box[2], b.box[3]);
    const w = x1 - x0, h = y1 - y0;
    octx.globalAlpha = a; octx.strokeStyle = inkCss; octx.lineWidth = 1.5;
    const pts = [[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]];
    let left = 2 * (w + h) * p;
    octx.beginPath(); octx.moveTo(x0, y0);
    for (let k = 1; k < pts.length && left > 0; k++) {
      const [ax, ay] = pts[k - 1], [bx, by] = pts[k];
      const len = Math.hypot(bx - ax, by - ay), f = Math.min(1, left / len);
      octx.lineTo(ax + (bx - ax) * f, ay + (by - ay) * f);
      left -= len;
    }
    octx.stroke();
    const text = b.score != null ? `${b.label} ${b.score.toFixed(2)}` : b.label;
    octx.font = `500 12px ${bodyFont}`;
    const tw = octx.measureText(text).width + 12;
    octx.globalAlpha = a * clamp((p - 0.5) * 2);
    const ly = Math.max(0, y0 - 22);
    octx.fillStyle = inkCss; octx.fillRect(x0, ly, tw, 20);
    octx.fillStyle = bgCss; octx.fillText(text, x0 + 6, ly + 14);
    octx.globalAlpha = 1;
  };

  let start = performance.now();
  if (reduced) start -= T.end;
  let doneFired = false, visible = true, raf = 0, rx = 0, ry = 0, settled = false;

  const frame = (now: number) => {
    raf = 0;
    const t = now - start, time = now / 1000;
    const assemble = prog(t, T.assemble, out3);
    const cloud = prog(t, T.cloudIn) - prog(t, T.cloudOut);
    const fan = prog(t, T.fanIn) - prog(t, T.fanOut);
    const settle = prog(t, T.settle);
    const lift = prog(t, T.liftIn) * (1 - settle);
    const layerP = prog(t, T.layers, (x) => x);
    const layer = layerP * (L - 1);
    const tilt = prog(t, T.attIn) * (1 - settle);
    const photo = prog(t, T.photo);
    const detect = prog(t, T.detect, out3);
    const edges = prog(t, T.edges) * (1 - prog(t, [T.cloudOut[0], T.cloudOut[0] + 400]));
    const beams = prog(t, T.beams) * (1 - settle);
    const wEmbed = prog(t, T.embedIn) * (1 - prog(t, T.cloudOut));

    if (!doneFired && t >= T.done) { doneFired = true; finish(); }
    if (intro) { if (html.classList.contains('hero-intro')) intro.draw(t); else intro.clear(); }

    rx += (-0.95 * tilt - 0.38 * fan - 0.12 * cloud - rx) * 0.12;
    ry += (0.3 * tilt * Math.sin(time * 0.6) + 0.95 * spread * fan - ry) * 0.12;
    const rot = rotation(rx, ry);
    const spin = ((t - T.cloudIn[0]) / 1000) * 0.9;

    for (const [U, p] of [[UT, tiles], [UL, lines]] as const) {
      gl.useProgram(p);
      gl.uniform1f(U.uTime, time); gl.uniform1f(U.uAssemble, assemble); gl.uniform1f(U.uCloud, cloud);
      gl.uniform1f(U.uSpin, spin); gl.uniform1f(U.uFan, fan); gl.uniform1f(U.uLift, lift); gl.uniform1f(U.uLayer, layer);
      gl.uniformMatrix3fv(U.uRot, false, rot);
    }
    gl.clearColor(0, 0, 0, 0);
    gl.clear(gl.COLOR_BUFFER_BIT);

    gl.useProgram(tiles);
    gl.uniform1f(UT.uGap, 0);
    gl.uniform1f(UT.uSettle, settle); gl.uniform1f(UT.uPhoto, photo);
    gl.uniform1f(UT.wEmbed, wEmbed); gl.uniform1f(UT.wHead, fan); gl.uniform1f(UT.wAtt, prog(t, T.attIn));
    gl.bindVertexArray(tileVao);
    gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, fan > 0.01 ? P * H : P);

    if (edges > 0.01 || beams > 0.01) {
      gl.useProgram(lines);
      gl.uniform1f(UL.uEdges, edges); gl.uniform1f(UL.uBeams, beams);
      if (edges > 0.01) { gl.uniform1i(UL.uKind, 0); gl.bindVertexArray(edgeVao); gl.drawArraysInstanced(gl.LINES, 0, 2, P * K); }
      if (beams > 0.01) { gl.uniform1i(UL.uKind, 1); gl.bindVertexArray(beamVao); gl.drawArraysInstanced(gl.LINES, 0, 2, P); }
    }
    gl.bindVertexArray(null);

    if (octx && overlay) {
      const dpr = overlay.width / Math.max(1, cssW);
      octx.setTransform(dpr, 0, 0, dpr, 0, 0);
      octx.clearRect(0, 0, cssW, cssH);
      const ba = detect * (1 - photo);
      if (ba > 0.01) boxes.forEach((b, i) => drawBox(b, clamp(detect * 1.6 - i * 0.35), ba));
    }

    if (stripCells.length) {
      strip!.classList.toggle('is-on', prog(t, T.attIn) > 0.01);
      const cur = layerP > 0 && layerP < 1 ? Math.round(layer) : -1;
      stripCells.forEach((c, i) => { c.classList.toggle('cur', i === cur); c.classList.toggle('seen', layerP >= 1 || i <= cur); });
    }

    if (t >= T.end) { settled = true; startGaze(); return; }
    if (visible) raf = requestAnimationFrame(frame);
  };

  const io = new IntersectionObserver(([e]) => {
    visible = e.isIntersecting && !document.hidden;
    if (visible && !raf && !settled) raf = requestAnimationFrame(frame);
  });
  io.observe(canvas);
  document.addEventListener('visibilitychange', () => {
    visible = !document.hidden;
    if (visible && !raf && !settled) raf = requestAnimationFrame(frame);
  });
  new ResizeObserver(() => { if (settled && !raf) raf = requestAnimationFrame((n) => { start = n - T.end; frame(n); }); }).observe(canvas);

  // ── After the intro: the model keeps looking. ──────────────────────────────────────────────
  // A query point wanders the photo the way eyes do (quick saccades to salient patches, chosen by the
  // last layer's [CLS] attention, then a fixation with a little drift). For wherever it rests, every
  // patch lights up by how similar DINO's features are to the query's: the real patch-similarity map,
  // computed live from the stored features. Lines run to the closest matches elsewhere on the photo.
  // Move the pointer over the portrait to steer it.
  const simMap = new Float32Array(P), heat = new Float32Array(P), qf = new Float32Array(D);
  const heatCv = document.createElement('canvas'); heatCv.width = N; heatCv.height = N;
  const hctx = heatCv.getContext('2d')!;
  const heatImg = hctx.createImageData(N, N);
  const ramp = attentionRamp();
  const inkRgb = ink.map((c) => c * 255), bgRgb = bg.map((c) => c * 255);
  const salience = Float32Array.from(last, (v, i) => {
    const r = Math.floor(i / N), c = i % N;
    return r < 2 || c < 2 || r > N - 3 || c > N - 3 ? 0 : (v / 255) ** 2 + 0.015;   // not the frame's edge
  });
  const pickTarget = (fromU: number, fromV: number) => {
    for (let tries = 0; tries < 40; tries++) {
      let r = Math.random() * salience.reduce((a, b) => a + b, 0), i = 0;
      while (i < P - 1 && (r -= salience[i]) > 0) i++;
      const u = ((i % N) + 0.5) / N, v = (Math.floor(i / N) + 0.5) / N;
      if (Math.hypot(u - fromU, v - fromV) > 0.18 || tries === 39) return [u, v];
    }
    return [0.5, 0.45];
  };
  let gq = { u: 0.5, v: 0.42 }, from = { ...gq }, to = { ...gq };
  let legStart = 0, legMove = 700, legHold = 1800, gazeOn = 0, gazeRaf = 0, gazeT0 = 0;
  let pointer: { u: number; v: number } | null = null;
  const stageRect = () => { const [x0, y0] = toPx(0, 0), [x1, y1] = toPx(1, 1); return { x0, y0, w: x1 - x0, h: y1 - y0 }; };
  root.addEventListener('pointermove', (e) => {
    if (!settled) return;
    const r = canvas.getBoundingClientRect(), q = stageRect();
    const u = (e.clientX - r.left - q.x0) / q.w, v = (e.clientY - r.top - q.y0) / q.h;
    pointer = u >= 0 && u <= 1 && v >= 0 && v <= 1 ? { u, v } : null;
  });
  root.addEventListener('pointerleave', () => {
    if (pointer) { from = { ...gq }; to = { ...gq }; legStart = performance.now(); legMove = 1; legHold = 900; }
    pointer = null;
  });

  const similarity = (u: number, v: number) => {
    // bilinear blend of the four nearest patches' features, so the query glides between patches
    const x = clamp(u * N - 0.5, 0, N - 1), y = clamp(v * N - 0.5, 0, N - 1);
    const xi = Math.min(N - 2, Math.floor(x)), yi = Math.min(N - 2, Math.floor(y)), fx = x - xi, fy = y - yi;
    qf.fill(0);
    for (const [i, w] of [[yi * N + xi, (1 - fx) * (1 - fy)], [yi * N + xi + 1, fx * (1 - fy)], [(yi + 1) * N + xi, (1 - fx) * fy], [(yi + 1) * N + xi + 1, fx * fy]] as const)
      for (let k = 0; k < D; k++) qf[k] += (feat[i * D + k] / norms[i]) * w;
    let qn = 0; for (let k = 0; k < D; k++) qn += qf[k] * qf[k];
    qn = Math.sqrt(qn) || 1;
    for (let j = 0; j < P; j++) { let s = 0; for (let k = 0; k < D; k++) s += qf[k] * feat[j * D + k]; simMap[j] = s / (qn * norms[j]); }
  };

  // On phones: no target or lines, just the model's own attention breathing over the photo in the page background's
  // own colours (the four glows drifting behind everything: cobalt, violet, teal, ember), drifting slowly from one
  // head of the last layer to the next.
  const phone = matchMedia('(max-width: 860px)');
  const glows = [
    { c: [39, 71, 214], s: 1, w: [0.11, 0.07], p: [0, 1.3] },
    { c: [122, 63, 176], s: 0.9, w: [0.08, 0.1], p: [2.1, 0.4] },
    { c: [31, 143, 134], s: 0.75, w: [0.06, 0.09], p: [4.2, 2.6] },
    { c: [217, 119, 74], s: 0.6, w: [0.09, 0.05], p: [1.1, 3.9] },
  ];
  const bgRgb255 = bg.map((c) => c * 255), glowAt = new Float32Array(P * 3);
  const breathe = (now: number) => {
    const time = reduced ? 0 : now / 1000;
    const u = time / 3.5, k = Math.floor(u), w = ease(clamp((u - k) * 1.6 - 0.3));
    const A = heads.subarray((k % H) * P, ((k % H) + 1) * P), B = heads.subarray(((k + 1) % H) * P, (((k + 1) % H) + 1) * P);
    let lo = Infinity, hi = -Infinity;
    for (let j = 0; j < P; j++) { const v = 0.5 * last[j] + 0.5 * (A[j] + (B[j] - A[j]) * w); simMap[j] = v; if (v < lo) lo = v; if (v > hi) hi = v; }
    const span = Math.max(1, hi - lo), pulse = 0.5 + 0.5 * Math.sin(time * 2.2);
    const centres = glows.map((g) => [0.5 + 0.42 * Math.sin(time * g.w[0] * 2.4 + g.p[0]), 0.5 + 0.42 * Math.cos(time * g.w[1] * 2.4 + g.p[1])]);
    for (let j = 0; j < P; j++) {
      const x = ((j % N) + 0.5) / N, y = (Math.floor(j / N) + 0.5) / N;
      let r = 0, gg = 0, bb = 0, ws = 0;
      glows.forEach((g, k) => { const dx = x - centres[k][0], dy = y - centres[k][1], w = g.s * Math.exp(-(dx * dx + dy * dy) / 0.09) + 0.02; r += g.c[0] * w; gg += g.c[1] * w; bb += g.c[2] * w; ws += w; });
      glowAt[j * 3] = r / ws; glowAt[j * 3 + 1] = gg / ws; glowAt[j * 3 + 2] = bb / ws;
    }
    const on = reduced ? 1 : ease(clamp((now - gazeT0) / 1400));
    for (let j = 0; j < P; j++) {
      const target = (simMap[j] - lo) / span;
      heat[j] += (target - heat[j]) * (on < 1 ? 1 : 0.12);
      // the whole photo takes a dark veil; where the model looks hardest the background's glows come through, and breathe
      const t = Math.pow(clamp(heat[j]), 0.6) * (0.8 + 0.2 * pulse), lift = 1 + 0.35 * t;
      const c = [0, 1, 2].map((q) => Math.min(255, bgRgb255[q] + (glowAt[j * 3 + q] * lift - bgRgb255[q]) * t));
      heatImg.data[j * 4] = c[0]; heatImg.data[j * 4 + 1] = c[1]; heatImg.data[j * 4 + 2] = c[2];
      heatImg.data[j * 4 + 3] = 255 * (0.3 + 0.6 * t) * (0.7 + 0.3 * pulse) * on;
    }
    hctx.putImageData(heatImg, 0, 0);
    const dpr = overlay!.width / Math.max(1, cssW), q = stageRect();
    octx!.setTransform(dpr, 0, 0, dpr, 0, 0);
    octx!.clearRect(0, 0, cssW, cssH);
    if (!Number.isFinite(q.x0 + q.y0 + q.w + q.h)) return;
    octx!.imageSmoothingEnabled = true; octx!.imageSmoothingQuality = 'high';
    octx!.drawImage(heatCv, q.x0, q.y0, q.w, q.h);
  };

  const gaze = (now: number) => {
    gazeRaf = 0;
    if (!settled || !octx || !overlay) return;
    const time = now / 1000;
    gazeOn = Math.min(1, gazeOn + 0.02);
    if (phone.matches) { breathe(now); if (visible && !reduced) gazeRaf = requestAnimationFrame(gaze); return; }
    if (pointer) { gq.u += (pointer.u - gq.u) * 0.25; gq.v += (pointer.v - gq.v) * 0.25; }
    else {
      const e = now - legStart;
      if (e > legMove + legHold) {
        from = { ...gq }; [to.u, to.v] = pickTarget(gq.u, gq.v);
        legStart = now; legMove = 450 + Math.hypot(to.u - from.u, to.v - from.v) * 900; legHold = 1300 + Math.random() * 1400;
      }
      const m = ease(clamp((now - legStart) / legMove));
      const drift = 0.006 * clamp((now - legStart - legMove) / 400);
      gq.u = from.u + (to.u - from.u) * m + drift * Math.sin(time * 2.3);
      gq.v = from.v + (to.v - from.v) * m + drift * Math.cos(time * 1.9);
    }
    similarity(gq.u, gq.v);

    // heat follows the similarity map with a little lag, so it flows rather than flickers
    let best: number[] = [], top = 0.3;
    const qi = Math.floor(clamp(gq.v) * N * 0.9999) * N + Math.floor(clamp(gq.u) * N * 0.9999);
    // scale to the strongest match away from the query itself, so there is always something lit
    for (let j = 0; j < P; j++) {
      const dx = (j % N) - (qi % N), dy = Math.floor(j / N) - Math.floor(qi / N);
      if (dx * dx + dy * dy > 4 && simMap[j] > top) top = simMap[j];
    }
    for (let j = 0; j < P; j++) {
      const target = clamp((simMap[j] - 0.12) / (top - 0.12)) ** 1.3;
      heat[j] += (target - heat[j]) * 0.16;
      // unlike patches sink into a dark veil; like ones glow through the page's ramp, cobalt -> violet -> ember -> bone
      const t = heat[j], h = clamp((t - 0.3) / 0.7);
      if (t < 0.3) { heatImg.data[j * 4] = bgRgb[0]; heatImg.data[j * 4 + 1] = bgRgb[1]; heatImg.data[j * 4 + 2] = bgRgb[2]; }
      else { const k = Math.round((0.3 + 0.7 * h) * 255) * 4; heatImg.data[j * 4] = ramp[k]; heatImg.data[j * 4 + 1] = ramp[k + 1]; heatImg.data[j * 4 + 2] = ramp[k + 2]; }
      heatImg.data[j * 4 + 3] = 255 * (t < 0.3 ? 0.55 * (1 - t / 0.3) : 0.82 * h ** 0.55) * gazeOn;
      const dx = (j % N) - (qi % N), dy = Math.floor(j / N) - Math.floor(qi / N);
      if (dx * dx + dy * dy > 16) best.push(j);
    }
    hctx.putImageData(heatImg, 0, 0);
    best = best.sort((a, b) => simMap[b] - simMap[a]).slice(0, 7).filter((j) => simMap[j] > 0.45);

    const dpr = overlay.width / Math.max(1, cssW), q = stageRect();
    octx.setTransform(dpr, 0, 0, dpr, 0, 0);
    octx.clearRect(0, 0, cssW, cssH);
    octx.imageSmoothingEnabled = true; octx.imageSmoothingQuality = 'high';
    octx.drawImage(heatCv, q.x0, q.y0, q.w, q.h);

    const cell = q.w / N, qx = q.x0 + gq.u * q.w, qy = q.y0 + gq.v * q.h;
    if (!Number.isFinite(qx + qy + cell)) { gq = { u: 0.5, v: 0.42 }; if (visible && !reduced) gazeRaf = requestAnimationFrame(gaze); return; }
    // beams to the closest matches, drawn outward from the query
    best.forEach((j, n) => {
      const x = q.x0 + ((j % N) + 0.5) * cell, y = q.y0 + (Math.floor(j / N) + 0.5) * cell;
      const a = gazeOn * clamp((simMap[j] - 0.45) / 0.4) * (0.55 + 0.2 * Math.sin(time * 3 + n));
      const grad = octx.createLinearGradient(qx, qy, x, y);
      grad.addColorStop(0, `rgba(${inkRgb.join(',')},0)`); grad.addColorStop(1, `rgba(${inkRgb.join(',')},${a})`);
      octx.strokeStyle = grad; octx.lineWidth = 1; octx.beginPath(); octx.moveTo(qx, qy); octx.lineTo(x, y); octx.stroke();
      octx.strokeStyle = `rgba(${inkRgb.join(',')},${a})`;
      octx.strokeRect(x - cell * 0.5, y - cell * 0.5, cell, cell);
    });
    // the query patch: a ring that breathes, with ticks
    const rr = cell * (1.5 + 0.25 * Math.sin(time * 4));
    octx.strokeStyle = `rgba(${inkRgb.join(',')},${0.9 * gazeOn})`; octx.lineWidth = 1.25;
    octx.beginPath(); octx.arc(qx, qy, rr, 0, Math.PI * 2); octx.stroke();
    octx.beginPath();
    for (const [dx, dy] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) { octx.moveTo(qx + dx * rr * 1.25, qy + dy * rr * 1.25); octx.lineTo(qx + dx * rr * 1.9, qy + dy * rr * 1.9); }
    octx.stroke();

    if (visible && !reduced) gazeRaf = requestAnimationFrame(gaze);
  };
  function startGaze() {
    if (gazeRaf) return;
    if (!gazeT0) { gazeT0 = performance.now(); legStart = gazeT0; legHold = 600; }
    if (reduced) gazeOn = 1;
    gazeRaf = requestAnimationFrame(gaze);
  }
  const wake = () => { if (settled && visible && !gazeRaf) startGaze(); };
  new IntersectionObserver(([e]) => { if (e.isIntersecting) requestAnimationFrame(wake); }).observe(canvas);
  document.addEventListener('visibilitychange', () => requestAnimationFrame(wake));

  root.classList.add('is-running');
  raf = requestAnimationFrame(frame);

  document.querySelector<HTMLButtonElement>('[data-replay]')?.addEventListener('click', () => {
    start = performance.now(); settled = false; gazeOn = 0;
    if (gazeRaf) { cancelAnimationFrame(gazeRaf); gazeRaf = 0; }
    doneFired = false; html.classList.remove('hero-done');
    setIntro(true);
    if (!raf) raf = requestAnimationFrame(frame);
  });
}
