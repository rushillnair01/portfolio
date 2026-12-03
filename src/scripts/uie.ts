// Underwater enhancement demo. The image is a wall of tiles; each tile's turn angle decides what it shows:
//   0      raw (front)            pi    enhanced (back)            2pi   next scene's raw (front again)
// A wave turns tiles raw -> enhanced; a handle then splits before/after; another half-turn moves to the next scene.

const COLS = 32, ROWS = 20; // 16:10 image, square tiles
const FOV = (24 * Math.PI) / 180;
const DIST = 0.68 / Math.tan(FOV / 2);

const VERT = /* glsl */ `#version 300 es
precision highp float;
layout(location=0) in vec2 aCorner;
layout(location=1) in float aIndex;
uniform mat4 uProj;
uniform float uDist, uWave, uSplit, uSwap;
out vec2 vUvF, vUvB, vLocal;
out float vTurn, vK;

float hash(float n) { return fract(sin(n * 91.345 + 3.7) * 47453.5453); }

void main() {
  float cols = ${COLS}.0, rows = ${ROWS}.0;
  float col = mod(aIndex, cols), row = floor(aIndex / cols);
  float cx = (col + 0.5) / cols, cy = (row + 0.5) / rows;
  vec2 center = vec2((cx - 0.5) * 2.0, (0.5 - cy) * 2.0 * rows / cols);
  float h = hash(aIndex);

  float wave = smoothstep(0.0, 1.0, clamp((uWave * 1.4 - (cx * 0.78 + cy * 0.22 + h * 0.07)) / 0.4, 0.0, 1.0));
  float right = smoothstep(-0.03, 0.03, cx - uSplit);
  float swap = smoothstep(0.0, 1.0, clamp((uSwap * 1.5 - ((1.0 - cx) * 0.6 + cy * 0.4 + h * 0.1)) / 0.5, 0.0, 1.0));
  float k = wave * right + swap;              // turns, in half-rotations
  float ang = k * 3.14159265;

  float size = (2.0 / cols) * 1.003; // tiles overlap a hair so the image reads as one photo
  vec2 c = aCorner * size;
  vec3 p = vec3(c.x * cos(ang), c.y, -c.x * sin(ang));
  vec3 world = vec3(center, 0.0) + p + vec3(0.0, 0.0, abs(sin(ang)) * 0.09);

  gl_Position = uProj * vec4(world.xy, world.z - uDist, 1.0);
  vUvF = vec2((col + aCorner.x + 0.5) / cols, (row + 0.5 - aCorner.y) / rows);
  vUvB = vec2((col + 0.5 - aCorner.x) / cols, vUvF.y);
  vLocal = aCorner;
  vTurn = abs(sin(ang));
  vK = k;
}`;

const FRAG = /* glsl */ `#version 300 es
precision highp float;
uniform sampler2D uRaw, uEnh, uNext;
uniform vec3 uGlint;
in vec2 vUvF, vUvB, vLocal;
in float vTurn, vK;
out vec4 outColor;
void main() {
  float a = 1.0;
  // sample everything up front: texture lookups inside branches have undefined mip selection
  vec3 r = texture(uRaw, vUvF).rgb, e = texture(uEnh, vUvB).rgb, n = texture(uNext, vUvF).rgb;
  vec3 col = vK < 0.5 ? r : (vK < 1.5 ? e : n);
  col *= 1.0 - 0.38 * vTurn;
  col += uGlint * pow(vTurn, 6.0) * 0.3;
  outColor = vec4(col * a, a);
}`;

const clamp = (x: number, a = 0, b = 1) => Math.min(b, Math.max(a, x));
const ease = (x: number) => (x < 0.5 ? 4 * x * x * x : 1 - Math.pow(-2 * x + 2, 3) / 2);

function perspective(fov: number, aspect: number, near: number, far: number) {
  const f = 1 / Math.tan(fov / 2), nf = 1 / (near - far);
  return new Float32Array([f / aspect, 0, 0, 0, 0, f, 0, 0, 0, 0, (far + near) * nf, -1, 0, 0, 2 * far * near * nf, 0]);
}

type Scene = { raw: string; enh: string };
const cache = new Map<string, Promise<HTMLImageElement>>();
const load = (src: string) => {
  if (!cache.has(src)) {
    const im = new Image(); im.decoding = 'async'; im.src = src;
    cache.set(src, im.decode().then(() => im));
  }
  return cache.get(src)!;
};

export async function startUIE(root: HTMLElement) {
  const canvas = root.querySelector('canvas')!;
  const handle = root.querySelector<HTMLElement>('[data-handle]')!;
  const range = root.querySelector<HTMLInputElement>('input[type=range]')!;
  const thumbs = [...root.querySelectorAll<HTMLButtonElement>('[data-scene]')];
  const scenes: Scene[] = JSON.parse(root.dataset.scenes!);
  const reduced = matchMedia('(prefers-reduced-motion: reduce)').matches;
  const gl = canvas.getContext('webgl2', { antialias: true, alpha: true, premultipliedAlpha: true });

  const [raw0, enh0] = await Promise.all([load(scenes[0].raw), load(scenes[0].enh)]);
  if (!gl) {
    const img = new Image(); img.src = enh0.src; img.alt = ''; img.className = 'uie-fallback';
    root.querySelector('.uie-frame')!.appendChild(img);
    return;
  }

  const sh = (t: number, s: string) => { const o = gl.createShader(t)!; gl.shaderSource(o, s); gl.compileShader(o); if (!gl.getShaderParameter(o, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(o) || ''); return o; };
  const prog = gl.createProgram()!;
  gl.attachShader(prog, sh(gl.VERTEX_SHADER, VERT));
  gl.attachShader(prog, sh(gl.FRAGMENT_SHADER, FRAG));
  gl.linkProgram(prog);
  gl.useProgram(prog);

  const vao = gl.createVertexArray(); gl.bindVertexArray(vao);
  const qb = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, qb);
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-0.5, -0.5, 0.5, -0.5, -0.5, 0.5, 0.5, 0.5]), gl.STATIC_DRAW);
  gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
  const ib = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, ib);
  gl.bufferData(gl.ARRAY_BUFFER, Float32Array.from({ length: COLS * ROWS }, (_, i) => i), gl.STATIC_DRAW);
  gl.enableVertexAttribArray(1); gl.vertexAttribPointer(1, 1, gl.FLOAT, false, 0, 0); gl.vertexAttribDivisor(1, 1);

  // one texture per image, created on demand
  const texFor = new Map<string, WebGLTexture>();
  const texture = (im: HTMLImageElement) => {
    let t = texFor.get(im.src);
    if (t) return t;
    t = gl.createTexture()!; gl.activeTexture(gl.TEXTURE7); gl.bindTexture(gl.TEXTURE_2D, t);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, im);
    gl.generateMipmap(gl.TEXTURE_2D);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    texFor.set(im.src, t);
    return t;
  };
  const bind = (unit: number, im: HTMLImageElement) => { const t = texture(im); gl.activeTexture(gl.TEXTURE0 + unit); gl.bindTexture(gl.TEXTURE_2D, t); };

  const U = (n: string) => gl.getUniformLocation(prog, n);
  gl.uniform1i(U('uRaw'), 0); gl.uniform1i(U('uEnh'), 1); gl.uniform1i(U('uNext'), 2);
  gl.uniform1f(U('uDist'), DIST);
  const acc = (getComputedStyle(document.documentElement).getPropertyValue('--accent').trim() || '#f2825a').replace('#', '');
  gl.uniform3f(U('uGlint'), parseInt(acc.slice(0, 2), 16) / 255, parseInt(acc.slice(2, 4), 16) / 255, parseInt(acc.slice(4, 6), 16) / 255);
  const uProj = U('uProj'), uWave = U('uWave'), uSplit = U('uSplit'), uSwap = U('uSwap');
  gl.enable(gl.BLEND); gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
  gl.enable(gl.DEPTH_TEST);

  let current = 0, next = 1;
  bind(0, raw0); bind(1, enh0); bind(2, raw0);
  const prepare = (i: number) => load(scenes[i].raw).then((im) => { load(scenes[i].enh); return im; });
  prepare(1);

  let aspect = 1.6;
  const halfW = () => Math.tan(FOV / 2) * DIST * aspect;
  const resize = () => {
    const dpr = Math.min(devicePixelRatio || 1, 2);
    canvas.width = Math.max(1, Math.round(canvas.clientWidth * dpr));
    canvas.height = Math.max(1, Math.round(canvas.clientHeight * dpr));
    aspect = canvas.clientWidth / Math.max(1, canvas.clientHeight);
    gl.viewport(0, 0, canvas.width, canvas.height);
    gl.uniformMatrix4fv(uProj, false, perspective(FOV, aspect, 0.1, 20));
  };
  new ResizeObserver(resize).observe(canvas);
  resize();

  const toSplit = (clientX: number) => {
    const r = canvas.getBoundingClientRect();
    return clamp((((clientX - r.left) / r.width) * 2 - 1) * halfW() / 2 + 0.5);
  };
  const toScreen = (s: number) => 50 + (((s - 0.5) * 2) / halfW()) * 50;

  // phases: wait (not yet seen) -> wave -> open -> compare -> close -> swap -> wave ...
  type Phase = 'wait' | 'wave' | 'open' | 'compare' | 'close' | 'swap';
  let phase: Phase = 'wait', phaseAt = 0, split = -0.1, target = -0.1, userAt = -1e9, wave = 0, swap = 0;
  let visible = false, raf = 0;
  const go = (p: Phase, now = performance.now()) => { phase = p; phaseAt = now; };
  const mark = () => thumbs.forEach((b, i) => b.setAttribute('aria-pressed', String(i === current)));
  mark();

  const requestScene = async (i: number) => {
    if (i === current || phase === 'swap' || phase === 'close') return;
    next = i;
    const im = await prepare(i);
    bind(2, im);
    go('close');
  };
  thumbs.forEach((b, i) => b.addEventListener('click', () => { userAt = -1e9; requestScene(i); }));

  const onPointer = (e: PointerEvent) => {
    if (phase !== 'compare' && phase !== 'open') return;
    if (e.pointerType === 'mouse' || e.buttons || e.type === 'pointerdown') {
      target = toSplit(e.clientX); userAt = performance.now();
      range.value = String(Math.round(target * 100));
      if (phase === 'open') go('compare');
    }
  };
  canvas.addEventListener('pointermove', onPointer);
  canvas.addEventListener('pointerdown', onPointer);
  range.addEventListener('input', () => { if (phase === 'compare' || phase === 'open') { target = Number(range.value) / 100; userAt = performance.now(); } });

  const frame = (now: number) => {
    raf = 0;
    const dt = now - phaseAt;
    if (phase === 'wave') {
      wave = reduced ? 1 : ease(clamp(dt / 1700)); target = -0.1;
      if (dt > 1900) go('open', now);
    } else if (phase === 'open') {
      target = -0.1 + 0.6 * ease(clamp(dt / 700));
      if (dt > 700) go('compare', now);
    } else if (phase === 'compare') {
      const idleFor = now - userAt;
      if (idleFor > 3500) target = reduced ? 0.5 : 0.5 + 0.18 * Math.sin((now - phaseAt) / 1600);
      // move on to the next scene after a while, unless someone is comparing
      if (!reduced && dt > 8500 && idleFor > 6000 && scenes.length > 1) requestScene((current + 1) % scenes.length);
    } else if (phase === 'close') {
      target = -0.1;
      if (Math.abs(split - target) < 0.01) go('swap', now);
    } else if (phase === 'swap') {
      swap = reduced ? 1 : ease(clamp(dt / 1500));
      if (dt > 1650) {
        current = next; mark();
        Promise.all([load(scenes[current].raw), load(scenes[current].enh)]).then(([r, e]) => { bind(0, r); bind(1, e); bind(2, r); });
        swap = 0; wave = 0; prepare((current + 1) % scenes.length);
        go('wave', now + 350);
      }
    }
    split += (target - split) * (now - userAt < 3500 ? 0.25 : phase === 'close' ? 0.12 : 0.06);

    gl.uniform1f(uWave, wave); gl.uniform1f(uSplit, split); gl.uniform1f(uSwap, swap);
    gl.clearColor(0, 0, 0, 0);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, COLS * ROWS);

    handle.style.left = toScreen(split) + '%';
    root.classList.toggle('is-open', phase === 'open' || phase === 'compare');
    if (visible) raf = requestAnimationFrame(frame);
  };

  new IntersectionObserver(([e]) => {
    visible = e.isIntersecting;
    if (visible && phase === 'wait' && e.intersectionRatio > 0.35) go('wave');
    if (visible && !raf) raf = requestAnimationFrame(frame);
  }, { threshold: [0, 0.35, 0.6] }).observe(canvas);
  document.addEventListener('visibilitychange', () => { visible = !document.hidden; if (visible && !raf) raf = requestAnimationFrame(frame); });
  raf = requestAnimationFrame(frame);
}
