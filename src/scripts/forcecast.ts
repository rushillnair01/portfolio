// ForceCast scene: an SUV drives over uneven ground (side view), the camera zooms into the front wheel,
// and the wheel load the model predicts plays against a "measured" trace. Illustrative physics only.
const R = 0.38, WB_F = 1.35, WB_R = -1.4;            // wheel radius, axle positions (m)
const SPEED = 4.2;                                    // m/s
const LOOP = { wide: 3200, zoomIn: 1600, close: 6200, zoomOut: 1500 };
const HIST = 260;

// terrain: rolling ground, periodic bumps, a gravel stretch
function road(x: number) {
  let y = 0.035 * Math.sin(0.9 * x) + 0.02 * Math.sin(2.3 * x + 1);
  const b = ((x % 9) + 9) % 9 - 4.5;
  y += 0.075 * Math.exp(-(b * b) / 0.09);
  const g = ((x % 23) + 23) % 23;
  if (g > 14 && g < 19) y += 0.009 * Math.sin(17 * x) + 0.006 * Math.sin(31 * x);
  return y;
}

// SUV side profile, car-local metres (x forward, y up, y=0 at the ground under static ride)
const arch = (cx: number, r: number, n = 14) =>
  Array.from({ length: n + 1 }, (_, i) => { const a = (i / n) * Math.PI; return [cx + r * Math.cos(a), 0.5 + r * Math.sin(a) * 0.95] as const; });
const BODY_PTS: (readonly [number, number])[] = [
  [-2.2, 0.5], [-2.28, 0.64], [-2.27, 1.04], [-2.17, 1.52], [-2.0, 1.72], [-1.72, 1.79], [0.32, 1.79],
  [1.15, 1.22], [1.95, 1.1], [2.22, 0.99], [2.3, 0.8], [2.26, 0.56], [2.14, 0.5],
  ...arch(WB_F, 0.48), [-0.92, 0.5], ...arch(WB_R, 0.48),
];
const GLASS_PTS: [number, number][] = [[-1.98, 1.2], [-1.88, 1.58], [-1.66, 1.68], [0.28, 1.68], [1.0, 1.22]];

export function startForceCast(root: HTMLElement) {
  // colours come from the page theme
  const cs = getComputedStyle(document.documentElement);
  const v = (n: string, d: string) => cs.getPropertyValue(n).trim() || d;
  const ACC = v('--accent', '#f2825a'), INK = v('--ink', '#e8ecef'), MUTED = v('--muted', '#8f9ba6'), RULE = v('--rule', '#1c2530');
  const GROUND_FILL = v('--fc-ground', '#0b1118'), BODY = v('--fc-body', '#111a24'), GLASS = v('--fc-glass', '#0a0f15');
  const LINE = v('--fc-line', 'rgba(232,236,239,.5)'), PANEL = v('--fc-panel', 'rgba(8,12,18,.9)');
  const light = cs.getPropertyValue('color-scheme').includes('light');
  const alpha = (hex: string, a: number) => { const h = hex.replace('#', ''); return `rgba(${parseInt(h.slice(0, 2), 16)},${parseInt(h.slice(2, 4), 16)},${parseInt(h.slice(4, 6), 16)},${a})`; };
  const FAINT = alpha(MUTED, 0.45);
  const canvas = root.querySelector('canvas')!;
  const ctx = canvas.getContext('2d')!;
  const reduced = matchMedia('(prefers-reduced-motion: reduce)').matches;
  let W = 0, H = 0, dpr = 1, wide = true;

  const resize = () => {
    dpr = Math.min(devicePixelRatio || 1, 2);
    W = canvas.clientWidth;
    wide = W >= 560;
    H = Math.round(wide ? W * 0.56 : W * 1.25);
    canvas.style.height = H + 'px';
    canvas.width = Math.round(W * dpr); canvas.height = Math.round(H * dpr);
    if (reduced) draw(performance.now());
  };

  // simulation state
  let s = 0, zf = R + 0.45, vf = 0, zr = R + 0.45, vr = 0, prevAcc = 0, lastT = 0;
  const hist = { susp: [] as number[], acc: [] as number[], speed: [] as number[], meas: [] as number[], pred: [] as number[] };
  let predEma = 1, fz = 1, fx = 0;
  const push = (a: number[], v: number) => { a.push(v); if (a.length > HIST) a.shift(); };

  function step(dt: number, t: number) {
    s += SPEED * dt;
    const wf = road(s + WB_F) + R, wr = road(s + WB_R) + R;
    const k = 150, c = 16, ride = 0.45;
    const af = k * (wf + ride - zf) - c * vf, ar = k * (wr + ride - zr) - c * vr;
    vf += af * dt; zf += vf * dt; vr += ar * dt; zr += vr * dt;
    const comp = (wf + ride - zf);                         // spring compression at the front
    fz = 1 + comp * 9 + (vf * -0.12);                      // normalised vertical load
    fx = 0.28 * Math.sin(t * 0.55) + 0.12 * Math.sin(t * 1.7) + comp * 1.5;
    const jitter = (Math.sin(t * 97) + Math.sin(t * 61.3)) * 0.03;
    predEma += (fz - predEma) * 0.35;
    push(hist.susp, comp); push(hist.acc, af - prevAcc * 0.0); push(hist.speed, SPEED + Math.sin(t * 3) * 0.08 + jitter);
    push(hist.meas, fz + jitter); push(hist.pred, predEma + 0.015 * Math.sin(t * 2.1));
    prevAcc = af;
  }

  for (let i = 0; i < HIST; i++) step(1 / 60, i / 60); // start with full traces

  // camera: 0 = wide on the car, 1 = close on the front wheel
  let loopStart = performance.now(), hold = false;
  const zoomAt = (now: number) => {
    if (reduced) return 1;
    const t = (now - loopStart) % (LOOP.wide + LOOP.zoomIn + LOOP.close + LOOP.zoomOut);
    const e = (x: number) => (x < 0.5 ? 4 * x * x * x : 1 - Math.pow(-2 * x + 2, 3) / 2);
    if (t < LOOP.wide) return hold ? 1 : 0;
    if (t < LOOP.wide + LOOP.zoomIn) return hold ? 1 : e((t - LOOP.wide) / LOOP.zoomIn);
    if (t < LOOP.wide + LOOP.zoomIn + LOOP.close) return 1;
    return hold ? 1 : 1 - e((t - LOOP.wide - LOOP.zoomIn - LOOP.close) / LOOP.zoomOut);
  };
  canvas.addEventListener('click', () => {
    hold = !hold;
    if (!hold) loopStart = performance.now() - (LOOP.wide + LOOP.zoomIn + LOOP.close);
  });

  function draw(now: number) {
    const t = now / 1000;
    const dt = Math.min(1 / 30, lastT ? t - lastT : 1 / 60);
    lastT = t;
    if (!reduced) step(dt, t); else if (hist.meas.length < HIST) for (let i = 0; i < HIST; i++) step(1 / 60, i / 60);
    const z = zoomAt(now);

    // camera
    const wideScale = W / (wide ? 7.2 : 5.6);
    const closeScale = Math.min(wide ? W * 0.42 : W, wide ? H : H * 0.5) / (2 * R * 1.45);
    const scale = wideScale * Math.pow(closeScale / wideScale, z);
    const focusWX = (1 - z) * 0.1 + z * WB_F, focusWY = (1 - z) * 0.85 + z * (road(s + WB_F) + R);
    const anchorX = (1 - z) * W * 0.5 + z * (wide ? W * 0.27 : W * 0.5);
    const anchorY = (1 - z) * H * (wide ? 0.6 : 0.64) + z * (wide ? H * 0.5 : H * 0.27);   // narrow: the car sits lower in the wide view, less empty ground
    const X = (wx: number) => anchorX + (wx - focusWX) * scale;      // car-relative world x (car at 0)
    const Y = (wy: number) => anchorY - (wy - focusWY) * scale;

    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, W, H);

    // ground
    const x0 = focusWX - anchorX / scale - 0.5, x1 = focusWX + (W - anchorX) / scale + 0.5;
    const stepX = Math.max(0.01, (x1 - x0) / 240);
    ctx.beginPath();
    for (let wx = x0; wx <= x1; wx += stepX) { const sx = X(wx), sy = Y(road(s + wx)); wx === x0 ? ctx.moveTo(sx, sy) : ctx.lineTo(sx, sy); }
    ctx.lineTo(X(x1), H + 10); ctx.lineTo(X(x0), H + 10); ctx.closePath();
    ctx.fillStyle = GROUND_FILL; ctx.fill();
    ctx.strokeStyle = FAINT; ctx.lineWidth = 1.2; ctx.stroke();
    // ground markers so the motion reads
    ctx.fillStyle = alpha(MUTED, 0.3);
    for (let m = Math.floor(s + x0); m < s + x1; m += 0.5) {
      const wx = m - s, sy = Y(road(m)) + Math.max(3, scale * 0.04);
      ctx.fillRect(X(wx), sy, Math.max(1, scale * 0.012), Math.max(1, scale * 0.012));
    }

    // body pose
    const pitch = Math.atan2(zf - zr, WB_F - WB_R);
    const heave = (zf + zr) / 2 - (R + 0.45) + 0.0;
    const bx = (px: number, py: number) => {
      const yy = py + heave + (px - 0) * Math.tan(pitch) * 0.9 - 0.04;
      return [X(px), Y(yy + R * 0.0)] as const;
    };
    const poly = (pts: readonly (readonly [number, number])[]) => {
      ctx.beginPath();
      pts.forEach(([px, py], i) => { const [sx, sy] = bx(px, py); i ? ctx.lineTo(sx, sy) : ctx.moveTo(sx, sy); });
      ctx.closePath();
    };

    // wheels behind the body edge
    const wheel = (ax: number, wz: number, front: boolean) => {
      const cx = X(ax), cy = Y(wz - R * 0.035), r = R * scale, rot = (s / R) % (Math.PI * 2);
      ctx.save(); ctx.translate(cx, cy);
      ctx.fillStyle = light ? '#2a2826' : '#141414'; ctx.beginPath(); ctx.arc(0, 0, r, 0, 7); ctx.fill();
      ctx.fillStyle = light ? '#3b3936' : '#262626';
      const n = 30;
      for (let i = 0; i < n; i++) {
        const a = rot + (i / n) * Math.PI * 2;
        ctx.save(); ctx.rotate(a); ctx.fillRect(r * 0.86, -r * 0.055, r * 0.13, r * 0.11); ctx.restore();
      }
      ctx.fillStyle = light ? '#d9d4ca' : '#0e0e0e'; ctx.beginPath(); ctx.arc(0, 0, r * 0.7, 0, 7); ctx.fill();
      ctx.strokeStyle = light ? alpha(INK, 0.7) : alpha(MUTED, 0.7); ctx.lineWidth = Math.max(1, r * 0.035);
      ctx.beginPath(); ctx.arc(0, 0, r * 0.62, 0, 7); ctx.stroke();
      for (let i = 0; i < 5; i++) {
        const a = rot + (i / 5) * Math.PI * 2;
        ctx.beginPath(); ctx.moveTo(Math.cos(a) * r * 0.14, Math.sin(a) * r * 0.14);
        ctx.lineTo(Math.cos(a + 0.18) * r * 0.6, Math.sin(a + 0.18) * r * 0.6);
        ctx.lineTo(Math.cos(a - 0.18) * r * 0.6, Math.sin(a - 0.18) * r * 0.6);
        ctx.closePath(); ctx.stroke();
      }
      ctx.fillStyle = front ? ACC : alpha(MUTED, 0.6);
      ctx.beginPath(); ctx.arc(0, 0, r * 0.1, 0, 7); ctx.fill();
      ctx.restore();
      return { cx, cy, r };
    };
    const rearW = wheel(WB_R, road(s + WB_R) + R, false);
    const frontW = wheel(WB_F, road(s + WB_F) + R, true);
    // re-cover the bottom of the tyres with ground so they sit flattened on it
    ctx.save();
    ctx.beginPath();
    for (const ax of [WB_R, WB_F]) {
      for (let k = -1.1; k <= 1.1; k += 0.05) { const wx = ax + k * R; const sx = X(wx), sy = Y(road(s + wx)); k === -1.1 ? ctx.moveTo(sx, sy) : ctx.lineTo(sx, sy); }
      ctx.lineTo(X(ax + 1.1 * R), Y(road(s + ax + 1.1 * R)) + R * scale * 0.2); ctx.lineTo(X(ax - 1.1 * R), Y(road(s + ax - 1.1 * R)) + R * scale * 0.2); ctx.closePath();
    }
    ctx.fillStyle = GROUND_FILL; ctx.fill();
    ctx.restore();

    // body
    ctx.globalAlpha = 1 - 0.45 * Math.max(0, (z - 0.5) / 0.5);
    poly(BODY_PTS);
    const g = ctx.createLinearGradient(0, bx(0, 1.8)[1], 0, bx(0, 0.5)[1]);
    g.addColorStop(0, BODY); g.addColorStop(1, BODY);
    ctx.fillStyle = g; ctx.fill();
    ctx.strokeStyle = LINE; ctx.lineWidth = Math.max(1, scale * 0.012); ctx.stroke();
    poly(GLASS_PTS); ctx.fillStyle = GLASS; ctx.fill(); ctx.strokeStyle = alpha(MUTED, 0.45); ctx.stroke();
    ctx.strokeStyle = alpha(MUTED, 0.4);
    for (const px of [-1.25, -0.36]) { const [ax, ay] = bx(px, 1.68), [bx2, by2] = bx(px, 0.62); ctx.beginPath(); ctx.moveTo(ax, ay); ctx.lineTo(bx2, by2); ctx.stroke(); }
    { const [ax, ay] = bx(-2.0, 0.95), [bx2, by2] = bx(1.9, 0.98); ctx.beginPath(); ctx.moveTo(ax, ay); ctx.lineTo(bx2, by2); ctx.stroke(); }
    // lights
    { const [hx, hy] = bx(2.2, 0.92); ctx.fillStyle = ACC; ctx.beginPath(); ctx.ellipse(hx, hy, scale * 0.07, scale * 0.035, 0, 0, 7); ctx.fill(); }
    { const [tx, ty] = bx(-2.24, 1.05); ctx.fillStyle = alpha(MUTED, 0.8); ctx.fillRect(tx - scale * 0.02, ty - scale * 0.07, scale * 0.04, scale * 0.14); }

    ctx.globalAlpha = 1;
    ctx.font = `500 ${wide ? 12.5 : 12}px "Schibsted Grotesk", system-ui, sans-serif`;

    // wide view: the signals the car already logs
    const wa = 1 - Math.min(1, z * 2.2);
    if (wa > 0.01) {
      ctx.globalAlpha = wa;
      const sx = wide ? 16 : 10, sw = wide ? W * 0.42 : W - 20, sh = wide ? 30 : 24;
      const rows: [string, number[], string][] = [['Suspension', hist.susp, ACC], ['Acceleration', hist.acc, INK], ['Wheel speed', hist.speed, MUTED]];
      rows.forEach(([label, arr, c], i) => {
        const y0 = 14 + i * (sh + 18);
        ctx.fillStyle = MUTED; ctx.textAlign = 'left'; ctx.fillText(label, sx, y0 + 10);
        trace(arr, sx + (wide ? 92 : 84), y0, sw - (wide ? 92 : 84), sh, c, 1.3);
      });
      ctx.globalAlpha = 1;
    }

    // close-up: forces at the contact patch + measured vs predicted load
    const ca = Math.max(0, (z - 0.55) / 0.45);
    if (ca > 0.01) {
      ctx.globalAlpha = ca;
      const px = frontW.cx, py = Y(road(s + WB_F));
      // contact patch
      ctx.strokeStyle = ACC; ctx.lineWidth = 3;
      ctx.beginPath(); ctx.moveTo(px - frontW.r * 0.32, py); ctx.lineTo(px + frontW.r * 0.32, py); ctx.stroke();
      // virtual sensor ring at the hub
      ctx.setLineDash([4, 6]); ctx.lineWidth = 1.2; ctx.strokeStyle = ACC;
      ctx.beginPath(); ctx.arc(frontW.cx, frontW.cy, frontW.r * 0.3, 0, 7); ctx.stroke(); ctx.setLineDash([]);
      // arrows
      const L = frontW.r * 1.1;
      arrow(px, py, px, py - L * fz, ACC, 3);
      arrow(px, py, px + L * fx * 2.4, py, INK, 2.5);
      ctx.fillStyle = INK; ctx.textAlign = 'left';
      ctx.fillText('Vertical load', px + 10, py - L * fz - 6);
      ctx.fillStyle = MUTED;
      ctx.fillText('Longitudinal force', px - frontW.r * 0.3, py + 20);

      // chart, on its own panel
      const cx0 = wide ? W * 0.56 : W * 0.06, cy0 = wide ? H * 0.17 : H * 0.6;
      const cw = wide ? W * 0.4 : W * 0.88, ch = wide ? H * 0.46 : H * 0.24;
      ctx.fillStyle = PANEL;
      ctx.beginPath(); ctx.roundRect(cx0 - 14, cy0 - 34, cw + 28, ch + 92, 10); ctx.fill();
      ctx.strokeStyle = light ? alpha(MUTED, 0.5) : RULE; ctx.lineWidth = 1; ctx.stroke();
      ctx.fillStyle = INK; ctx.textAlign = 'left'; ctx.fillText('Wheel load', cx0, cy0 - 12);
      ctx.beginPath(); ctx.moveTo(cx0, cy0 + ch); ctx.lineTo(cx0 + cw, cy0 + ch); ctx.stroke();
      const lo = 0.3, hi = 1.9;
      trace(hist.meas, cx0, cy0, cw, ch, alpha(MUTED, 0.8), 1, lo, hi);
      trace(hist.pred, cx0, cy0, cw, ch, ACC, 2.2, lo, hi);
      const ly = cy0 + ch + 22;
      ctx.strokeStyle = alpha(MUTED, 0.8); ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(cx0, ly - 4); ctx.lineTo(cx0 + 18, ly - 4); ctx.stroke();
      ctx.fillStyle = MUTED; ctx.fillText('Measured by a wheel force sensor', cx0 + 26, ly);
      ctx.strokeStyle = ACC; ctx.lineWidth = 2.2; ctx.beginPath(); ctx.moveTo(cx0, ly + 16); ctx.lineTo(cx0 + 18, ly + 16); ctx.stroke();
      ctx.fillStyle = INK; ctx.fillText('Predicted from signals the car already logs', cx0 + 26, ly + 20);
      ctx.globalAlpha = 1;
    }
  }

  function trace(arr: number[], x: number, y: number, w: number, h: number, color: string, lw: number, lo?: number, hi?: number) {
    if (arr.length < 2) return;
    let a = lo ?? Infinity, b = hi ?? -Infinity;
    if (lo === undefined) for (const v of arr) { a = Math.min(a, v); b = Math.max(b, v); }
    const span = b - a || 1;
    ctx.strokeStyle = color; ctx.lineWidth = lw; ctx.lineJoin = 'round';
    ctx.beginPath();
    arr.forEach((v, i) => {
      const px = x + ((i + HIST - arr.length) / (HIST - 1)) * w, py = y + h - ((v - a) / span) * h;
      i ? ctx.lineTo(px, py) : ctx.moveTo(px, py);
    });
    ctx.stroke();
  }

  function arrow(x0: number, y0: number, x1: number, y1: number, color: string, lw: number) {
    const len = Math.hypot(x1 - x0, y1 - y0);
    if (len < 4) return;
    const a = Math.atan2(y1 - y0, x1 - x0), hs = 10;
    ctx.strokeStyle = color; ctx.fillStyle = color; ctx.lineWidth = lw;
    ctx.beginPath(); ctx.moveTo(x0, y0); ctx.lineTo(x1 - Math.cos(a) * hs * 0.6, y1 - Math.sin(a) * hs * 0.6); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(x1, y1);
    ctx.lineTo(x1 - hs * Math.cos(a - 0.42), y1 - hs * Math.sin(a - 0.42));
    ctx.lineTo(x1 - hs * Math.cos(a + 0.42), y1 - hs * Math.sin(a + 0.42));
    ctx.closePath(); ctx.fill();
  }

  let visible = false, raf = 0;
  const loop = (now: number) => {
    raf = 0;
    draw(now);
    if (visible && !reduced) raf = requestAnimationFrame(loop);
  };
  new ResizeObserver(resize).observe(canvas);
  resize();
  new IntersectionObserver(([e]) => {
    const was = visible;
    visible = e.isIntersecting && !document.hidden;
    if (visible && !was) { loopStart = performance.now(); lastT = 0; }
    if (visible && !raf) raf = requestAnimationFrame(loop);
  }).observe(canvas);
  if (reduced) requestAnimationFrame(draw);
}
