// The shared colour ramp for attention, built from the page's own colours:
// the paper (near-black), cobalt, then the violet, crimson and ember of the background fields,
// warming through peach to bone. Low attention stays dark; the strongest attention glows warm.

const STOPS: [number, string][] = [
  [0.0, '#0f0f13'],   // --bg
  [0.16, '#1a2370'],  // navy
  [0.32, '#2747d6'],  // --accent-deep (cobalt)
  [0.48, '#7a3fb0'],  // violet
  [0.62, '#c2366a'],  // crimson
  [0.76, '#f2825a'],  // ember
  [0.89, '#ffd9b0'],  // peach
  [1.0, '#ece8df'],   // --ink (bone)
];

const rgb = (h: string) => [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16));

/** 256 RGBA entries (alpha 255), index = value * 255. */
export function attentionRamp(): Uint8ClampedArray {
  const out = new Uint8ClampedArray(256 * 4);
  const cols = STOPS.map(([p, h]) => [p, rgb(h)] as const);
  for (let i = 0; i < 256; i++) {
    const t = i / 255;
    let k = 0;
    while (k < cols.length - 2 && t > cols[k + 1][0]) k++;
    const [p0, c0] = cols[k], [p1, c1] = cols[k + 1];
    const f = Math.min(1, Math.max(0, (t - p0) / (p1 - p0)));
    out.set([c0[0] + (c1[0] - c0[0]) * f, c0[1] + (c1[1] - c0[1]) * f, c0[2] + (c1[2] - c0[2]) * f, 255], i * 4);
  }
  return out;
}

/** The page background's four drifting glows (see .bg-layers in global.css): cobalt, violet, teal, ember.
 *  `s` is each glow's weight, `w` and `p` its drift speeds and phases. */
export const BG_GLOWS = [
  { c: [39, 71, 214], s: 1, w: [0.11, 0.07], p: [0, 1.3] },
  { c: [122, 63, 176], s: 0.9, w: [0.08, 0.1], p: [2.1, 0.4] },
  { c: [31, 143, 134], s: 0.8, w: [0.06, 0.09], p: [4.2, 2.6] },
  { c: [217, 119, 74], s: 0.7, w: [0.09, 0.05], p: [1.1, 3.9] },
];

/** Where the glows are at a given time, in 0..1 coordinates of whatever they drift across. */
export const glowCentres = (time: number, ax = 0.42, ay = 0.42) =>
  BG_GLOWS.map((g) => [0.5 + ax * Math.sin(time * g.w[0] * 2.4 + g.p[0]), 0.5 + ay * Math.cos(time * g.w[1] * 2.4 + g.p[1])]);

/** The blended glow colour at (x, y), written into out[o..o+2]. `kx`/`ky` set each glow's reach. */
export function glowColour(x: number, y: number, centres: number[][], out: Float32Array, o: number, kx = 0.09, ky = 0.09) {
  let r = 0, g2 = 0, b2 = 0, ws = 0;
  for (let k = 0; k < BG_GLOWS.length; k++) {
    const g = BG_GLOWS[k], dx = x - centres[k][0], dy = y - centres[k][1];
    const w = g.s * Math.exp(-(dx * dx) / kx - (dy * dy) / ky) + 0.02;
    r += g.c[0] * w; g2 += g.c[1] * w; b2 += g.c[2] * w; ws += w;
  }
  out[o] = r / ws; out[o + 1] = g2 / ws; out[o + 2] = b2 / ws;
}
