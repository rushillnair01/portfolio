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
