// Data texture rows (RGBA8, width = patches):
//   0..L-1        [CLS] attention per layer (r)
//   L             embedding (rgb), foreground mask (a)
//   L+1           spare
//   L+2..L+1+H    last-layer attention per head (r)

// Where a patch is at any moment of the forward pass. Shared by the tiles and the lines.
const COMMON = /* glsl */ `
uniform sampler2D uData;
uniform mat4 uProj;
uniform mat3 uRot;
uniform float uDist, uGrid, uLayers, uHeads, uTime;
uniform float uAssemble, uCloud, uSpin, uFan, uLift, uLayer, uSpread;

float hash(float n) { return fract(sin(n * 12.9898 + 4.1414) * 43758.5453); }
float stagger(float p, float d) { return smoothstep(0.0, 1.0, clamp(p * 1.7 - d * 0.7, 0.0, 1.0)); }
float rowv(float id, float r) { return texelFetch(uData, ivec2(int(id), int(r)), 0).r; }
float attAt(float id) {
  float l0 = floor(uLayer), l1 = min(l0 + 1.0, uLayers - 1.0);
  return mix(rowv(id, l0), rowv(id, l1), fract(uLayer));
}
vec2 cellOf(float id) {
  float N = uGrid;
  return vec2((mod(id, N) + 0.5) / N - 0.5, 0.5 - (floor(id / N) + 0.5) / N) * 2.0;
}
// returns position; w = how far into the embedding cloud this patch is
vec4 patchPos(float id) {
  float N = uGrid, P = N * N;
  vec2 cell = cellOf(id);
  float h1 = hash(id + 1.0), h2 = hash(id + 7.3), h3 = hash(id + 3.1);
  float t = (id + 0.5) / P;
  float ang = h1 * 6.2832;
  vec3 start = vec3(cos(ang), sin(ang), 0.0) * (1.6 + h2 * 2.2) + vec3(0.0, 0.0, -2.5 - h3 * 6.0);
  float a = stagger(uAssemble, length(cell) * 0.46 + h1 * 0.35);
  vec3 pos = mix(start, vec3(cell, 0.0), a);
  vec3 e = (texelFetch(uData, ivec2(int(id), int(uLayers)), 0).rgb - 0.5) * vec3(2.3, 2.3, 2.0) * uSpread + (vec3(h1, h2, h3) - 0.5) * 0.08;
  float cs = cos(uSpin), sn = sin(uSpin);
  e = vec3(cs * e.x + sn * e.z, e.y, -sn * e.x + cs * e.z);
  float pc = stagger(uCloud, h2 * 0.5 + t * 0.5);
  pos = mix(pos, e, pc);
  float att = attAt(id);
  pos.z += att * att * uLift * 0.7;
  return vec4(pos, pc);
}
vec4 project(vec3 p) { vec3 w = uRot * p; return uProj * vec4(w.xy, w.z - uDist, 1.0); }
`;

export const VERT = /* glsl */ `#version 300 es
precision highp float;
layout(location=0) in vec2 aCorner;
layout(location=1) in float aInst;
uniform float uGap;
${COMMON}
flat out vec2 vCell;
out vec2 vLocal;
out float vAtt, vLast, vMask, vHead, vAlpha, vCopy;

void main() {
  float N = uGrid, P = N * N;
  float copy = floor(aInst / P);
  float id = aInst - copy * P;
  vec4 pp = patchPos(id);
  vec3 pos = pp.xyz;
  pos.z += (copy - (uHeads - 1.0) * 0.5) * 0.56 * uFan * uSpread;
  float a = stagger(uAssemble, length(cellOf(id)) * 0.46 + hash(id + 1.0) * 0.35);
  float size = (2.0 / N) * (1.0 - uGap) * mix(1.0, 0.5, pp.w) * mix(0.35, 1.0, a) * 1.002;
  float spin = (1.0 - a) * (hash(id + 3.1) - 0.5) * 5.0;
  vec2 c = mat2(cos(spin), -sin(spin), sin(spin), cos(spin)) * aCorner;
  gl_Position = project(pos + vec3(c * size, 0.0));
  vCell = vec2(mod(id, N), floor(id / N));
  vLocal = aCorner;
  vAtt = attAt(id);
  vLast = rowv(id, uLayers - 1.0);
  vMask = texelFetch(uData, ivec2(int(id), int(uLayers)), 0).a;
  vHead = rowv(id, uLayers + 2.0 + copy);
  vCopy = copy;
  vAlpha = smoothstep(0.0, 0.5, a) * (copy < 0.5 ? 1.0 : smoothstep(0.02, 0.3, uFan));
}`;

export const FRAG = /* glsl */ `#version 300 es
precision highp float;
uniform sampler2D uImage;
uniform vec3 uBg, uInk, uAccent;
uniform float uGrid, wEmbed, wHead, wAtt, uSettle, uPhoto, uDark;
flat in vec2 vCell;
in vec2 vLocal;
in float vAtt, vLast, vMask, vHead, vAlpha, vCopy;
out vec4 outColor;

vec3 photoAt(vec2 lp) { return textureLod(uImage, vec2((vCell.x + lp.x) / uGrid, (vCell.y + 1.0 - lp.y) / uGrid), 0.0).rgb; }
vec3 vivid(vec3 c) { float l = dot(c, vec3(0.299, 0.587, 0.114)); return clamp(mix(vec3(l), c, 1.45) * 1.04, 0.0, 1.0); }
float disc(vec2 f, float r) { float d = length(f); return 1.0 - smoothstep(r - max(fwidth(d), 0.02) * 1.2, r, d); }

// halftone portrait: grey ink where the model is not looking; the photo's own colour develops where it is
vec4 halftone(vec2 lp, float focus) {
  vec2 q = floor(lp * 3.0), f = fract(lp * 3.0) - 0.5;
  vec3 c = photoAt((q + 0.5) / 3.0);
  float l = smoothstep(0.04, 0.9, dot(c, vec3(0.299, 0.587, 0.114)));
  float tone = mix(1.0 - l, l, uDark);
  float cov = disc(f, sqrt(tone) * 0.6 + 0.06 * focus);
  vec3 col = mix(uInk, vivid(c) * 0.92, smoothstep(0.3, 0.75, focus));
  return vec4(col * cov, cov);
}

void main() {
  vec2 lp = vLocal + 0.5;
  float pt = disc(vLocal, 0.42);
  vec3 tileColour = vivid(photoAt(vec2(0.5)));

  if (vCopy > 0.5) {
    float hc = disc(vLocal, 0.12 + 0.3 * vHead);
    float a = hc * (0.16 + 0.84 * smoothstep(0.08, 0.55, vHead)) * vAlpha;
    vec3 c = mix(uInk, uAccent, smoothstep(0.1, 0.5, vHead));
    if (a < 0.01) discard;
    outColor = vec4(c * a, a);
    return;
  }

  float finalFocus = clamp(pow(vLast, 3.0) * 1.1 + vMask * 0.3, 0.0, 1.0);
  float focus = mix(vAtt * wAtt, finalFocus, uSettle);

  vec4 s = halftone(lp, focus);
  // embedding space: each patch is a point in its own colour (the subject), grey otherwise
  vec3 pc = mix(uInk, tileColour, smoothstep(0.3, 0.7, vMask));
  vec4 cloud = vec4(pc * pt, pt);
  float hc = disc(vLocal, 0.12 + 0.3 * vHead);
  vec4 head = vec4(mix(uInk, uAccent, smoothstep(0.1, 0.5, vHead)) * hc, hc);

  float wS = max(0.0, 1.0 - wEmbed - wHead);
  vec4 col = s * wS + cloud * wEmbed + head * wHead;
  vec3 photo = texture(uImage, vec2((vCell.x + lp.x) / uGrid, (vCell.y + 1.0 - lp.y) / uGrid)).rgb;
  col = mix(col, vec4(photo, 1.0), uPhoto);
  col *= vAlpha;
  if (col.a < 0.01) discard;
  outColor = col;
}`;

// Lines: kind 0 = nearest-neighbour edges in embedding space; kind 1 = beams from the [CLS] token to every patch.
export const LINE_VERT = /* glsl */ `#version 300 es
precision highp float;
layout(location=0) in vec2 aPair;   // (from, to); from < 0 means the [CLS] token
uniform int uKind;
${COMMON}
out float vA;
out vec3 vC;
uniform vec3 uInkL, uAccentL;
uniform float uEdges, uBeams;

vec3 clsPos() { return vec3(0.0, -0.15, 1.15 + 0.06 * sin(uTime * 2.0)); }

void main() {
  bool second = (gl_VertexID % 2) == 1;
  float id = second ? aPair.y : aPair.x;
  vec3 p = id < 0.0 ? clsPos() : patchPos(id).xyz;
  gl_Position = project(p);
  if (uKind == 0) {
    float s = attAt(aPair.y) * 0.0 + 1.0;
    vA = uEdges * 0.32 * s;
    vC = mix(uInkL, uAccentL, 0.35);
  } else {
    float att = attAt(aPair.y);
    vA = uBeams * pow(att, 2.2) * (second ? 0.9 : 0.15);
    vC = mix(uInkL, uAccentL, smoothstep(0.3, 0.9, att));
  }
}`;

export const LINE_FRAG = /* glsl */ `#version 300 es
precision highp float;
in float vA;
in vec3 vC;
out vec4 outColor;
void main() { if (vA < 0.004) discard; outColor = vec4(vC * vA, vA); }`;
