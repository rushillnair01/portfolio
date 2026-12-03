"""
Stand-in data in the same format as extract_dino.py, built without a neural network
(colour/texture features + a saliency prior). Used only until the real portrait is run.

    python tools/make_standin.py [image]
"""

import base64
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "public" / "model"
G, L, H, D, P = 28, 12, 6, 48, 8


def b64(a):
    return base64.b64encode(np.ascontiguousarray(a).tobytes()).decode("ascii")


def norm01(a, axis=-1):
    lo, hi = a.min(axis=axis, keepdims=True), a.max(axis=axis, keepdims=True)
    return (a - lo) / np.maximum(hi - lo, 1e-8)


def blur(m, k=1):
    out = m.copy()
    for _ in range(k):
        p = np.pad(out, 1, mode="edge")
        out = (p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:] + 2 * p[1:-1, 1:-1]) / 6
    return out


def main():
    if len(sys.argv) > 1:
        img = Image.open(sys.argv[1]).convert("RGB")
    else:
        from skimage import data
        img = Image.fromarray(data.chelsea())
    w, h = img.size
    s = min(w, h)
    img = img.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s))
    OUT.mkdir(parents=True, exist_ok=True)
    img.resize((896, 896), Image.LANCZOS).save(OUT / "portrait.webp", quality=86, method=6)

    a = np.asarray(img.resize((G * P, G * P), Image.BICUBIC), dtype=np.float32) / 255
    patches = a.reshape(G, P, G, P, 3).transpose(0, 2, 1, 3, 4).reshape(G * G, P, P, 3)
    gray = patches.mean(-1)
    gy, gx = np.gradient(gray, axis=(1, 2))
    mag, ang = np.hypot(gx, gy), np.arctan2(gy, gx) % np.pi
    hog = np.stack([(mag * (np.floor(ang / np.pi * 8) == b)).mean((1, 2)) for b in range(8)], 1)
    col = patches.mean((1, 2))
    std = patches.std((1, 2))
    rr, cc = np.divmod(np.arange(G * G), G)
    pos = np.stack([rr / G, cc / G], 1)
    lum = a.mean(-1)
    def boxblur(m, k):
        out = m.copy()
        for _ in range(k):
            pd = np.pad(out, 1, mode="edge")
            out = (pd[:-2, 1:-1] + pd[2:, 1:-1] + pd[1:-1, :-2] + pd[1:-1, 2:] + pd[1:-1, 1:-1]) / 5
        return out
    coarse = [boxblur(lum, k).reshape(G, P, G, P).mean((1, 3)).ravel() for k in (6, 18)]
    energy = mag.mean((1, 2))
    feats = np.concatenate([col * 3, std * 4, hog * 30, pos * 0.6,
                            np.stack(coarse, 1) * 3, energy[:, None] * 40], 1)

    # saliency: distance from border colour statistics, smoothed, centre-weighted
    border = np.r_[0:G, G * (G - 1):G * G, np.arange(0, G * G, G), np.arange(G - 1, G * G, G)]
    bmu = feats[border].mean(0)
    sal = np.linalg.norm(feats - bmu, axis=1).reshape(G, G)
    cy, cx = (rr - G / 2) / G, (cc - G / 2) / G
    # portrait prior: head sits a little above centre
    prior = (np.exp(-(((cy + 0.1) / 0.2) ** 2 + ((cx - 0.03) / 0.17) ** 2) / 2)
             + 0.45 * np.exp(-(((cy - 0.32) / 0.2) ** 2 + (cx / 0.4) ** 2) / 2)
             + 0.35 * np.exp(-(((cy - 0.4) / 0.08) ** 2 + ((cx + 0.2) / 0.1) ** 2) / 2))
    sal = blur(norm01(sal.ravel()).reshape(G, G) * (0.15 + prior).reshape(G, G), 2)
    sal = norm01(sal.ravel())

    # heads: soft clusters of the salient region
    rng = np.random.default_rng(3)
    fn = (feats - feats.mean(0)) / (feats.std(0) + 1e-6)
    cent = fn[rng.choice(np.argsort(-sal)[:200], H, replace=False)]
    for _ in range(12):
        lab = np.argmin(((fn[:, None] - cent[None]) ** 2).sum(-1), 1)
        cent = np.stack([fn[lab == k].mean(0) if (lab == k).any() else cent[k] for k in range(H)])
    dist = ((fn[:, None] - cent[None]) ** 2).sum(-1)
    heads = []
    for k in range(H):
        m = np.exp(-dist[:, k] / dist[:, k].std()) * (0.3 + sal)
        heads.append(norm01(blur(m.reshape(G, G), 1).ravel()))
    heads = np.stack(heads)

    cls = []
    for l in range(L):
        t = l / (L - 1)
        noise = blur(rng.random((G, G)), 1 if l < 4 else 0).ravel()
        posb = norm01(np.cos(rr * (0.9 - 0.06 * l)) * np.cos(cc * (0.8 - 0.05 * l)))
        early = 0.5 * noise + 0.5 * posb
        late = norm01(sal ** (1 + 2 * t) + 0.4 * heads[l % H])
        cls.append(norm01((1 - t**1.4) * early + t**1.4 * late))
    cls = np.stack(cls)

    fg = cls[-1] > np.quantile(cls[-1], 0.55)
    mu = fn[fg].mean(0)
    _, _, vt = np.linalg.svd(fn[fg] - mu, full_matrices=False)
    proj = (fn - mu) @ vt[:3].T
    lo, hi = np.quantile(proj[fg], 0.02, axis=0), np.quantile(proj[fg], 0.98, axis=0)
    rgb = np.clip((proj - lo) / (hi - lo + 1e-8), 0, 1)
    fc = fn - fn.mean(0)
    _, _, vt = np.linalg.svd(fc, full_matrices=False)
    k = min(D, vt.shape[0])
    f = fc @ vt[:k].T
    f = np.pad(f, ((0, 0), (0, D - k)))
    f /= np.linalg.norm(f, axis=1, keepdims=True) + 1e-8

    data = {
        "source": "stand-in (no network)",
        "grid": G, "layers": L, "heads": H, "dim": D, "image": "portrait.webp",
        "cls": b64((cls * 255).astype(np.uint8)),
        "headsLast": b64((heads * 255).astype(np.uint8)),
        "pca": b64((rgb * 255).astype(np.uint8)),
        "feat": b64(np.clip(np.round(f * 127), -127, 127).astype(np.int8)),
    }
    (OUT / "data.json").write_text(json.dumps(data))
    print("wrote stand-in", OUT / "data.json")


if __name__ == "__main__":
    main()
