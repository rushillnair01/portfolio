"""
DINO maps of the name itself, for the lettering at the top of the page.
Sets the name in the page's own type (Archivo, width 125, weight 800, tracking -0.045em, one letter at a
time the way the page lays it out), runs the same ViT over the whole word and stores, per patch:
the [CLS] attention in every layer, the last layer's heads, and the first three principal components
of the features. The page fills the letters with these maps. Writes public/model/name.json.

    pip install torch timm pillow numpy fonttools brotli
    python tools/extract_name.py "Rushill Nair"
"""
import base64
import io
import json
import sys
from pathlib import Path

import numpy as np
import timm
import torch
from fontTools.ttLib import TTFont
from fontTools.varLib.instancer import instantiateVariableFont
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "public" / "model" / "name.json"
FONT = ROOT / "node_modules" / "@fontsource-variable" / "archivo" / "files" / "archivo-latin-wdth-normal.woff2"
MODEL, PATCH = "vit_small_patch8_224.dino", 8
HEIGHT, SIZE, TRACK = 224, 196, -0.045          # image height, font size (px), letter spacing (em)
BG, INK = (15, 15, 19), (236, 232, 223)        # --bg and --ink


def b64(a):
    return base64.b64encode(np.ascontiguousarray(a).tobytes()).decode("ascii")


def norm01(a, axis=-1):
    lo, hi = a.min(axis=axis, keepdims=True), a.max(axis=axis, keepdims=True)
    return (a - lo) / np.maximum(hi - lo, 1e-8)


def load_font():
    f = TTFont(str(FONT))
    f.flavor = None
    f = instantiateVariableFont(f, {"wdth": 125, "wght": 800})
    buf = io.BytesIO(); f.save(buf); buf.seek(0)
    return ImageFont.truetype(buf, SIZE)


def render(text, font):
    adv = [font.getlength(ch) + TRACK * SIZE for ch in text]
    ascent, descent = font.getmetrics()
    pad = 24
    width = int(np.ceil((pad * 2 + sum(adv)) / PATCH) * PATCH)
    x0 = (width - sum(adv)) / 2
    # centre the cap height vertically
    cap = font.getbbox("H", anchor="ls")
    baseline = HEIGHT / 2 - (cap[1] + cap[3]) / 2
    img = Image.new("RGB", (width, HEIGHT), BG)
    d = ImageDraw.Draw(img)
    x = x0
    for ch, a in zip(text, adv):
        d.text((x, baseline), ch, font=font, fill=INK, anchor="ls")
        x += a
    return img, x0, baseline, sum(adv)


@torch.no_grad()
def run(img):
    model = timm.create_model(MODEL, pretrained=True, dynamic_img_size=True).eval()
    cfg = model.pretrained_cfg
    npt = getattr(model, "num_prefix_tokens", 1)
    x = (np.asarray(img, np.float32) / 255 - np.array(cfg["mean"])) / np.array(cfg["std"])
    t = torch.from_numpy(x.transpose(2, 0, 1)).float()[None]
    t = model._pos_embed(model.patch_embed(t))
    t = getattr(model, "norm_pre", torch.nn.Identity())(t)
    cls_layers, last = [], None
    for blk in model.blocks:
        y = blk.norm1(t)
        B, N, C = y.shape
        H = blk.attn.num_heads
        q, k, _ = blk.attn.qkv(y).reshape(B, N, 3, H, C // H).permute(2, 0, 3, 1, 4).unbind(0)
        q, k = blk.attn.q_norm(q), blk.attn.k_norm(k)
        a = ((q[:, :, :1] * blk.attn.scale) @ k.transpose(-2, -1)).softmax(-1)[0, :, 0, npt:].numpy()
        cls_layers.append(a.mean(0))
        last = a
        t = blk(t)
    feats = model.norm(t)[0, npt:].numpy()
    return np.stack(cls_layers), last, feats


def main():
    text = sys.argv[1] if len(sys.argv) > 1 else "Rushill Nair"
    font = load_font()
    img, x0, baseline, advance = render(text, font)
    rows, cols = img.height // PATCH, img.width // PATCH
    cls, heads, feats = run(img)
    cls_u8 = (norm01(np.sqrt(cls)) * 255).astype(np.uint8)
    heads_u8 = (norm01(np.sqrt(heads)) * 255).astype(np.uint8)
    fc = feats - feats.mean(0)
    _, _, vt = np.linalg.svd(fc, full_matrices=False)
    proj = fc @ vt[:3].T
    lo, hi = np.quantile(proj, 0.02, axis=0), np.quantile(proj, 0.98, axis=0)
    pca_u8 = (np.clip((proj - lo) / (hi - lo + 1e-8), 0, 1) * 255).astype(np.uint8)
    OUT.write_text(json.dumps({
        "source": MODEL, "text": text, "rows": rows, "cols": cols, "patch": PATCH,
        "width": img.width, "height": img.height, "size": SIZE, "x0": x0, "baseline": baseline, "advance": advance,
        "layers": cls_u8.shape[0], "heads": heads_u8.shape[0],
        "cls": b64(cls_u8), "headsLast": b64(heads_u8), "pca": b64(pca_u8),
    }, separators=(",", ":")))
    if len(sys.argv) > 2:
        img.save(sys.argv[2])                   # optional: the rendered lettering, to check
    print(f"wrote {OUT} ({rows} x {cols} patches)")


if __name__ == "__main__":
    main()
