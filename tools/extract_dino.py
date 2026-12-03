"""
Run a real DINO ViT-S/8 on your portrait and export the data the hero animation plays.

    pip install torch timm pillow numpy
    python tools/extract_dino.py path/to/photo.jpg

Writes:
    public/model/portrait.webp   square crop of your photo (shown on the site)
    public/model/data.json       attention maps, embedding colours, patch features

Runs on CPU in a few seconds. Needs internet the first time to download weights.
Use a front-facing photo with a plain background and even light.
"""

import argparse
import base64
import json
from pathlib import Path

import numpy as np
import torch
import timm
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "public" / "model"
MODELS = {
    "dino": ("vit_small_patch8_224.dino", 224),                       # 224 / 8  = 28 x 28 patches
    "dinov2": ("vit_small_patch14_reg4_dinov2.lvd142m", 392),          # 392 / 14 = 28 x 28 patches
}
FEAT_DIM = 48                         # PCA dims kept for hover similarity


def b64(a: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(a).tobytes()).decode("ascii")


def square_crop(img: Image.Image, focus_y: float) -> Image.Image:
    img = ImageOps.exif_transpose(img).convert("RGB")
    w, h = img.size
    s = min(w, h)
    left = (w - s) // 2
    top = int(np.clip(focus_y * h - s / 2, 0, h - s))
    return img.crop((left, top, left + s, top + s))


def norm01(a: np.ndarray, axis=-1) -> np.ndarray:
    lo = a.min(axis=axis, keepdims=True)
    hi = a.max(axis=axis, keepdims=True)
    return (a - lo) / np.maximum(hi - lo, 1e-8)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("photo")
    ap.add_argument("--model", choices=MODELS, default="dino",
                    help="dino (sharpest attention maps) or dinov2 (with registers; cleanest features)")
    ap.add_argument("--focus-y", type=float, default=0.42,
                    help="vertical centre of the crop for portrait photos (0 top, 1 bottom)")
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    crop = square_crop(Image.open(args.photo), args.focus_y)
    crop.resize((896, 896), Image.LANCZOS).save(OUT / "portrait.webp", quality=86, method=6)

    MODEL, SIZE = MODELS[args.model]
    model = timm.create_model(MODEL, pretrained=True, img_size=SIZE).eval()
    npt = getattr(model, "num_prefix_tokens", 1)
    cfg = model.pretrained_cfg
    x = np.asarray(crop.resize((SIZE, SIZE), Image.BICUBIC), dtype=np.float32) / 255.0
    x = (x - np.array(cfg["mean"])) / np.array(cfg["std"])
    x = torch.from_numpy(x.transpose(2, 0, 1)).float()[None]

    # Walk the blocks by hand so attention weights are explicit (works with fused attention).
    t = model.patch_embed(x)
    t = model._pos_embed(t)
    t = getattr(model, "patch_drop", torch.nn.Identity())(t)
    t = getattr(model, "norm_pre", torch.nn.Identity())(t)

    cls_layers, last_heads = [], None
    for blk in model.blocks:
        y = blk.norm1(t)
        B, N, C = y.shape
        H = blk.attn.num_heads
        qkv = blk.attn.qkv(y).reshape(B, N, 3, H, C // H).permute(2, 0, 3, 1, 4)
        q, k, _ = qkv.unbind(0)
        q, k = blk.attn.q_norm(q), blk.attn.k_norm(k)
        attn = ((q * blk.attn.scale) @ k.transpose(-2, -1)).softmax(-1)
        cls = attn[0, :, 0, npt:].numpy()          # heads x 784
        cls_layers.append(cls.mean(0))
        last_heads = cls
        t = blk(t)

    feats = model.norm(t)[0, npt:].numpy()         # 784 x 384
    n = feats.shape[0]
    grid = int(round(n ** 0.5))

    # Attention: square root to tame the peak, then per-map normalisation.
    cls_u8 = (norm01(np.sqrt(np.stack(cls_layers))) * 255).astype(np.uint8)
    heads_u8 = (norm01(np.sqrt(last_heads)) * 255).astype(np.uint8)

    # Foreground: patches holding 60% of the last layer's attention mass (as in the DINO paper).
    last = np.stack(cls_layers)[-1]
    order = np.argsort(-last)
    keep = order[: np.searchsorted(np.cumsum(last[order]) / last.sum(), 0.6) + 1]
    fg = np.zeros(n, bool); fg[keep] = True
    mask_u8 = (fg * 255).astype(np.uint8)

    # Embedding colours: first three principal components of the foreground -> RGB (DINOv2 style).
    mu = feats[fg].mean(0)
    _, _, vtf = np.linalg.svd(feats[fg] - mu, full_matrices=False)
    proj = (feats - mu) @ vtf[:3].T
    lo, hi = np.quantile(proj[fg], 0.02, axis=0), np.quantile(proj[fg], 0.98, axis=0)
    pca_u8 = (np.clip((proj - lo) / (hi - lo + 1e-8), 0, 1) * 255).astype(np.uint8)
    fc = feats - feats.mean(0)
    _, _, vt = np.linalg.svd(fc, full_matrices=False)

    # Hover similarity: PCA-reduced, L2-normalised, int8.
    f = fc @ vt[:FEAT_DIM].T
    f /= np.linalg.norm(f, axis=1, keepdims=True) + 1e-8
    feat_i8 = np.clip(np.round(f * 127), -127, 127).astype(np.int8)

    data = {
        "source": MODEL,
        "grid": grid,
        "layers": len(cls_layers),
        "heads": int(last_heads.shape[0]),
        "dim": FEAT_DIM,
        "image": "portrait.webp",
        "cls": b64(cls_u8),
        "headsLast": b64(heads_u8),
        "pca": b64(pca_u8),
        "mask": b64(mask_u8),
        "feat": b64(feat_i8),
    }
    (OUT / "data.json").write_text(json.dumps(data))
    print(f"wrote {OUT/'data.json'} ({grid}x{grid} patches, {len(cls_layers)} layers)")


if __name__ == "__main__":
    main()
