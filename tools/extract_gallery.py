"""
Attention maps from other images, so the cobalt maps across the page are not all of the portrait.
Same model and encoding as extract_dino.py (CLS attention per layer, plus the last layer's heads),
written to public/model/gallery.json. The hero itself still reads data.json.

    pip install torch timm pillow numpy scikit-image
    python tools/extract_gallery.py                      # scikit-image samples + the underwater demos
    python tools/extract_gallery.py a.jpg b.jpg ...      # or your own images
"""
import base64
import json
import sys
from pathlib import Path

import numpy as np
import timm
import torch
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "public" / "model" / "gallery.json"
MODEL, SIZE = "vit_small_patch8_224.dino", 224    # 28 x 28 patches, as in data.json


def b64(a):
    return base64.b64encode(np.ascontiguousarray(a).tobytes()).decode("ascii")


def norm01(a, axis=-1):
    lo, hi = a.min(axis=axis, keepdims=True), a.max(axis=axis, keepdims=True)
    return (a - lo) / np.maximum(hi - lo, 1e-8)


def default_images():
    import skimage
    d = Path(skimage.__file__).parent / "data"
    picks = [("cat", "chelsea.png"), ("coffee", "coffee.png"), ("rocket", "rocket.jpg"),
             ("astronaut", "astronaut.png"), ("motorcycle", "motorcycle_left.png"), ("camera", "camera.png")]
    out = [(label, d / f) for label, f in picks]
    out.append(("drums", ROOT / "tools" / "images" / "drums.jpg"))   # CC BY 4.0, Cacon Photos, Wikimedia Commons
    out += [(f"underwater {i}", ROOT / "public" / "demos" / f"uie-{i}-raw.webp") for i in range(4)]
    return out


def square(img):
    img = ImageOps.exif_transpose(img).convert("RGB")
    w, h = img.size
    s = min(w, h)
    return img.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s))


@torch.no_grad()
def maps(model, img):
    cfg = model.pretrained_cfg
    npt = getattr(model, "num_prefix_tokens", 1)
    x = np.asarray(square(img).resize((SIZE, SIZE), Image.BICUBIC), np.float32) / 255
    x = (x - np.array(cfg["mean"])) / np.array(cfg["std"])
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
        a = ((q * blk.attn.scale) @ k.transpose(-2, -1)).softmax(-1)[0, :, 0, npt:].numpy()
        cls_layers.append(a.mean(0))
        last = a
        t = blk(t)
    cls_u8 = (norm01(np.sqrt(np.stack(cls_layers))) * 255).astype(np.uint8)
    heads_u8 = (norm01(np.sqrt(last)) * 255).astype(np.uint8)
    return cls_u8, heads_u8


def main():
    images = [(Path(p).stem, Path(p)) for p in sys.argv[1:]] or default_images()
    model = timm.create_model(MODEL, pretrained=True, img_size=SIZE).eval()
    items = []
    for label, path in images:
        cls_u8, heads_u8 = maps(model, Image.open(path))
        items.append({"label": label, "cls": b64(cls_u8), "headsLast": b64(heads_u8)})
        print("  ", label)
    grid = int(round(cls_u8.shape[1] ** 0.5))
    OUT.write_text(json.dumps({"source": MODEL, "grid": grid, "layers": cls_u8.shape[0],
                               "heads": heads_u8.shape[0], "items": items}, separators=(",", ":")))
    print(f"wrote {OUT} ({len(items)} images)")


if __name__ == "__main__":
    main()
