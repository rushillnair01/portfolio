"""
Put a real before/after pair into the underwater demo.

    python tools/make_uie_pair.py raw_underwater.png model_output.png

Both are centre-cropped to 4:3 and resized to 1024x768 identically.
"""
import sys
from pathlib import Path

from PIL import Image

OUT = Path(__file__).resolve().parents[1] / "public" / "demos"
W, H = 1024, 768


def fit(img):
    w, h = img.size
    tw = min(w, int(h * 4 / 3))
    th = int(tw * 3 / 4)
    img = img.crop(((w - tw) // 2, (h - th) // 2, (w - tw) // 2 + tw, (h - th) // 2 + th))
    return img.resize((W, H), Image.LANCZOS)


if __name__ == "__main__":
    raw, enh = (Image.open(p).convert("RGB") for p in sys.argv[1:3])
    if raw.size != enh.size:
        enh = enh.resize(raw.size, Image.LANCZOS)
    OUT.mkdir(parents=True, exist_ok=True)
    fit(raw).save(OUT / "uie-raw.webp", quality=86, method=6)
    fit(enh).save(OUT / "uie-enhanced.webp", quality=86, method=6)
    print("wrote", OUT / "uie-raw.webp", "and", OUT / "uie-enhanced.webp")
