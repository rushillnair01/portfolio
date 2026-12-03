"""
Stand-in hero data from a real (convolutional) network, for when DINO weights are not at hand.
Uses rembg's U^2-Net person-segmentation model: its internal feature maps stand in for the
transformer's layers, its mask for the foreground. Same output format as extract_dino.py.

    pip install rembg onnxruntime onnx pillow numpy
    python tools/make_standin_cnn.py photo.jpg

Prefer extract_dino.py when you can run it: that is the real vision transformer.
"""
import base64
import json
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "public" / "model"
G, L, H, D = 28, 12, 6, 48
MODEL = Path.home() / ".rembg" / "models" / "u2net_human_seg" / "u2net_human_seg.onnx"
LAYER_IDX = [2, 9, 17, 25, 33, 41, 49, 57, 60, 64, 68, 84]   # shallow -> deep ReLU outputs
FEAT_IDX = [60, 64, 68, 84]                                   # deep features for colour + similarity


def b64(a):
    return base64.b64encode(np.ascontiguousarray(a).tobytes()).decode("ascii")


def norm01(a, axis=None):
    lo, hi = a.min(axis=axis, keepdims=True), a.max(axis=axis, keepdims=True)
    return (a - lo) / np.maximum(hi - lo, 1e-8)


def resize(f, n=G):
    return np.stack([np.asarray(Image.fromarray(c.astype(np.float32), "F").resize((n, n), Image.BILINEAR)) for c in f])


def main():
    if not MODEL.exists():
        from rembg import new_session
        new_session("u2net_human_seg")
    img = ImageOps.exif_transpose(Image.open(sys.argv[1])).convert("RGB")
    w, h = img.size
    s = min(w, h)
    img = img.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s))
    OUT.mkdir(parents=True, exist_ok=True)
    img.resize((896, 896), Image.LANCZOS).save(OUT / "portrait.webp", quality=86, method=6)

    m = onnx.load(str(MODEL))
    relus = [n.output[0] for n in m.graph.node if n.op_type == "Relu"]
    have = {o.name for o in m.graph.output}
    for r in relus:
        if r not in have:
            m.graph.output.append(onnx.helper.make_empty_tensor_value_info(r))
    sess = ort.InferenceSession(m.SerializeToString(), providers=["CPUExecutionProvider"])
    x = np.asarray(img.resize((320, 320), Image.BILINEAR), np.float32) / 255
    x = ((x - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]).transpose(2, 0, 1)[None].astype(np.float32)
    names = [sess.get_outputs()[0].name] + relus
    outs = dict(zip(names, sess.run(names, {"input.1": x})))
    mask = resize(outs[names[0]][0])[0]
    mask = norm01(mask)
    fg = (mask > 0.5).ravel()

    def feats(i):
        f = resize(outs[relus[i]][0]).reshape(-1, G * G).T          # patches x C
        f = f - f.mean(0)
        return f / (np.linalg.norm(f, axis=1, keepdims=True) + 1e-6)

    # "attention" per layer: similarity of each patch to the subject's mean feature
    cls = []
    for li, i in enumerate(LAYER_IDX):
        f = feats(i)
        q = f[fg].mean(0)
        a = f @ (q / (np.linalg.norm(q) + 1e-6))
        a = norm01(a)
        t = li / (L - 1)
        a = a ** (1 + 2.5 * t) * (1 - 0.6 * t + 0.6 * t * mask.ravel())   # deeper layers focus
        cls.append(norm01(np.sqrt(a)))
    cls = np.stack(cls)

    deep = np.concatenate([feats(i) for i in FEAT_IDX], 1)
    deep /= np.linalg.norm(deep, axis=1, keepdims=True) + 1e-6

    # heads: soft assignment to k-means clusters of the subject
    rng = np.random.default_rng(1)
    pts = deep[fg]
    cent = pts[rng.choice(len(pts), H, replace=False)]
    for _ in range(25):
        lab = np.argmax(pts @ cent.T, 1)
        cent = np.stack([pts[lab == k].mean(0) if (lab == k).any() else cent[k] for k in range(H)])
        cent /= np.linalg.norm(cent, axis=1, keepdims=True) + 1e-6
    heads = norm01(np.exp((deep @ cent.T) * 6.0), axis=0).T * (0.25 + 0.75 * mask.ravel())
    heads = norm01(heads, axis=1)

    # colour: PCA fitted on the subject, DINOv2 style
    mu = deep[fg].mean(0)
    _, _, vt = np.linalg.svd(deep[fg] - mu, full_matrices=False)
    proj = (deep - mu) @ vt[:3].T
    lo, hi = np.quantile(proj[fg], 0.02, 0), np.quantile(proj[fg], 0.98, 0)
    rgb = np.clip((proj - lo) / (hi - lo + 1e-8), 0, 1)

    fc = deep - deep.mean(0)
    _, _, vt2 = np.linalg.svd(fc, full_matrices=False)
    f = fc @ vt2[:D].T
    f /= np.linalg.norm(f, axis=1, keepdims=True) + 1e-8

    data = {
        "source": "stand-in: U2-Net features (not a transformer)",
        "grid": G, "layers": L, "heads": H, "dim": D, "image": "portrait.webp",
        "cls": b64((cls * 255).astype(np.uint8)),
        "headsLast": b64((heads * 255).astype(np.uint8)),
        "pca": b64((rgb * 255).astype(np.uint8)),
        "mask": b64((mask.ravel() * 255).astype(np.uint8)),
        "feat": b64(np.clip(np.round(f * 127), -127, 127).astype(np.int8)),
    }
    (OUT / "data.json").write_text(json.dumps(data))
    print("wrote", OUT / "data.json")


if __name__ == "__main__":
    main()
