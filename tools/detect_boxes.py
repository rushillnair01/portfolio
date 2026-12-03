"""
Real object detection on the hero portrait, for the detection stage of the animation.
Adds a "boxes" list to public/model/data.json (coordinates normalised to 0..1).

    pip install onnxruntime "opencv-python-headless<5" numpy
    # YOLOX-s weights (official release):
    curl -L -o tools/yolox_s.onnx https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_s.onnx
    python tools/detect_boxes.py

Run it after extract_dino.py / make_standin_cnn.py (they rewrite data.json).
"""
import json
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parents[1]
import sys
MODEL_DIR = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "public" / "model"
DATA = MODEL_DIR / "data.json"
IMG = MODEL_DIR / "portrait.webp"
YOLOX = Path(__file__).with_name("yolox_s.onnx")
COCO = ("person bicycle car motorcycle airplane bus train truck boat traffic_light fire_hydrant stop_sign "
        "parking_meter bench bird cat dog horse sheep cow elephant bear zebra giraffe backpack umbrella handbag tie "
        "suitcase frisbee skis snowboard sports_ball kite baseball_bat baseball_glove skateboard surfboard "
        "tennis_racket bottle wine_glass cup fork knife spoon bowl banana apple sandwich orange broccoli carrot "
        "hot_dog pizza donut cake chair couch potted_plant bed dining_table toilet tv laptop mouse remote keyboard "
        "cell_phone microwave oven toaster sink refrigerator book clock vase scissors teddy_bear hair_drier "
        "toothbrush").split()


def yolox(img, thr=0.35):
    H, W = img.shape[:2]
    S = 640
    r = min(S / H, S / W)
    pad = np.full((S, S, 3), 114, np.uint8)
    rs = cv2.resize(img, (int(W * r), int(H * r)))
    pad[: rs.shape[0], : rs.shape[1]] = rs
    sess = ort.InferenceSession(str(YOLOX), providers=["CPUExecutionProvider"])
    out = sess.run(None, {sess.get_inputs()[0].name: pad.transpose(2, 0, 1)[None].astype(np.float32)})[0][0]
    grids, strides = [], []
    for st in (8, 16, 32):
        n = S // st
        yv, xv = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
        grids.append(np.stack((xv, yv), 2).reshape(-1, 2))
        strides.append(np.full((n * n, 1), st))
    grids, strides = np.concatenate(grids), np.concatenate(strides)
    out[:, :2] = (out[:, :2] + grids) * strides
    out[:, 2:4] = np.exp(out[:, 2:4]) * strides
    scores = out[:, 4:5] * out[:, 5:]
    found = []
    for c in range(80):
        s = scores[:, c]
        k = s > thr
        if not k.any():
            continue
        b = out[k, :4] / r
        xywh = [[float(x - w / 2), float(y - h / 2), float(w), float(h)] for x, y, w, h in b]
        for i in np.array(cv2.dnn.NMSBoxes(xywh, s[k].tolist(), thr, 0.45)).flatten():
            x, y, w, h = xywh[i]
            found.append({"label": COCO[c].replace("_", " "), "score": round(float(s[k][i]), 2),
                          "box": [x / W, y / H, (x + w) / W, (y + h) / H]})
    return found


def faces(img):
    """Largest face from OpenCV's classic detectors, plus eyes found inside it."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    H, W = gray.shape
    found = []
    for name, eq, mn in [("alt2", True, 5), ("default", True, 4), ("alt", False, 4)]:
        c = cv2.CascadeClassifier(cv2.data.haarcascades + f"haarcascade_frontalface_{name}.xml")
        g = cv2.equalizeHist(gray) if eq else gray
        r = c.detectMultiScale(g, 1.05, mn, minSize=(W // 10, H // 10))
        if len(r):
            found = [max(r, key=lambda b: b[2] * b[3])]
            break
    out = []
    for x, y, w, h in found:
        out.append({"label": "face", "score": None, "box": [x / W, y / H, (x + w) / W, (y + h) / H]})
        eyes = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_eye_tree_eyeglasses.xml")
        roi = cv2.equalizeHist(gray[y : y + h // 2 + h // 8, x : x + w])
        er = eyes.detectMultiScale(roi, 1.05, 6, minSize=(w // 8, w // 8), maxSize=(w // 3, w // 3))
        for ex, ey, ew, eh in sorted(er, key=lambda b: -b[2] * b[3])[:2]:
            out.append({"label": "eye", "score": None,
                        "box": [(x + ex) / W, (y + ey) / H, (x + ex + ew) / W, (y + ey + eh) / H]})
    return out


def main():
    img = cv2.imread(str(IMG))
    boxes = (yolox(img) if YOLOX.exists() else []) + faces(img)
    for b in boxes:
        b["box"] = [round(min(1, max(0, v)), 4) for v in b["box"]]
    data = json.loads(DATA.read_text())
    data["boxes"] = boxes
    # nearest neighbours of each patch in feature space (the embedding graph in the hero)
    import base64
    f = np.frombuffer(base64.b64decode(data["feat"]), np.int8).reshape(data["grid"] ** 2, -1).astype(np.float32)
    f /= np.linalg.norm(f, axis=1, keepdims=True) + 1e-6
    s = f @ f.T
    np.fill_diagonal(s, -2)
    nn = np.argsort(-s, axis=1)[:, :2].astype(np.uint16)
    data["nn"] = base64.b64encode(nn.tobytes()).decode("ascii")
    DATA.write_text(json.dumps(data))
    print("boxes:", [(b["label"], b["score"]) for b in boxes])


if __name__ == "__main__":
    main()
