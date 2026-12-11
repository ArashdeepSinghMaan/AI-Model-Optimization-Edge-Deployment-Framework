"""Procedurally generated, fully reproducible datasets.

Real datasets (COCO, Cityscapes, 300W) are not required to study the *optimization
methodology*; these synthetic tasks give genuine accuracy metrics (accuracy, mIoU,
mAP, NME) that respond to pruning / quantization exactly like real tasks do, at a
size that trains in minutes on CPU. Swap in real datasets via the same arrays.

Shape classes: 0 circle, 1 square, 2 triangle, 3 cross.
"""
import hashlib
import os
import numpy as np
import cv2

CACHE = os.path.join(os.path.dirname(__file__), "cache")
DATASET_VERSION = "synthetic-v2"
NUM_SHAPES = 4


def _background(rng, s):
    c0 = rng.integers(0, 110, 3)
    c1 = rng.integers(0, 110, 3)
    t = np.linspace(0, 1, s, dtype=np.float32)
    g = t[None, :, None] if rng.random() < 0.5 else t[:, None, None]
    img = c0[None, None] * (1 - g) + c1[None, None] * g
    img = img + rng.normal(0, 8, (s, s, 3))
    return np.clip(img, 0, 255).astype(np.uint8)


def _shape_poly(kind, cx, cy, size, ang):
    r = size / 2
    if kind == 1:   # square
        pts = np.array([[-r, -r], [r, -r], [r, r], [-r, r]]) * 0.8
    elif kind == 2:  # triangle
        a = np.deg2rad([90, 210, 330])
        pts = np.stack([np.cos(a), -np.sin(a)], 1) * r
    elif kind == 3:  # cross (two bars)
        w = r / 3
        pts = [np.array([[-r, -w], [r, -w], [r, w], [-r, w]]),
               np.array([[-w, -r], [w, -r], [w, r], [-w, r]])]
    else:
        return None
    R = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
    if isinstance(pts, list):
        return [(p @ R.T + [cx, cy]).astype(np.int32) for p in pts]
    return [(pts @ R.T + [cx, cy]).astype(np.int32)]


def _draw(img, mask, kind, cx, cy, size, ang, color, label):
    if kind == 0:
        cv2.circle(img, (int(cx), int(cy)), int(size / 2), color, -1, cv2.LINE_AA)
        if mask is not None:
            cv2.circle(mask, (int(cx), int(cy)), int(size / 2), label, -1)
        r = size / 2
        return [cx - r, cy - r, cx + r, cy + r]
    polys = _shape_poly(kind, cx, cy, size, ang)
    cv2.fillPoly(img, polys, color, cv2.LINE_AA)
    if mask is not None:
        cv2.fillPoly(mask, polys, label)
    allp = np.concatenate(polys)
    return [allp[:, 0].min(), allp[:, 1].min(), allp[:, 0].max(), allp[:, 1].max()]


def _color(rng):
    return tuple(int(v) for v in rng.integers(140, 256, 3))


def _iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / max(ua, 1e-6)


def gen_classification(n, s=64, seed=0):
    """Deliberately hard: small, low-contrast shapes, heavy noise and occluding strokes,
    so accuracy is NOT saturated and optimization-induced degradation is measurable."""
    rng = np.random.default_rng(seed)
    X = np.empty((n, s, s, 3), np.uint8)
    y = rng.integers(0, NUM_SHAPES, n)
    for i in range(n):
        img = _background(rng, s).astype(np.int16)
        size = rng.uniform(11, 24)
        cx, cy = rng.uniform(size / 2 + 2, s - size / 2 - 2, 2)
        base = img[int(cy), int(cx)]
        col = tuple(int(np.clip(v, 0, 255)) for v in base + rng.integers(50, 100, 3) * rng.choice([-1, 1]))
        layer = img.astype(np.uint8).copy()
        _draw(layer, None, int(y[i]), cx, cy, size, rng.uniform(0, np.pi), col, 0)
        for _ in range(rng.integers(0, 3)):  # occluding strokes
            p0, p1 = rng.integers(0, s, 2), rng.integers(0, s, 2)
            cv2.line(layer, tuple(int(v) for v in p0), tuple(int(v) for v in p1),
                     tuple(int(v) for v in rng.integers(0, 256, 3)), int(rng.integers(1, 3)), cv2.LINE_AA)
        img = layer.astype(np.int16) + rng.normal(0, 14, (s, s, 3)).astype(np.int16)
        X[i] = np.clip(img, 0, 255).astype(np.uint8)
    return {"x": X, "y": y.astype(np.int64)}


def gen_scenes(n, s=64, seed=0, max_objs=4):
    """Multi-object scenes -> images, segmentation masks, boxes (x1,y1,x2,y2,cls)."""
    rng = np.random.default_rng(seed)
    X = np.empty((n, s, s, 3), np.uint8)
    M = np.zeros((n, s, s), np.uint8)
    boxes = []
    for i in range(n):
        img = _background(rng, s)
        mask = np.zeros((s, s), np.uint8)
        bl = []
        for _ in range(rng.integers(1, max_objs + 1)):
            for _try in range(20):
                size = rng.uniform(10, 26)
                cx, cy = rng.uniform(size / 2 + 1, s - size / 2 - 1, 2)
                cand = [cx - size / 2, cy - size / 2, cx + size / 2, cy + size / 2]
                if all(_iou(cand, b) < 0.05 for b in bl):
                    break
            else:
                continue
            k = int(rng.integers(0, NUM_SHAPES))
            b = _draw(img, mask, k, cx, cy, size, rng.uniform(0, np.pi), _color(rng), k + 1)
            bl.append([float(v) for v in b] + [k])
        X[i], M[i] = img, mask
        boxes.append(np.array(bl, np.float32).reshape(-1, 5))
    return {"x": X, "mask": M, "boxes": boxes}


KP_CANON = np.array([[-0.4, -0.25], [0.4, -0.25], [0.0, 0.12], [-0.35, 0.45], [0.35, 0.45]])


def gen_faces(n, s=64, seed=0):
    """Synthetic 'faces' with 5 landmarks (eyes, nose, mouth corners)."""
    rng = np.random.default_rng(seed)
    X = np.empty((n, s, s, 3), np.uint8)
    K = np.empty((n, 5, 2), np.float32)
    for i in range(n):
        img = _background(rng, s)
        for _ in range(rng.integers(0, 3)):  # distractors
            _draw(img, None, int(rng.integers(0, 4)), *rng.uniform(5, s - 5, 2), rng.uniform(6, 14),
                  rng.uniform(0, 3), _color(rng), 0)
        a = rng.uniform(12, 20)
        b = a * rng.uniform(1.1, 1.35)
        ang = rng.uniform(-0.6, 0.6)
        cx, cy = rng.uniform(b + 1, s - b - 1, 2)
        skin = tuple(int(v) for v in rng.integers(150, 250, 3))
        cv2.ellipse(img, (int(cx), int(cy)), (int(a), int(b)), np.rad2deg(ang), 0, 360, skin, -1, cv2.LINE_AA)
        R = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
        pts = (KP_CANON * [a, b]) @ R.T + [cx, cy]
        dark = tuple(int(v) for v in rng.integers(0, 70, 3))
        for p in pts[:2]:
            cv2.circle(img, tuple(np.round(p).astype(int)), max(2, int(a * 0.13)), dark, -1, cv2.LINE_AA)
        cv2.circle(img, tuple(np.round(pts[2]).astype(int)), 2, dark, -1, cv2.LINE_AA)
        cv2.line(img, tuple(np.round(pts[3]).astype(int)), tuple(np.round(pts[4]).astype(int)), dark, 2, cv2.LINE_AA)
        X[i], K[i] = img, pts
    return {"x": X, "kp": K}


GENERATORS = {"classification": gen_classification, "scenes": gen_scenes, "faces": gen_faces}


def load(kind, split, n, seed):
    """Generate (or load cached) dataset split. Returns dict of arrays."""
    os.makedirs(CACHE, exist_ok=True)
    path = os.path.join(CACHE, f"{kind}_{split}_{n}_{seed}.npz")
    if os.path.exists(path):
        d = dict(np.load(path, allow_pickle=True))
        if "boxes" in d:
            d["boxes"] = list(d["boxes"])
        return d
    d = GENERATORS[kind](n, seed=seed)
    save = dict(d)
    if "boxes" in save:
        arr = np.empty(len(save["boxes"]), object)
        arr[:] = save["boxes"]
        save["boxes"] = arr
    np.savez_compressed(path, **save)
    return d


def fingerprint(d):
    return hashlib.sha256(d["x"][:64].tobytes()).hexdigest()[:12]
