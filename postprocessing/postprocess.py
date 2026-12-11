"""Backend-independent post-processing (numpy / OpenCV), profiled as its own stage."""
import numpy as np
import cv2

STRIDE_DET = 4
STRIDE_KP = 2


def classify(logits):
    return logits.argmax(1)


def segment(logits):
    return logits.argmax(1).astype(np.uint8)


def detect(out, num_classes=4, topk=40, thresh=0.05):
    """CenterNet decode: 3x3 max-pool peak NMS -> top-k -> boxes.
    out: [N, C+4, h, w]. Returns list of arrays [k, 6] = x1,y1,x2,y2,score,cls."""
    res = []
    kernel = np.ones((3, 3), np.uint8)
    for o in out:
        hm = o[:num_classes]
        peaks = np.empty_like(hm)
        for c in range(num_classes):
            peaks[c] = cv2.dilate(hm[c], kernel)
        keep = (hm == peaks) & (hm > thresh)
        c_idx, ys, xs = np.nonzero(keep)
        scores = hm[c_idx, ys, xs]
        if len(scores) > topk:
            sel = np.argpartition(-scores, topk)[:topk]
            c_idx, ys, xs, scores = c_idx[sel], ys[sel], xs[sel], scores[sel]
        w = o[num_classes, ys, xs]
        h = o[num_classes + 1, ys, xs]
        cx = xs + o[num_classes + 2, ys, xs]
        cy = ys + o[num_classes + 3, ys, xs]
        boxes = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], 1) * STRIDE_DET
        res.append(np.concatenate([boxes, scores[:, None], c_idx[:, None]], 1).astype(np.float32))
    return res


def keypoints(hm):
    """Argmax + quarter-pixel shift toward the higher neighbour (standard FAN decode)."""
    n, k, h, w = hm.shape
    flat = hm.reshape(n, k, -1).argmax(-1)
    ys, xs = np.divmod(flat, w)
    xs_f, ys_f = xs.astype(np.float32), ys.astype(np.float32)
    ii, kk = np.meshgrid(np.arange(n), np.arange(k), indexing="ij")
    xl, xr = np.clip(xs - 1, 0, w - 1), np.clip(xs + 1, 0, w - 1)
    yu, yd = np.clip(ys - 1, 0, h - 1), np.clip(ys + 1, 0, h - 1)
    xs_f += 0.25 * np.sign(hm[ii, kk, ys, xr] - hm[ii, kk, ys, xl])
    ys_f += 0.25 * np.sign(hm[ii, kk, yd, xs] - hm[ii, kk, yu, xs])
    return np.stack([xs_f, ys_f], -1) * STRIDE_KP + (STRIDE_KP - 1) / 2.0
