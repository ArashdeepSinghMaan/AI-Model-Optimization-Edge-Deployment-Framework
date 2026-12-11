"""Task-specific accuracy metrics (spec section 26)."""
import numpy as np


# ---------------- classification ----------------
def classification_metrics(pred, y, num_classes=4):
    acc = float((pred == y).mean())
    f1s = []
    for c in range(num_classes):
        tp = ((pred == c) & (y == c)).sum()
        p = tp / max((pred == c).sum(), 1)
        r = tp / max((y == c).sum(), 1)
        f1s.append(0 if p + r == 0 else 2 * p * r / (p + r))
    return {"top1": acc * 100, "macro_f1": float(np.mean(f1s)) * 100}


# ---------------- segmentation ----------------
def segmentation_metrics(pred, gt, num_classes=5):
    cm = np.bincount(gt.reshape(-1).astype(np.int64) * num_classes + pred.reshape(-1),
                     minlength=num_classes ** 2).reshape(num_classes, num_classes)
    tp = np.diag(cm).astype(np.float64)
    fp, fn = cm.sum(0) - tp, cm.sum(1) - tp
    iou = tp / np.maximum(tp + fp + fn, 1)
    dice = 2 * tp / np.maximum(2 * tp + fp + fn, 1)
    prec = tp / np.maximum(tp + fp, 1)
    rec = tp / np.maximum(tp + fn, 1)
    return {"pixel_acc": float(tp.sum() / cm.sum()) * 100, "mIoU": float(iou.mean()) * 100,
            "dice": float(dice.mean()) * 100, "precision": float(prec.mean()) * 100,
            "recall": float(rec.mean()) * 100}


# ---------------- detection ----------------
def _iou_matrix(a, b):
    ix1 = np.maximum(a[:, None, 0], b[None, :, 0]); iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2]); iy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]); ab = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(aa[:, None] + ab[None] - inter, 1e-9)


def _ap(rec, prec):
    mrec = np.concatenate([[0], rec, [1]]); mpre = np.concatenate([[0], prec, [0]])
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def detection_metrics(dets, gts, num_classes=4, op_thresh=0.3):
    """dets: list of [k,6] (x1,y1,x2,y2,score,cls); gts: list of [m,5] (x1,y1,x2,y2,cls).
    COCO-style mAP@50:95 (all-point interpolation) + P/R/F1 at a fixed operating threshold."""
    thresholds = np.arange(0.5, 0.96, 0.05)
    aps = np.zeros((len(thresholds), num_classes))
    for c in range(num_classes):
        recs = []
        npos = 0
        for i, (d, g) in enumerate(zip(dets, gts)):
            gc = g[g[:, 4] == c]
            dc = d[d[:, 5] == c]
            npos += len(gc)
            if len(dc):
                ious = _iou_matrix(dc[:, :4], gc[:, :4]) if len(gc) else np.zeros((len(dc), 0))
                recs.append((dc[:, 4], ious, i))
        if npos == 0:
            aps[:, c] = np.nan
            continue
        for ti, t in enumerate(thresholds):
            scores, tps = [], []
            for s, ious, _ in recs:
                order = np.argsort(-s)
                used = np.zeros(ious.shape[1], bool)
                for j in order:
                    hit = False
                    if ious.shape[1]:
                        cand = np.where((ious[j] >= t) & ~used)[0]
                        if len(cand):
                            used[cand[np.argmax(ious[j, cand])]] = True
                            hit = True
                    scores.append(s[j]); tps.append(hit)
            if not scores:
                continue
            o = np.argsort(-np.array(scores))
            tp = np.array(tps)[o].astype(np.float64)
            ctp, cfp = np.cumsum(tp), np.cumsum(1 - tp)
            aps[ti, c] = _ap(ctp / npos, ctp / np.maximum(ctp + cfp, 1e-9))
    # operating-point P/R/F1 at IoU 0.5
    tp_all = fp_all = fn_all = 0
    for d, g in zip(dets, gts):
        d = d[d[:, 4] >= op_thresh]
        matched = np.zeros(len(g), bool)
        for det in d[np.argsort(-d[:, 4])]:
            if len(g):
                ious = _iou_matrix(det[None, :4], g[:, :4])[0]
                ious[(g[:, 4] != det[5]) | matched] = 0
                j = ious.argmax()
                if ious[j] >= 0.5:
                    matched[j] = True; tp_all += 1; continue
            fp_all += 1
        fn_all += (~matched).sum()
    p = tp_all / max(tp_all + fp_all, 1); r = tp_all / max(tp_all + fn_all, 1)
    return {"mAP50": float(np.nanmean(aps[0])) * 100, "mAP50_95": float(np.nanmean(aps)) * 100,
            "precision": p * 100, "recall": r * 100, "f1": (0 if p + r == 0 else 2 * p * r / (p + r)) * 100}


# ---------------- keypoints ----------------
def keypoint_metrics(pred, gt):
    """NME normalised by inter-ocular distance (kp 0,1); PCK@0.2 of inter-ocular distance."""
    iod = np.linalg.norm(gt[:, 0] - gt[:, 1], axis=-1)
    err = np.linalg.norm(pred - gt, axis=-1)
    nerr = err / iod[:, None]
    return {"NME": float(nerr.mean()) * 100, "PCK@0.2": float((nerr < 0.2).mean()) * 100,
            "kp_err_px": float(err.mean())}
