"""Task definitions: model factory, data, targets, loss, distillation loss and a
backend-agnostic evaluate(predict_fn). predict_fn maps an NCHW float32 numpy batch to
the model's single output tensor, so the *same* evaluation runs on PyTorch,
TorchScript, ONNX Runtime, OpenVINO or TensorRT outputs."""
import numpy as np
import torch
import torch.nn.functional as F

from datasets import synthetic
from preprocessing.preprocess import normalize_batch
from postprocessing import postprocess as pp
from accuracy import metrics
from models.custom.shapenet import ShapeNet
from models.semantic_segmentation.unet import UNetSmall
from models.object_detection.centernet import CenterNetSmall
from models.fan.hourglass import FANSmall


class Task:
    name = ""
    family = ""
    input_size = 64
    primary = ""
    higher_is_better = True
    n_train, n_val, n_calib = 4000, 500, 256
    epochs, lr, batch = 8, 3e-3, 64

    def __init__(self):
        self._data = None

    # ---- data ----
    def data(self):
        if self._data is None:
            tr = synthetic.load(self.kind, "train", self.n_train, seed=1)
            va = synthetic.load(self.kind, "val", self.n_val, seed=2)
            self._data = {"train": tr, "val": va}
            self.prepare_targets(tr)
        return self._data

    def prepare_targets(self, d):
        pass

    def calibration_batch(self):
        """Representative inputs for INT8 calibration (from the train split, never val)."""
        x = self.data()["train"]["x"][: self.n_calib]
        return normalize_batch(x)

    def val_inputs(self):
        return normalize_batch(self.data()["val"]["x"])

    def train_batches(self, rng):
        d = self.data()["train"]
        idx = rng.permutation(len(d["x"]))
        for i in range(0, len(idx) - self.batch + 1, self.batch):
            j = idx[i: i + self.batch]
            yield torch.from_numpy(normalize_batch(d["x"][j])), self.targets(d, j)

    # ---- evaluation ----
    def predict_all(self, predict_fn, bs=100):
        x = self.val_inputs()
        return np.concatenate([predict_fn(x[i: i + bs]) for i in range(0, len(x), bs)], 0)

    def evaluate(self, predict_fn):
        return self.score(self.predict_all(predict_fn))

    def kd_loss(self, s, t):
        return F.mse_loss(s, t)


class Classification(Task):
    name, family, kind = "custom_cls", "custom", "classification"
    primary = "top1"
    n_train, n_val, epochs = 6000, 1000, 8

    def build(self, width=1.0):
        return ShapeNet(4, width)

    def targets(self, d, j):
        return torch.from_numpy(d["y"][j])

    def loss(self, out, y):
        return F.cross_entropy(out, y)

    def kd_loss(self, s, t, T=4.0):
        return F.kl_div(F.log_softmax(s / T, 1), F.softmax(t / T, 1), reduction="batchmean") * T * T

    def score(self, out):
        return metrics.classification_metrics(pp.classify(out), self.data()["val"]["y"])


class Segmentation(Task):
    name, family, kind = "seg_unet", "semantic_segmentation", "scenes"
    primary = "mIoU"
    epochs = 8

    def build(self, width=1.0):
        return UNetSmall(5, width)

    def targets(self, d, j):
        return torch.from_numpy(d["mask"][j].astype(np.int64))

    def loss(self, out, y):
        return F.cross_entropy(out, y)

    def kd_loss(self, s, t, T=2.0):
        return F.kl_div(F.log_softmax(s / T, 1), F.softmax(t / T, 1), reduction="none").sum(1).mean() * T * T

    def score(self, out):
        return metrics.segmentation_metrics(pp.segment(out), self.data()["val"]["mask"])


def _gauss(h, w, cx, cy, sigma):
    ys, xs = np.ogrid[:h, :w]
    return np.exp(-((xs - cx) ** 2 + (ys - cy) ** 2) / (2 * sigma ** 2))


class Detection(Task):
    name, family, kind = "det_centernet", "object_detection", "scenes"
    primary = "mAP50_95"
    epochs = 12
    NC, S = 4, pp.STRIDE_DET

    def build(self, width=1.0):
        return CenterNetSmall(self.NC, width)

    def prepare_targets(self, d):
        n, g = len(d["x"]), self.input_size // self.S
        hm = np.zeros((n, self.NC, g, g), np.float32)
        reg = np.zeros((n, 4, g, g), np.float32)
        msk = np.zeros((n, g, g), np.float32)
        for i, bxs in enumerate(d["boxes"]):
            for x1, y1, x2, y2, c in bxs:
                cx, cy = (x1 + x2) / 2 / self.S, (y1 + y2) / 2 / self.S
                w, h = (x2 - x1) / self.S, (y2 - y1) / self.S
                ix, iy = min(int(cx), g - 1), min(int(cy), g - 1)
                sigma = max(0.5, min(w, h) / 6)
                hm[i, int(c)] = np.maximum(hm[i, int(c)], _gauss(g, g, ix, iy, sigma))
                hm[i, int(c), iy, ix] = 1.0
                reg[i, :, iy, ix] = [w, h, cx - ix, cy - iy]
                msk[i, iy, ix] = 1
        d["hm"], d["reg"], d["regmask"] = hm, reg, msk

    def targets(self, d, j):
        return tuple(torch.from_numpy(d[k][j]) for k in ("hm", "reg", "regmask"))

    def loss(self, out, tgt):
        hm_t, reg_t, m = tgt
        p = out[:, : self.NC].clamp(1e-4, 1 - 1e-4)
        pos = hm_t.eq(1).float()
        neg = 1 - pos
        pl = -(torch.log(p) * (1 - p) ** 2 * pos).sum()
        nl = -(torch.log(1 - p) * p ** 2 * (1 - hm_t) ** 4 * neg).sum()
        npos = pos.sum().clamp(min=1)
        reg = (F.l1_loss(out[:, self.NC:], reg_t, reduction="none") * m[:, None]).sum() / npos
        return (pl + nl) / npos + 0.5 * reg

    def kd_loss(self, s, t):
        return F.mse_loss(s[:, : self.NC], t[:, : self.NC]) * 50 + \
            0.05 * F.l1_loss(s[:, self.NC:] * (t[:, : self.NC].amax(1, keepdim=True) > 0.3),
                             t[:, self.NC:] * (t[:, : self.NC].amax(1, keepdim=True) > 0.3))

    def score(self, out):
        return metrics.detection_metrics(pp.detect(out, self.NC), self.data()["val"]["boxes"], self.NC)


class Keypoints(Task):
    name, family, kind = "fan_kp", "fan", "faces"
    primary = "NME"
    higher_is_better = False
    epochs = 10
    K, S = 5, pp.STRIDE_KP

    def build(self, width=1.0):
        return FANSmall(self.K, width)

    def prepare_targets(self, d):
        g = self.input_size // self.S
        kp = (d["kp"] - (self.S - 1) / 2.0) / self.S
        hm = np.zeros((len(kp), self.K, g, g), np.float32)
        for i in range(len(kp)):
            for k in range(self.K):
                hm[i, k] = _gauss(g, g, kp[i, k, 0], kp[i, k, 1], 1.0)
        d["hm"] = hm

    def targets(self, d, j):
        return torch.from_numpy(d["hm"][j])

    def loss(self, out, y):
        return F.mse_loss(out, y) * 100

    def kd_loss(self, s, t):
        return F.mse_loss(s, t) * 100

    def score(self, out):
        return metrics.keypoint_metrics(pp.keypoints(out), self.data()["val"]["kp"])


TASKS = {t.name: t for t in (Classification, Segmentation, Detection, Keypoints)}


def get(name) -> Task:
    return TASKS[name]()
