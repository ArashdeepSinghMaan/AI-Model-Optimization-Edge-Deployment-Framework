"""Pre-processing variants. All produce identical NCHW float32 tensors, so their
cost can be compared directly (spec section 20: naive vs optimized vs fused)."""
import numpy as np
import cv2

MEAN, STD = 0.5, 0.25


def normalize_batch(x_uint8_nhwc: np.ndarray) -> np.ndarray:
    """Dataset-side normalization for already-sized uint8 NHWC batches."""
    x = x_uint8_nhwc.astype(np.float32) * (1.0 / 255.0)
    x = (x - MEAN) / STD
    return np.ascontiguousarray(x.transpose(0, 3, 1, 2))


def frame_naive(frame_bgr: np.ndarray, size: int) -> np.ndarray:
    """Step-by-step numpy pipeline: resize -> BGR2RGB -> float -> normalize -> CHW."""
    img = cv2.resize(frame_bgr, (size, size), interpolation=cv2.INTER_LINEAR)
    img = img[:, :, ::-1]
    img = img.astype(np.float32) / 255.0
    img = (img - MEAN) / STD
    return np.ascontiguousarray(img.transpose(2, 0, 1)[None])


def frame_fused(frame_bgr: np.ndarray, size: int) -> np.ndarray:
    """OpenCV fused path: one call does resize, swapRB, scale, mean-subtract, HWC->NCHW."""
    blob = cv2.dnn.blobFromImage(frame_bgr, scalefactor=1.0 / (255.0 * STD), size=(size, size),
                                 mean=(MEAN * 255,) * 3, swapRB=True, crop=False)
    return blob


def frame_fused_lut(frame_bgr: np.ndarray, size: int, _lut=np.array(
        [(i / 255.0 - MEAN) / STD for i in range(256)], np.float32)) -> np.ndarray:
    """Resize in uint8 first (4x less memory traffic), then a 256-entry LUT for normalize."""
    img = cv2.resize(frame_bgr, (size, size), interpolation=cv2.INTER_LINEAR)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return np.ascontiguousarray(_lut[img].transpose(2, 0, 1)[None])


VARIANTS = {"numpy_naive": frame_naive, "opencv_blob": frame_fused, "uint8_resize_lut": frame_fused_lut}
