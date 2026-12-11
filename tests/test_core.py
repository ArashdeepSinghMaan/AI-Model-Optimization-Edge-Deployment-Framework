"""Unit tests: fusion exactness, export validation, quantization math, metrics,
pre-processing equivalence, pruning shape consistency.   Run: pytest -q tests/"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import pytest
import torch

from tasks import registry
from optimization.fusion.conv_bn import fuse_model
from optimization.pruning import prune as pr
from optimization.quantization import fake_quant as fq
from conversion import export as cx
from accuracy import metrics
from preprocessing.preprocess import VARIANTS
from postprocessing import postprocess as pp

torch.manual_seed(0)


def _randomize_bn(m):
    for mod in m.modules():
        if isinstance(mod, torch.nn.BatchNorm2d):
            mod.running_mean.uniform_(-0.5, 0.5); mod.running_var.uniform_(0.5, 2)
            mod.weight.data.uniform_(0.5, 1.5); mod.bias.data.uniform_(-0.2, 0.2)
    return m.eval()


@pytest.mark.parametrize("name", list(registry.TASKS))
def test_fusion_is_exact(name):
    m = _randomize_bn(registry.get(name).build())
    f = fuse_model(m)
    x = torch.randn(2, 3, 64, 64)
    with torch.no_grad():
        assert torch.allclose(m(x), f(x), atol=1e-4)
    assert f.fused_count > 0


@pytest.mark.parametrize("name", list(registry.TASKS))
def test_onnx_export_matches(tmp_path, name):
    import onnxruntime as ort
    m = _randomize_bn(registry.get(name).build())
    p = cx.export_onnx(m, str(tmp_path / "m.onnx"))
    x = np.random.randn(3, 3, 64, 64).astype(np.float32)   # dynamic batch
    s = ort.InferenceSession(p, providers=["CPUExecutionProvider"])
    with torch.no_grad():
        r = cx.validate(lambda a: m(torch.from_numpy(a)).numpy(), lambda a: s.run(None, {"input": a})[0], x)
    assert r["passed"] and r["max_abs_err"] < 1e-3


@pytest.mark.parametrize("name", list(registry.TASKS))
def test_structured_pruning_shapes(name):
    m = registry.get(name).build().eval()
    p = pr.structured_prune(m, 0.5)
    x = torch.randn(1, 3, 64, 64)
    assert p(x).shape == m(x).shape
    assert sum(q.numel() for q in p.parameters()) < 0.45 * sum(q.numel() for q in m.parameters())


def test_unstructured_sparsity():
    m = registry.get("custom_cls").build()
    u = pr.make_permanent(pr.unstructured_prune(m, 0.5))
    assert abs(pr.sparsity(u) - 0.5) < 0.01


def test_quant_params_roundtrip():
    x = torch.linspace(-1, 3, 1000)
    s, zp, qmin, qmax = fq.quant_params(x.min(), x.max(), symmetric=False)
    xq = torch.fake_quantize_per_tensor_affine(x, float(s), int(zp), qmin, qmax)
    assert (x - xq).abs().max() <= float(s) / 2 + 1e-6      # error bounded by half a step
    demo = fq.quantization_error_demo(torch.randn(8, 4, 3, 3))
    assert demo["per_channel_sym"]["mse"] <= demo["per_tensor_sym"]["mse"] + 1e-12


def test_qat_convert_roundtrip():
    m = registry.get("custom_cls").build().eval()
    q = fq.prepare_qat(m)
    fq.calibrate(q, [torch.randn(4, 3, 64, 64)])
    f = fq.convert_to_float(q).eval()
    x = torch.randn(2, 3, 64, 64)
    with torch.no_grad():
        assert torch.allclose(m(x), f(x), atol=1e-5)          # no QAT steps -> identical weights
        assert (q(x) - m(x)).abs().max() < 0.5                # fake-quant close but not exact


def test_preprocess_variants_equivalent():
    f = np.random.default_rng(0).integers(0, 256, (480, 640, 3), dtype=np.uint8)
    ref = VARIANTS["numpy_naive"](f, 64)
    for k, fn in VARIANTS.items():
        out = fn(f, 64)
        assert out.shape == ref.shape and out.dtype == np.float32
        assert np.abs(out - ref).max() < 0.05, k


def test_detection_metrics_perfect():
    gt = [np.array([[10, 10, 30, 30, 1], [40, 40, 60, 60, 2]], np.float32)]
    det = [np.array([[10, 10, 30, 30, 0.9, 1], [40, 40, 60, 60, 0.8, 2]], np.float32)]
    m = metrics.detection_metrics(det, gt)
    assert m["mAP50"] == pytest.approx(100) and m["mAP50_95"] == pytest.approx(100) and m["f1"] == pytest.approx(100)


def test_segmentation_and_keypoint_metrics():
    g = np.random.default_rng(0).integers(0, 5, (2, 16, 16))
    assert metrics.segmentation_metrics(g, g)["mIoU"] == pytest.approx(100)
    k = np.random.rand(3, 5, 2).astype(np.float32) * 50
    k[:, 1] = k[:, 0] + [10, 0]
    assert metrics.keypoint_metrics(k, k)["NME"] == 0


def test_centernet_decode_roundtrip():
    t = registry.Detection()
    d = {"x": np.zeros((1, 64, 64, 3), np.uint8), "boxes": [np.array([[8, 12, 28, 30, 2]], np.float32)]}
    t.prepare_targets(d)
    out = np.concatenate([d["hm"], d["reg"]], 1)
    det = pp.detect(out)[0]
    best = det[det[:, 4].argmax()]
    assert int(best[5]) == 2
    assert metrics._iou_matrix(best[None, :4], d["boxes"][0][:, :4])[0, 0] > 0.9
