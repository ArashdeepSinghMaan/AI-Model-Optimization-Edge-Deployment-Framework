"""Model export + conversion validation (spec sections 13, 14, 34).
A conversion is only accepted after its outputs are compared to the PyTorch reference."""
import os
import warnings
import numpy as np
import torch


def export_onnx(model, path, input_size=64, opset=17, dynamic_batch=True, constant_folding=True):
    model.eval()
    x = torch.randn(1, 3, input_size, input_size)
    dyn = {"input": {0: "batch"}, "output": {0: "batch"}} if dynamic_batch else None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        torch.onnx.export(model, (x,), path, input_names=["input"], output_names=["output"],
                          opset_version=opset, dynamic_axes=dyn, dynamo=False,
                          do_constant_folding=constant_folding, training=torch.onnx.TrainingMode.EVAL)
    return path


def export_torchscript(model, path, input_size=64):
    model.eval()
    with torch.no_grad():
        ts = torch.jit.trace(model, torch.randn(1, 3, input_size, input_size))
        ts = torch.jit.freeze(ts)          # folds BN/constants -> graph-level optimization
    ts.save(path)
    return path


def onnx_to_fp16(src, dst):
    import onnx
    from onnxconverter_common import float16
    m = float16.convert_float_to_float16(onnx.load(src), keep_io_types=True)
    onnx.save(m, dst)
    return dst


def onnx_to_openvino(src, dst_xml, fp16=False):
    import openvino as ov
    m = ov.convert_model(src)
    ov.save_model(m, dst_xml, compress_to_fp16=fp16)
    return dst_xml


def compare_outputs(ref: np.ndarray, out: np.ndarray):
    ref = ref.astype(np.float64).ravel(); out = out.astype(np.float64).ravel()
    diff = np.abs(ref - out)
    cos = float(ref @ out / max(np.linalg.norm(ref) * np.linalg.norm(out), 1e-12))
    return {"max_abs_err": float(diff.max()), "mean_abs_err": float(diff.mean()),
            "rel_err": float(diff.sum() / max(np.abs(ref).sum(), 1e-12)), "cosine": cos}


def validate(ref_fn, test_fn, x, tol_cos=0.999):
    r = compare_outputs(ref_fn(x), test_fn(x))
    r["passed"] = bool(r["cosine"] >= tol_cos)
    return r
