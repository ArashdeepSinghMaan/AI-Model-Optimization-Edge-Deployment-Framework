"""Post-training static INT8 quantization through deployment toolchains.

ONNX Runtime: QDQ format, per-channel weights, calibration methods MinMax/Entropy/Percentile.
OpenVINO:    NNCF post-training quantization (mixed preset).
TensorRT:    see conversion/tensorrt/build_engine.py (entropy calibrator).
All use calibration data from the *train* split; accuracy is measured on val.
"""
import numpy as np


def ort_static_int8(src, dst, calib: np.ndarray, method="minmax", per_channel=True, bs=16):
    from onnxruntime.quantization import (quantize_static, CalibrationDataReader, QuantFormat,
                                          QuantType, CalibrationMethod)
    from onnxruntime.quantization.shape_inference import quant_pre_process

    class Reader(CalibrationDataReader):
        def __init__(self):
            self.it = iter([{"input": calib[i:i + bs]} for i in range(0, len(calib), bs)])

        def get_next(self):
            return next(self.it, None)

    pre = dst.replace(".onnx", "_pre.onnx")
    quant_pre_process(src, pre, skip_symbolic_shape=True)
    cm = {"minmax": CalibrationMethod.MinMax, "entropy": CalibrationMethod.Entropy,
          "percentile": CalibrationMethod.Percentile}[method]
    extra = {"CalibMovingAverage": False}
    if method == "percentile":
        extra["CalibPercentile"] = 99.99
    quantize_static(pre, dst, Reader(), quant_format=QuantFormat.QDQ, per_channel=per_channel,
                    activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8,
                    calibrate_method=cm, extra_options=extra)
    import os
    os.remove(pre)
    return dst


def openvino_int8(src_onnx, dst_xml, calib: np.ndarray, bs=16):
    import nncf
    import openvino as ov
    model = ov.Core().read_model(src_onnx)
    ds = nncf.Dataset([calib[i:i + bs] for i in range(0, len(calib), bs)])
    qm = nncf.quantize(model, ds, preset=nncf.QuantizationPreset.MIXED, subset_size=len(calib))
    ov.save_model(qm, dst_xml)
    return dst_xml
