"""Build a TensorRT engine from ONNX (FP32 / FP16 / INT8) — Jetson Orin target.

Run ON THE TARGET (engines are device-specific):
    python -m conversion.tensorrt.build_engine --onnx artifacts/seg_unet/model.onnx \
        --precision int8 --calib artifacts/seg_unet/calib.npy --out seg_int8.engine

Equivalent trtexec command (see build_trtexec.sh):
    trtexec --onnx=model.onnx --fp16 --minShapes=input:1x3x64x64 \
        --optShapes=input:1x3x64x64 --maxShapes=input:8x3x64x64 --saveEngine=model_fp16.engine

Status: written against the TensorRT 10 Python API; not executed in the CPU-only
results of this repository (no NVIDIA GPU available in the run environment).
"""
import argparse
import os
import numpy as np


def build(onnx_path, out_path, precision="fp16", calib=None, input_size=64, max_batch=8,
          workspace_gb=1, cache="calib.cache"):
    import tensorrt as trt
    logger = trt.Logger(trt.Logger.INFO)
    builder = trt.Builder(logger)
    network = builder.create_network(0)  # explicit batch is default in TRT 10
    parser = trt.OnnxParser(network, logger)
    with open(onnx_path, "rb") as f:
        if not parser.parse(f.read()):
            raise RuntimeError("\n".join(str(parser.get_error(i)) for i in range(parser.num_errors)))
    cfg = builder.create_builder_config()
    cfg.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_gb << 30)
    prof = builder.create_optimization_profile()
    s = (3, input_size, input_size)
    prof.set_shape("input", (1, *s), (1, *s), (max_batch, *s))
    cfg.add_optimization_profile(prof)
    if precision in ("fp16", "int8"):
        cfg.set_flag(trt.BuilderFlag.FP16)
    if precision == "int8":
        cfg.set_flag(trt.BuilderFlag.INT8)
        cfg.int8_calibrator = EntropyCalibrator(np.load(calib), cache)
        cfg.set_calibration_profile(prof)
    engine = builder.build_serialized_network(network, cfg)
    with open(out_path, "wb") as f:
        f.write(engine)
    return out_path


try:
    import tensorrt as _trt
    from cuda import cudart as _cudart

    class EntropyCalibrator(_trt.IInt8EntropyCalibrator2):
        """Feeds representative (train-split) batches; caches scales for reproducibility."""

        def __init__(self, data, cache, batch=8):
            super().__init__()
            self.data, self.cache, self.batch, self.i = data.astype(np.float32), cache, batch, 0
            _, self.dev = _cudart.cudaMalloc(self.data[:batch].nbytes)

        def get_batch_size(self):
            return self.batch

        def get_batch(self, names):
            if self.i + self.batch > len(self.data):
                return None
            b = np.ascontiguousarray(self.data[self.i:self.i + self.batch])
            _cudart.cudaMemcpy(self.dev, b.ctypes.data, b.nbytes, _cudart.cudaMemcpyKind.cudaMemcpyHostToDevice)
            self.i += self.batch
            return [int(self.dev)]

        def read_calibration_cache(self):
            return open(self.cache, "rb").read() if os.path.exists(self.cache) else None

        def write_calibration_cache(self, c):
            open(self.cache, "wb").write(c)
except ImportError:  # CPU-only environment
    EntropyCalibrator = None


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--precision", default="fp16", choices=["fp32", "fp16", "int8"])
    ap.add_argument("--calib")
    ap.add_argument("--input-size", type=int, default=64)
    a = ap.parse_args()
    build(a.onnx, a.out, a.precision, a.calib, a.input_size)
