"""Unified backend interface (spec section 33).

    model = OptimizedModel("model.onnx", backend="onnxruntime", precision="fp32")
    model.load()
    out = model.infer(x)          # x: NCHW float32 numpy
    stats = model.benchmark()

Every backend returns numpy outputs so accuracy evaluation and benchmarking code is
shared. Backends whose runtime isn't installed raise a clear error on load()."""
import os
import numpy as np

NUM_THREADS = int(os.environ.get("AMO_THREADS", "2"))


class Backend:
    name = "base"

    def __init__(self, path, precision="fp32", device="cpu", **kw):
        self.path, self.precision, self.device, self.kw = path, precision, device, kw

    def load(self):
        raise NotImplementedError

    def infer(self, x: np.ndarray) -> np.ndarray:
        raise NotImplementedError


class PyTorchBackend(Backend):
    """Eager PyTorch. `path` may be a .pt state-dict checkpoint or an nn.Module."""
    name = "pytorch"

    def load(self):
        import torch
        torch.set_num_threads(NUM_THREADS)
        self.torch = torch
        m = self.path if isinstance(self.path, torch.nn.Module) else torch.load(self.path, weights_only=False)
        m.eval()
        self.dtype = {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}[self.precision]
        self.model = m.to(self.dtype) if self.dtype != torch.float32 else m
        return self

    def infer(self, x):
        with self.torch.inference_mode():
            return self.model(self.torch.from_numpy(x).to(self.dtype)).float().numpy()


class TorchScriptBackend(PyTorchBackend):
    name = "torchscript"

    def load(self):
        import torch
        torch.set_num_threads(NUM_THREADS)
        self.torch, self.dtype = torch, torch.float32
        self.model = torch.jit.load(self.path)
        self.model.eval()
        return self


class ONNXRuntimeBackend(Backend):
    name = "onnxruntime"
    PROVIDERS = {"cpu": ["CPUExecutionProvider"],
                 "cuda": ["CUDAExecutionProvider", "CPUExecutionProvider"],
                 "tensorrt": ["TensorrtExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider"],
                 "openvino": ["OpenVINOExecutionProvider", "CPUExecutionProvider"]}

    def load(self):
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.intra_op_num_threads = NUM_THREADS
        so.inter_op_num_threads = 1
        level = self.kw.get("graph_opt", "all")
        so.graph_optimization_level = {
            "disabled": ort.GraphOptimizationLevel.ORT_DISABLE_ALL,
            "basic": ort.GraphOptimizationLevel.ORT_ENABLE_BASIC,
            "extended": ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED,
            "all": ort.GraphOptimizationLevel.ORT_ENABLE_ALL}[level]
        if self.kw.get("save_optimized"):
            so.optimized_model_filepath = self.kw["save_optimized"]
        self.sess = ort.InferenceSession(self.path, so, providers=self.PROVIDERS[self.device])
        self.inp = self.sess.get_inputs()[0].name
        return self

    def infer(self, x):
        return self.sess.run(None, {self.inp: x})[0]


class OpenVINOBackend(Backend):
    name = "openvino"

    def load(self):
        import openvino as ov
        core = ov.Core()
        cfg = {"INFERENCE_NUM_THREADS": NUM_THREADS, "PERFORMANCE_HINT": "LATENCY"}
        # On CPU, f32 IR executes in f32 unless a lower inference precision is requested.
        cfg["INFERENCE_PRECISION_HINT"] = {"fp32": "f32", "fp16": "f16", "bf16": "bf16", "int8": "f32"}[self.precision]
        dev = {"cpu": "CPU", "gpu": "GPU", "npu": "NPU"}[self.device]
        try:
            self.cm = core.compile_model(self.path, dev, cfg)
        except RuntimeError:  # precision hint unsupported on this CPU (e.g. no AVX512-FP16)
            cfg.pop("INFERENCE_PRECISION_HINT")
            self.cm = core.compile_model(self.path, dev, cfg)
        self.req = self.cm.create_infer_request()
        return self

    def infer(self, x):
        return self.req.infer({0: x})[0].copy()


class TensorRTBackend(Backend):
    """TensorRT engine runner (Jetson Orin / dGPU). Requires `tensorrt` and `cuda-python`.
    NOT executed in the CPU-only results of this repo; see deployment/jetson/."""
    name = "tensorrt"

    def load(self):
        import tensorrt as trt
        from cuda import cudart
        self.trt, self.cudart = trt, cudart
        logger = trt.Logger(trt.Logger.WARNING)
        with open(self.path, "rb") as f:
            self.engine = trt.Runtime(logger).deserialize_cuda_engine(f.read())
        self.ctx = self.engine.create_execution_context()
        self.names = [self.engine.get_tensor_name(i) for i in range(self.engine.num_io_tensors)]
        self.in_name = [n for n in self.names if self.engine.get_tensor_mode(n) == trt.TensorIOMode.INPUT][0]
        self.out_name = [n for n in self.names if self.engine.get_tensor_mode(n) == trt.TensorIOMode.OUTPUT][0]
        _, self.stream = cudart.cudaStreamCreate()
        self._bufs = {}
        return self

    def _buf(self, name, nbytes):
        if name not in self._bufs or self._bufs[name][1] < nbytes:
            _, ptr = self.cudart.cudaMalloc(nbytes)
            self._bufs[name] = (ptr, nbytes)
        return self._bufs[name][0]

    def infer(self, x):
        cr = self.cudart
        x = np.ascontiguousarray(x, np.float32)
        self.ctx.set_input_shape(self.in_name, x.shape)
        out_shape = tuple(self.ctx.get_tensor_shape(self.out_name))
        out = np.empty(out_shape, np.float32)
        d_in, d_out = self._buf(self.in_name, x.nbytes), self._buf(self.out_name, out.nbytes)
        cr.cudaMemcpyAsync(d_in, x.ctypes.data, x.nbytes, cr.cudaMemcpyKind.cudaMemcpyHostToDevice, self.stream)
        self.ctx.set_tensor_address(self.in_name, d_in)
        self.ctx.set_tensor_address(self.out_name, d_out)
        self.ctx.execute_async_v3(self.stream)
        cr.cudaMemcpyAsync(out.ctypes.data, d_out, out.nbytes, cr.cudaMemcpyKind.cudaMemcpyDeviceToHost, self.stream)
        cr.cudaStreamSynchronize(self.stream)
        return out


BACKENDS = {b.name: b for b in (PyTorchBackend, TorchScriptBackend, ONNXRuntimeBackend, OpenVINOBackend, TensorRTBackend)}


class OptimizedModel:
    def __init__(self, model_path, backend="pytorch", precision="fp32", device="cpu", **kw):
        self.impl = BACKENDS[backend](model_path, precision, device, **kw)
        self.backend, self.precision, self.device = backend, precision, device

    def load(self):
        self.impl.load()
        return self

    def infer(self, x):
        return self.impl.infer(x)

    def benchmark(self, input_shape=(1, 3, 64, 64), **kw):
        from benchmarking.bench import measure_latency
        return measure_latency(self.infer, input_shape, **kw)
