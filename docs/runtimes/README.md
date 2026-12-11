# Runtimes / backends

All runtimes implement `runtimes.backends.Backend` (`load()`, `infer(np) -> np`). `OptimizedModel(path, backend, precision, device)` is the unified API.

| Backend | Formats | Precisions exercised | Status |
|---|---|---|---|
| `pytorch` | full-module `.pt` | fp32, bf16 | run (CPU) |
| `torchscript` | traced + frozen `.pt` | fp32 | run (CPU) |
| `onnxruntime` | `.onnx` (QDQ for int8) | fp32, fp16, int8 | run (CPU EP); CUDA/TensorRT/OpenVINO EPs selectable via `device=` |
| `openvino` | IR `.xml/.bin` | fp32, fp16-IR, int8 (NNCF) | run (CPU) |
| `tensorrt` | serialized `.engine` | fp32/fp16/int8 | implemented, **not run** (needs NVIDIA GPU / Jetson) |

Planned (same interface): TFLite, TVM, ExecuTorch, NCNN. Add a `Backend` subclass and register it in `BACKENDS`.

**Validation rule:** every exported or compiled model is compared with the PyTorch FP32 reference on 32 validation images. The max/mean absolute error, relative error and cosine similarity go into `validation_vs_fp32`. Each one is also re-scored on the full validation set with the same task metric code.
