# Optimization techniques: implementation notes

| Technique | Code | Notes |
|---|---|---|
| Conv+BN folding | `optimization/fusion/conv_bn.py` | Exact algebraic fold (tested to 1e-4). Exporters do it automatically. In eager PyTorch it removes one op per layer. |
| Structured pruning | `optimization/pruning/prune.py` | L1-norm channel importance. torch-pruning's DependencyGraph keeps skip/concat channels consistent. Output heads are never pruned. The model is then fine-tuned for `max(2, epochs/4)` epochs. |
| Unstructured pruning | same | Global magnitude. The result is a dense tensor with zeros: it compresses better (gzip) but runs at the same speed on dense kernels. |
| INT8 concepts | `optimization/quantization/fake_quant.py` | Scale and zero-point, symmetric vs asymmetric, per-tensor vs per-channel (`quantization_error_demo`), EMA activation observers, STE. |
| PTQ (ORT) | `optimization/quantization/backend_ptq.py` | Static QDQ, per-channel int8 weights, uint8 activations, with MinMax / Entropy / Percentile(99.99) calibration on 256 train images. |
| PTQ (OpenVINO) | same | NNCF `quantize`, mixed preset. |
| QAT | `fake_quant.prepare_qat` → `train` → `convert_to_float` → backend PTQ | Weights are fine-tuned under INT8 simulation. The deployment toolchain then re-derives the scales. |
| Per-layer sensitivity | `run_experiments.Runner.sensitivity` | Quantize exactly one layer (weights + input activation) and measure the metric change. This answers "which layers should stay FP16?" |
| Distillation | `common/train.py` (`teacher=`), `Task.kd_loss` | Classification/segmentation: temperature KL. Detection: heatmap MSE + regression L1 where the teacher is confident. Keypoints: heatmap MSE. |
| Graph optimization | `optimization/graph/onnx_graph.py` | Raw export (with BN) → exporter constant folding → onnxslim → ORT-fused graph (FusedConv). Latency is measured at each ORT optimization level. |
