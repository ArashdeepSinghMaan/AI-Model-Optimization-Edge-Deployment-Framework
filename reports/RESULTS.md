# Results — AI Model Optimization & Edge Deployment Framework

Generated from `results/results.jsonl` (160 records, git `888867a`).

**Hardware:** Intel(R) Xeon(R) Processor @ 2.30GHz, 2 logical cores, 2 inference threads, no GPU.  
**Software:** python 3.13.18, torch 2.15.0+cu132, onnx 1.23.2, onnxruntime 1.29.0, openvino 2026.5.1-23908-ab249a03430-releases/2026/5.1, nncf 3.5.0, torch_pruning 1.6.0, numpy 2.5.3, cv2 5.0.0  
**Data:** procedurally generated, seeded datasets (`datasets/synthetic.py`, synthetic-v2).  
**Latency:** median of ≥200 runs after 30 warm-ups, batch 1, 64×64 input; FPS b8 = throughput at batch 8. Memory = RSS increase for load + first inference in a fresh process.

> TensorRT / Jetson Orin rows (EXP-025, EXP-026) are **not** in this report: no NVIDIA GPU was available. The engine builder, INT8 calibrator, TensorRT runtime backend and Jetson scripts are implemented in `conversion/tensorrt/`, `runtimes/backends.py` and `deployment/jetson/` and must be run on the device.

## Headline: fastest configuration within the accuracy budget

Accuracy budget: ≤1.0 point drop (top-1 / mIoU / mAP50:95) or ≤0.25 NME increase vs the FP32 PyTorch baseline.

| Task | Baseline (PyTorch FP32) | Fastest acceptable (batch 1) | Latency | Speed-up | Metric | Highest b8 throughput |
|---|---|---|---:|---:|---:|---|
| custom_cls | 1.506 ms, top1 97.80 | qat_int8 / openvino_int8_qat | 0.238 ms | **6.3×** | 97.40 (-0.40) | ptq_int8_openvino / openvino_int8_nncf: 7,692 FPS (6.0×) |
| seg_unet | 3.515 ms, mIoU 98.15 | qat_int8 / openvino_int8_qat | 0.560 ms | **6.3×** | 98.38 (+0.23) | qat_int8 / openvino_int8_qat: 3,664 FPS (7.3×) |
| det_centernet | 2.104 ms, mAP50_95 88.70 | structured_prune_50_long_ft / ort_fp32 | 0.316 ms | **6.6×** | 87.93 (-0.77) | qat_int8 / openvino_int8_qat: 8,219 FPS (9.5×) |
| fan_kp | 2.297 ms, NME 3.15 | ptq_int8_openvino / openvino_int8_nncf | 0.341 ms | **6.7×** | 3.15 (+0.00) | qat_int8 / openvino_int8_qat: 6,517 FPS (7.3×) |

![accuracy vs latency](figures/accuracy_vs_latency.png)

![MACs vs latency](figures/macs_vs_latency.png)

![pruning](figures/pruning_curves.png)

![end to end](figures/end_to_end_breakdown.png)

![int8 sensitivity](figures/int8_sensitivity.png)

## Custom CNN classifier (ShapeNet) — `custom_cls`

**Pruning** (top1; latency p50 ms)

| Experiment | Params | MACs | Sparsity | Size gz MB | before FT | after FT | PyTorch ms | ORT ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline | 294.52K | 54.67M | 0% | 1.05 | — | 97.80 | 1.506 | 0.442 |
| Unstructured 50% | 294.52K | 54.67M | 50% | 0.64 | 97.20 | 97.00 | 1.862 | 0.474 |
| Structured 10% | 224.66K | 39.44M | 0% | 0.81 | 85.20 | 97.80 | 1.675 | 0.487 |
| Structured 30% | 136.72K | 22.15M | 0% | 0.49 | 24.60 | 96.60 | 1.198 | 0.423 |
| Structured 50% | 74.11K | 14.36M | 0% | 0.27 | 24.60 | 95.60 | 0.970 | 0.223 |
| Structured 70% | 21.82K | 4.13M | 0% | 0.09 | 24.60 | 77.50 | 0.559 | 0.233 |
| Structured 50%, full-length FT | 74.11K | 14.36M | 0% | 0.27 | 24.60 | 97.60 | 0.945 | 0.408 |
| Structured 70%, full-length FT | 21.82K | 4.13M | 0% | 0.09 | 24.60 | 93.80 | 0.609 | 0.190 |

**Quantization** (FP32 ORT = 97.80 top1, 0.442 ms)

| Method | Backend | top1 | Δ vs FP32 | p50 ms | FPS b8 | Size MB | cos vs FP32 |
|---|---|---:|---:|---:|---:|---:|---:|
| FP16 (ORT CPU) | onnxruntime | 97.80 | +0.00 | 0.425 | 2,628 | 0.57 | 1.00000 |
| FP16-compressed IR (OpenVINO) | openvino | 97.80 | +0.00 | 0.527 | 2,656 | 0.59 | 1.00000 |
| PTQ INT8 MinMax | onnxruntime | 97.50 | -0.30 | 0.260 | 4,894 | 0.30 | 0.99992 |
| PTQ INT8 Entropy | onnxruntime | 97.50 | -0.30 | 0.271 | 4,848 | 0.30 | 0.99992 |
| PTQ INT8 Percentile 99.99 | onnxruntime | 97.80 | +0.00 | 0.276 | 4,842 | 0.30 | 0.99962 |
| PTQ INT8 NNCF | openvino | 97.60 | -0.20 | 0.260 | 7,692 | 0.37 | 0.99994 |
| QAT → INT8 | onnxruntime | 97.40 | -0.40 | 0.279 | 4,787 | 0.30 | 0.99736 |
| QAT → INT8 NNCF | openvino | 97.40 | -0.40 | 0.238 | 7,588 | 0.37 | 0.99727 |

Fake-quant (simulated INT8) top1 in PyTorch: before QAT 97.80 → after QAT 97.40.

**Architecture + distillation** (0.5× width student)

| Model | Params | MACs | top1 | PyTorch ms | ORT ms |
|---|---:|---:|---:|---:|---:|
| Teacher (1.0×) | 294.52K | 54.67M | 97.80 | 1.506 | 0.442 |
| Student, labels only | 74.11K | 14.36M | 96.20 | 1.199 | 0.228 |
| Student + KD | 74.11K | 14.36M | 96.80 | 0.847 | 0.262 |

**Graph optimization**

| Graph | Nodes | Op histogram |
|---|---:|---|
| raw_no_folding | 27 | Conv×8, BatchNormalization×8, Relu×8, GlobalAveragePool×1, Flatten×1, Gemm×1 |
| exported | 19 | Conv×8, Relu×8, GlobalAveragePool×1, Flatten×1, Gemm×1 |
| onnxslim | 19 | Conv×8, Relu×8, GlobalAveragePool×1, Flatten×1, Gemm×1 |
| ort_extended_fused | 11 | FusedConv×8, GlobalAveragePool×1, Flatten×1, Gemm×1 |

| ORT graph optimization level | p50 ms | FPS b8 |
|---|---:|---:|
| disabled | 0.882 | 1,339 |
| basic | 0.950 | 1,233 |
| extended | 0.848 | 1,321 |
| all | 0.412 | 2,685 |

**End-to-end (640×480 camera frame → result)**

| Pipeline | Capture | Preprocess | Inference | Postprocess | Total ms | FPS |
|---|---:|---:|---:|---:|---:|---:|
| naive: numpy pre + PyTorch eager FP32 | 0.147 | 0.103 | 1.917 | 0.005 | 2.180 | 459 |
| opencv blob + ORT FP32 | 0.121 | 0.039 | 0.477 | 0.003 | 0.646 | 1549 |
| uint8 resize+LUT + OpenVINO FP32 | 0.130 | 0.064 | 0.764 | 0.004 | 0.970 | 1031 |
| opencv blob + OpenVINO INT8 | 0.133 | 0.056 | 0.457 | 0.003 | 0.671 | 1490 |

Pre-processing variants: `numpy_naive` 0.081 ms (max |Δ| vs naive 0.000); `opencv_blob` 0.037 ms (max |Δ| vs naive 0.000); `uint8_resize_lut` 0.040 ms (max |Δ| vs naive 0.000)

**INT8 sensitivity:** simulated all-layer INT8 97.80 vs FP32 97.80. Most sensitive single layers: `features.0.conv` (-0.10), `features.5.conv` (-0.10), `features.1.conv` (+0.00).

<details><summary>Full benchmark matrix</summary>

| Exp | Variant | Backend | Prec | Params | MACs | Size MB | Mem MB | p50 ms | p99 ms | FPS b1 | FPS b8 | top1 ↑ | Δ | Speed-up |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| EXP-001 | baseline / pytorch_fp32 | pytorch | fp32 | 294.52K | 54.67M | 1.15 | 16.8 | 1.506 | 2.645 | 664 | 1,288 | 97.80 | +0.00 | 1.00× |
| EXP-002 | pytorch_bf16 / pytorch_bf16 | pytorch | bf16 | 294.52K | 54.67M | 1.15 | 16.2 | 1.144 | 2.046 | 874 | 1,952 | 97.80 | +0.00 | 1.32× |
| EXP-003 | conv_bn_fusion / pytorch_fused_fp32 | pytorch | fp32 | 294.04K | 53.68M | 1.13 | 16.2 | 1.190 | 1.384 | 841 | 1,754 | 97.80 | +0.00 | 1.27× |
| EXP-004 | torchscript_frozen / torchscript_fp32 | torchscript | fp32 | 294.52K | 54.67M | 1.13 | 21.6 | 1.078 | 1.268 | 928 | 1,841 | 97.80 | +0.00 | 1.40× |
| EXP-005 | onnx_export / ort_fp32 | onnxruntime | fp32 | 294.52K | 54.67M | 1.13 | 14.4 | 0.442 | 0.787 | 2,264 | 2,642 | 97.80 | +0.00 | 3.41× |
| EXP-006 | ort_graph_opt_levels / ort_fp32_opt_all | onnxruntime | fp32 | 294.52K | 54.67M | 1.13 | — | 0.412 | 0.659 | 2,427 | 2,685 | 97.80 | +0.00 | 3.66× |
| EXP-006 | ort_graph_opt_levels / ort_fp32_opt_basic | onnxruntime | fp32 | 294.52K | 54.67M | 1.13 | — | 0.950 | 1.340 | 1,052 | 1,233 | 97.80 | +0.00 | 1.58× |
| EXP-006 | ort_graph_opt_levels / ort_fp32_opt_disabled | onnxruntime | fp32 | 294.52K | 54.67M | 1.13 | — | 0.882 | 1.275 | 1,134 | 1,339 | 97.80 | +0.00 | 1.71× |
| EXP-006 | ort_graph_opt_levels / ort_fp32_opt_extended | onnxruntime | fp32 | 294.52K | 54.67M | 1.13 | — | 0.848 | 1.257 | 1,180 | 1,321 | 97.80 | +0.00 | 1.78× |
| EXP-007 | ort_fp16 / ort_fp16 | onnxruntime | fp16 | 294.52K | 54.67M | 0.57 | 15.1 | 0.425 | 0.738 | 2,354 | 2,628 | 97.80 | +0.00 | 3.54× |
| EXP-008 | openvino_fp32 / openvino_fp32 | openvino | fp32 | 294.52K | 54.67M | 1.15 | 44.7 | 0.555 | 0.793 | 1,803 | 2,635 | 97.80 | +0.00 | 2.72× |
| EXP-009 | openvino_fp16_ir / openvino_fp16ir | openvino | fp32 | 294.52K | 54.67M | 0.59 | 45.2 | 0.527 | 0.819 | 1,898 | 2,656 | 97.80 | +0.00 | 2.86× |
| EXP-010 | ptq_int8_ort_minmax / ort_int8_minmax | onnxruntime | int8 | 294.52K | 54.67M | 0.30 | 10.6 | 0.260 | 0.388 | 3,842 | 4,894 | 97.50 | -0.30 | 5.79× |
| EXP-011 | ptq_int8_ort_entropy / ort_int8_entropy | onnxruntime | int8 | 294.52K | 54.67M | 0.30 | 10.6 | 0.271 | 0.360 | 3,684 | 4,848 | 97.50 | -0.30 | 5.55× |
| EXP-012 | ptq_int8_ort_percentile / ort_int8_percentile | onnxruntime | int8 | 294.52K | 54.67M | 0.30 | 10.6 | 0.276 | 0.493 | 3,624 | 4,842 | 97.80 | +0.00 | 5.46× |
| EXP-013 | ptq_int8_openvino / openvino_int8_nncf | openvino | int8 | 294.52K | 54.67M | 0.37 | 47.6 | 0.260 | 0.411 | 3,847 | 7,692 | 97.60 | -0.20 | 5.79× |
| EXP-014 | qat_int8 / openvino_int8_qat | openvino | int8 | 294.52K | 54.67M | 0.37 | 47.3 | 0.238 | 0.455 | 4,201 | 7,588 | 97.40 | -0.40 | 6.33× |
| EXP-014 | qat_int8 / ort_int8_qat | onnxruntime | int8 | 294.52K | 54.67M | 0.30 | 10.6 | 0.279 | 0.399 | 3,585 | 4,787 | 97.40 | -0.40 | 5.40× |
| EXP-015 | unstructured_prune_50 / ort_fp32 | onnxruntime | fp32 | 294.52K | 54.67M | 1.13 | 14.7 | 0.474 | 0.899 | 2,112 | 2,511 | 97.00 | -0.80 | 3.18× |
| EXP-015 | unstructured_prune_50 / pytorch_fp32 | pytorch | fp32 | 294.52K | 54.67M | 1.15 | 17.2 | 1.862 | 3.088 | 537 | 1,424 | 97.00 | -0.80 | 0.81× |
| EXP-016 | structured_prune_10 / ort_fp32 | onnxruntime | fp32 | 224.66K | 39.44M | 0.86 | 13.3 | 0.487 | 0.732 | 2,054 | 2,737 | 97.80 | +0.00 | 3.09× |
| EXP-016 | structured_prune_10 / pytorch_fp32 | pytorch | fp32 | 224.66K | 39.44M | 0.88 | 16.8 | 1.675 | 3.031 | 597 | 1,439 | 97.80 | +0.00 | 0.90× |
| EXP-017 | structured_prune_30 / ort_fp32 | onnxruntime | fp32 | 136.72K | 22.15M | 0.52 | 12.2 | 0.423 | 0.823 | 2,363 | 3,617 | 96.60 | -1.20 | 3.56× |
| EXP-017 | structured_prune_30 / pytorch_fp32 | pytorch | fp32 | 136.72K | 22.15M | 0.55 | 16.2 | 1.198 | 2.905 | 835 | 1,816 | 96.60 | -1.20 | 1.26× |
| EXP-018 | structured_prune_50 / ort_fp32 | onnxruntime | fp32 | 74.11K | 14.36M | 0.29 | 10.9 | 0.223 | 0.276 | 4,484 | 6,185 | 95.60 | -2.20 | 6.75× |
| EXP-018 | structured_prune_50 / pytorch_fp32 | pytorch | fp32 | 74.11K | 14.36M | 0.31 | 16.0 | 0.970 | 1.335 | 1,031 | 2,865 | 95.60 | -2.20 | 1.55× |
| EXP-019 | structured_prune_70 / ort_fp32 | onnxruntime | fp32 | 21.82K | 4.13M | 0.09 | 10.0 | 0.233 | 0.276 | 4,294 | 9,971 | 77.50 | -20.30 | 6.47× |
| EXP-019 | structured_prune_70 / pytorch_fp32 | pytorch | fp32 | 21.82K | 4.13M | 0.11 | 9.1 | 0.559 | 1.388 | 1,790 | 3,671 | 77.50 | -20.30 | 2.70× |
| EXP-020 | width_0.5_no_kd / ort_fp32 | onnxruntime | fp32 | 74.11K | 14.36M | 0.29 | 10.9 | 0.228 | 0.279 | 4,388 | 6,368 | 96.20 | -1.60 | 6.61× |
| EXP-020 | width_0.5_no_kd / pytorch_fp32 | pytorch | fp32 | 74.11K | 14.36M | 0.31 | 16.0 | 1.199 | 2.507 | 834 | 2,635 | 96.20 | -1.60 | 1.26× |
| EXP-021 | width_0.5_kd / ort_fp32 | onnxruntime | fp32 | 74.11K | 14.36M | 0.29 | 10.9 | 0.262 | 0.373 | 3,817 | 5,838 | 96.80 | -1.00 | 5.75× |
| EXP-021 | width_0.5_kd / pytorch_fp32 | pytorch | fp32 | 74.11K | 14.36M | 0.31 | 16.0 | 0.847 | 0.997 | 1,181 | 3,302 | 96.80 | -1.00 | 1.78× |
| EXP-022 | combined_prune_int8 / prune30_openvino_int8 | openvino | int8 | 136.72K | 22.15M | 0.22 | 49.2 | 0.224 | 0.301 | 4,467 | 9,996 | 96.30 | -1.50 | 6.73× |
| EXP-022 | combined_prune_int8 / prune30_ort_int8 | onnxruntime | int8 | 136.72K | 22.15M | 0.15 | 10.2 | 0.217 | 0.273 | 4,612 | 5,744 | 96.60 | -1.20 | 6.95× |
| EXP-022 | combined_prune_int8 / prune50_openvino_int8 | openvino | int8 | 74.11K | 14.36M | 0.16 | 48.0 | 0.286 | 0.618 | 3,493 | 9,341 | 95.70 | -2.10 | 5.26× |
| EXP-022 | combined_prune_int8 / prune50_ort_int8 | onnxruntime | int8 | 74.11K | 14.36M | 0.09 | 10.1 | 0.223 | 0.317 | 4,478 | 6,287 | 95.70 | -2.10 | 6.74× |
| EXP-027 | structured_prune_50_long_ft / ort_fp32 | onnxruntime | fp32 | 74.11K | 14.36M | 0.29 | 10.5 | 0.408 | 0.803 | 2,453 | 3,710 | 97.60 | -0.20 | 3.69× |
| EXP-027 | structured_prune_70_long_ft / ort_fp32 | onnxruntime | fp32 | 21.82K | 4.13M | 0.09 | 9.7 | 0.190 | 0.283 | 5,253 | 9,580 | 93.80 | -4.00 | 7.91× |
| EXP-027 | structured_prune_50_long_ft / pytorch_fp32 | pytorch | fp32 | 74.11K | 14.36M | 0.31 | 15.8 | 0.945 | 1.955 | 1,058 | 2,117 | 97.60 | -0.20 | 1.59× |
| EXP-027 | structured_prune_70_long_ft / pytorch_fp32 | pytorch | fp32 | 21.82K | 4.13M | 0.11 | 8.7 | 0.609 | 1.518 | 1,642 | 3,368 | 93.80 | -4.00 | 2.47× |

</details>

## Semantic segmentation (UNet-small) — `seg_unet`

**Pruning** (mIoU; latency p50 ms)

| Experiment | Params | MACs | Sparsity | Size gz MB | before FT | after FT | PyTorch ms | ORT ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline | 488.07K | 169.15M | 0% | 1.74 | — | 98.15 | 3.515 | 1.399 |
| Unstructured 50% | 488.07K | 169.15M | 50% | 1.06 | 97.06 | 98.20 | 3.886 | 1.524 |
| Structured 10% | 371.40K | 121.22M | 0% | 1.33 | 82.50 | 97.80 | 4.169 | 1.906 |
| Structured 30% | 224.10K | 66.77M | 0% | 0.81 | 17.65 | 96.21 | 2.765 | 1.376 |
| Structured 50% | 122.50K | 43.29M | 0% | 0.45 | 8.68 | 95.93 | 3.277 | 0.854 |
| Structured 70% | 34.48K | 11.66M | 0% | 0.13 | 21.55 | 33.33 | 2.235 | 0.892 |
| Structured 50%, full-length FT | 122.50K | 43.29M | 0% | 0.45 | 8.68 | 97.95 | 3.464 | 1.129 |
| Structured 70%, full-length FT | 34.48K | 11.66M | 0% | 0.14 | 21.55 | 37.16 | 1.793 | 0.687 |

**Quantization** (FP32 ORT = 98.15 mIoU, 1.399 ms)

| Method | Backend | mIoU | Δ vs FP32 | p50 ms | FPS b8 | Size MB | cos vs FP32 |
|---|---|---:|---:|---:|---:|---:|---:|
| FP16 (ORT CPU) | onnxruntime | 98.15 | -0.00 | 1.747 | 660 | 0.94 | 1.00000 |
| FP16-compressed IR (OpenVINO) | openvino | 98.15 | -0.00 | 1.658 | 793 | 0.99 | 1.00000 |
| PTQ INT8 MinMax | onnxruntime | 98.14 | -0.02 | 0.980 | 1,230 | 0.50 | 0.99992 |
| PTQ INT8 Entropy | onnxruntime | 98.14 | -0.02 | 0.873 | 1,314 | 0.50 | 0.99992 |
| PTQ INT8 Percentile 99.99 | onnxruntime | 98.13 | -0.02 | 0.865 | 1,304 | 0.50 | 0.99982 |
| PTQ INT8 NNCF | openvino | 98.13 | -0.02 | 0.735 | 2,906 | 0.62 | 0.99989 |
| QAT → INT8 | onnxruntime | 98.39 | +0.24 | 0.812 | 1,234 | 0.50 | 0.99941 |
| QAT → INT8 NNCF | openvino | 98.38 | +0.23 | 0.560 | 3,664 | 0.62 | 0.99947 |

Fake-quant (simulated INT8) mIoU in PyTorch: before QAT 98.15 → after QAT 98.39.

**Architecture + distillation** (0.5× width student)

| Model | Params | MACs | mIoU | PyTorch ms | ORT ms |
|---|---:|---:|---:|---:|---:|
| Teacher (1.0×) | 488.07K | 169.15M | 98.15 | 3.515 | 1.399 |
| Student, labels only | 122.50K | 43.29M | 97.56 | 3.138 | 1.297 |
| Student + KD | 122.50K | 43.29M | 97.32 | 2.835 | 1.157 |

**Graph optimization**

| Graph | Nodes | Op histogram |
|---|---:|---|
| raw_no_folding | 58 | Conv×15, BatchNormalization×14, Relu×14, Constant×6, Concat×6, Resize×3 |
| exported | 38 | Conv×15, Relu×14, Constant×3, Resize×3, Concat×3 |
| onnxslim | 35 | Conv×15, Relu×14, Resize×3, Concat×3 |
| ort_extended_fused | 21 | FusedConv×14, Resize×3, Concat×3, Conv×1 |

| ORT graph optimization level | p50 ms | FPS b8 |
|---|---:|---:|
| disabled | 3.127 | 392 |
| basic | 3.077 | 356 |
| extended | 2.813 | 348 |
| all | 1.505 | 754 |

**End-to-end (640×480 camera frame → result)**

| Pipeline | Capture | Preprocess | Inference | Postprocess | Total ms | FPS |
|---|---:|---:|---:|---:|---:|---:|
| naive: numpy pre + PyTorch eager FP32 | 0.190 | 0.164 | 5.649 | 0.093 | 6.113 | 164 |
| opencv blob + ORT FP32 | 0.141 | 0.055 | 1.655 | 0.069 | 1.950 | 513 |
| uint8 resize+LUT + OpenVINO FP32 | 0.137 | 0.068 | 2.223 | 0.057 | 2.495 | 401 |
| opencv blob + OpenVINO INT8 | 0.140 | 0.063 | 0.998 | 0.059 | 1.279 | 782 |

Pre-processing variants: `numpy_naive` 0.085 ms (max |Δ| vs naive 0.000); `opencv_blob` 0.036 ms (max |Δ| vs naive 0.000); `uint8_resize_lut` 0.040 ms (max |Δ| vs naive 0.000)

**INT8 sensitivity:** simulated all-layer INT8 98.15 vs FP32 98.15. Most sensitive single layers: `d1.conv2.conv` (-0.01), `e1.0.conv` (-0.01), `e2.1.conv` (-0.00).

<details><summary>Full benchmark matrix</summary>

| Exp | Variant | Backend | Prec | Params | MACs | Size MB | Mem MB | p50 ms | p99 ms | FPS b1 | FPS b8 | mIoU ↑ | Δ | Speed-up |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| EXP-001 | baseline / pytorch_fp32 | pytorch | fp32 | 488.07K | 169.15M | 1.91 | 19.4 | 3.515 | 4.425 | 285 | 499 | 98.15 | +0.00 | 1.00× |
| EXP-002 | pytorch_bf16 / pytorch_bf16 | pytorch | bf16 | 488.07K | 169.15M | 1.91 | 18.0 | 3.508 | 5.760 | 285 | 929 | 98.14 | -0.01 | 1.00× |
| EXP-003 | conv_bn_fusion / pytorch_fused_fp32 | pytorch | fp32 | 487.37K | 167.25M | 1.88 | 18.9 | 4.018 | 6.341 | 249 | 467 | 98.15 | +0.00 | 0.87× |
| EXP-004 | torchscript_frozen / torchscript_fp32 | torchscript | fp32 | 488.07K | 169.15M | 1.87 | 24.0 | 2.963 | 4.295 | 337 | 508 | 98.15 | +0.00 | 1.19× |
| EXP-005 | onnx_export / ort_fp32 | onnxruntime | fp32 | 488.07K | 169.15M | 1.87 | 16.8 | 1.399 | 3.367 | 715 | 750 | 98.15 | +0.00 | 2.51× |
| EXP-006 | ort_graph_opt_levels / ort_fp32_opt_all | onnxruntime | fp32 | 488.07K | 169.15M | 1.87 | — | 1.505 | 2.301 | 664 | 754 | 98.15 | +0.00 | 2.34× |
| EXP-006 | ort_graph_opt_levels / ort_fp32_opt_basic | onnxruntime | fp32 | 488.07K | 169.15M | 1.87 | — | 3.077 | 4.356 | 325 | 356 | 98.15 | +0.00 | 1.14× |
| EXP-006 | ort_graph_opt_levels / ort_fp32_opt_disabled | onnxruntime | fp32 | 488.07K | 169.15M | 1.87 | — | 3.127 | 3.869 | 320 | 392 | 98.15 | +0.00 | 1.12× |
| EXP-006 | ort_graph_opt_levels / ort_fp32_opt_extended | onnxruntime | fp32 | 488.07K | 169.15M | 1.87 | — | 2.813 | 3.988 | 356 | 348 | 98.15 | +0.00 | 1.25× |
| EXP-007 | ort_fp16 / ort_fp16 | onnxruntime | fp16 | 488.07K | 169.15M | 0.94 | 17.9 | 1.747 | 2.158 | 572 | 660 | 98.15 | -0.00 | 2.01× |
| EXP-008 | openvino_fp32 / openvino_fp32 | openvino | fp32 | 488.07K | 169.15M | 1.90 | 44.2 | 1.678 | 2.329 | 596 | 723 | 98.15 | +0.00 | 2.09× |
| EXP-009 | openvino_fp16_ir / openvino_fp16ir | openvino | fp32 | 488.07K | 169.15M | 0.99 | 45.6 | 1.658 | 3.039 | 603 | 793 | 98.15 | -0.00 | 2.12× |
| EXP-010 | ptq_int8_ort_minmax / ort_int8_minmax | onnxruntime | int8 | 488.07K | 169.15M | 0.50 | 11.7 | 0.980 | 1.941 | 1,020 | 1,230 | 98.14 | -0.02 | 3.59× |
| EXP-011 | ptq_int8_ort_entropy / ort_int8_entropy | onnxruntime | int8 | 488.07K | 169.15M | 0.50 | 11.7 | 0.873 | 1.396 | 1,146 | 1,314 | 98.14 | -0.02 | 4.03× |
| EXP-012 | ptq_int8_ort_percentile / ort_int8_percentile | onnxruntime | int8 | 488.07K | 169.15M | 0.50 | 11.7 | 0.865 | 1.265 | 1,156 | 1,304 | 98.13 | -0.02 | 4.06× |
| EXP-013 | ptq_int8_openvino / openvino_int8_nncf | openvino | int8 | 488.07K | 169.15M | 0.62 | 48.5 | 0.735 | 1.294 | 1,360 | 2,906 | 98.13 | -0.02 | 4.78× |
| EXP-014 | qat_int8 / openvino_int8_qat | openvino | int8 | 488.07K | 169.15M | 0.62 | 49.7 | 0.560 | 0.763 | 1,787 | 3,664 | 98.38 | +0.23 | 6.28× |
| EXP-014 | qat_int8 / ort_int8_qat | onnxruntime | int8 | 488.07K | 169.15M | 0.50 | 11.7 | 0.812 | 1.373 | 1,231 | 1,234 | 98.39 | +0.24 | 4.33× |
| EXP-015 | unstructured_prune_50 / ort_fp32 | onnxruntime | fp32 | 488.07K | 169.15M | 1.87 | 16.8 | 1.524 | 1.701 | 656 | 754 | 98.20 | +0.05 | 2.31× |
| EXP-015 | unstructured_prune_50 / pytorch_fp32 | pytorch | fp32 | 488.07K | 169.15M | 1.91 | 19.4 | 3.886 | 4.917 | 257 | 415 | 98.20 | +0.05 | 0.90× |
| EXP-016 | structured_prune_10 / ort_fp32 | onnxruntime | fp32 | 371.40K | 121.22M | 1.42 | 16.0 | 1.906 | 3.790 | 525 | 702 | 97.80 | -0.35 | 1.84× |
| EXP-016 | structured_prune_10 / pytorch_fp32 | pytorch | fp32 | 371.40K | 121.22M | 1.46 | 19.0 | 4.169 | 7.427 | 240 | 429 | 97.80 | -0.35 | 0.84× |
| EXP-017 | structured_prune_30 / ort_fp32 | onnxruntime | fp32 | 224.10K | 66.77M | 0.86 | 14.1 | 1.376 | 1.643 | 727 | 998 | 96.21 | -1.94 | 2.55× |
| EXP-017 | structured_prune_30 / pytorch_fp32 | pytorch | fp32 | 224.10K | 66.77M | 0.90 | 17.6 | 2.765 | 3.022 | 362 | 676 | 96.21 | -1.94 | 1.27× |
| EXP-018 | structured_prune_50 / ort_fp32 | onnxruntime | fp32 | 122.50K | 43.29M | 0.47 | 12.1 | 0.854 | 1.149 | 1,171 | 1,528 | 95.93 | -2.22 | 4.12× |
| EXP-018 | structured_prune_50 / pytorch_fp32 | pytorch | fp32 | 122.50K | 43.29M | 0.51 | 17.2 | 3.277 | 4.493 | 305 | 732 | 95.93 | -2.22 | 1.07× |
| EXP-019 | structured_prune_70 / ort_fp32 | onnxruntime | fp32 | 34.48K | 11.66M | 0.14 | 10.7 | 0.892 | 1.126 | 1,121 | 1,387 | 33.33 | -64.83 | 3.94× |
| EXP-019 | structured_prune_70 / pytorch_fp32 | pytorch | fp32 | 34.48K | 11.66M | 0.17 | 14.9 | 2.235 | 3.742 | 447 | 798 | 33.33 | -64.83 | 1.57× |
| EXP-020 | width_0.5_no_kd / ort_fp32 | onnxruntime | fp32 | 122.50K | 43.29M | 0.47 | 12.1 | 1.297 | 2.431 | 771 | 1,170 | 97.56 | -0.59 | 2.71× |
| EXP-020 | width_0.5_no_kd / pytorch_fp32 | pytorch | fp32 | 122.50K | 43.29M | 0.51 | 17.2 | 3.138 | 5.084 | 319 | 810 | 97.56 | -0.59 | 1.12× |
| EXP-021 | width_0.5_kd / ort_fp32 | onnxruntime | fp32 | 122.50K | 43.29M | 0.47 | 12.1 | 1.157 | 2.051 | 864 | 1,068 | 97.32 | -0.83 | 3.04× |
| EXP-021 | width_0.5_kd / pytorch_fp32 | pytorch | fp32 | 122.50K | 43.29M | 0.51 | 17.3 | 2.835 | 5.033 | 353 | 740 | 97.32 | -0.83 | 1.24× |
| EXP-022 | combined_prune_int8 / prune30_openvino_int8 | openvino | int8 | 224.10K | 66.77M | 0.36 | 50.9 | 0.614 | 0.809 | 1,628 | 3,928 | 96.20 | -1.95 | 5.72× |
| EXP-022 | combined_prune_int8 / prune30_ort_int8 | onnxruntime | int8 | 224.10K | 66.77M | 0.25 | 11.7 | 0.973 | 2.437 | 1,028 | 1,527 | 96.22 | -1.93 | 3.61× |
| EXP-022 | combined_prune_int8 / prune50_openvino_int8 | openvino | int8 | 122.50K | 43.29M | 0.27 | 48.3 | 0.526 | 1.062 | 1,903 | 4,301 | 95.96 | -2.20 | 6.69× |
| EXP-022 | combined_prune_int8 / prune50_ort_int8 | onnxruntime | int8 | 122.50K | 43.29M | 0.15 | 11.4 | 0.712 | 1.132 | 1,405 | 1,773 | 96.02 | -2.13 | 4.94× |
| EXP-027 | structured_prune_50_long_ft / ort_fp32 | onnxruntime | fp32 | 122.50K | 43.29M | 0.47 | 11.8 | 1.129 | 2.450 | 886 | 934 | 97.95 | -0.21 | 3.11× |
| EXP-027 | structured_prune_70_long_ft / ort_fp32 | onnxruntime | fp32 | 34.48K | 11.66M | 0.14 | 10.5 | 0.687 | 1.072 | 1,455 | 2,573 | 37.16 | -61.00 | 5.11× |
| EXP-027 | structured_prune_50_long_ft / pytorch_fp32 | pytorch | fp32 | 122.50K | 43.29M | 0.51 | 17.1 | 3.464 | 6.633 | 289 | 656 | 97.95 | -0.21 | 1.01× |
| EXP-027 | structured_prune_70_long_ft / pytorch_fp32 | pytorch | fp32 | 34.48K | 11.66M | 0.17 | 14.9 | 1.793 | 3.474 | 558 | 1,312 | 37.16 | -61.00 | 1.96× |

</details>

## Object detection (CenterNet-small) — `det_centernet`

**Pruning** (mAP50_95; latency p50 ms)

| Experiment | Params | MACs | Sparsity | Size gz MB | before FT | after FT | PyTorch ms | ORT ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline | 476.89K | 92.47M | 0% | 1.70 | — | 88.70 | 2.104 | 0.651 |
| Unstructured 50% | 476.89K | 92.47M | 50% | 1.04 | 70.37 | 87.78 | 2.628 | 0.693 |
| Structured 10% | 364.80K | 70.34M | 0% | 1.30 | 75.01 | 87.97 | 2.340 | 0.773 |
| Structured 30% | 223.51K | 42.18M | 0% | 0.80 | 4.19 | 86.14 | 1.410 | 0.562 |
| Structured 50% | 119.79K | 23.82M | 0% | 0.44 | 0.00 | 82.95 | 1.412 | 0.306 |
| Structured 70% | 33.85K | 6.65M | 0% | 0.13 | 0.00 | 68.36 | 0.628 | 0.234 |
| Structured 50%, full-length FT | 119.79K | 23.82M | 0% | 0.44 | 0.00 | 87.93 | 1.235 | 0.316 |
| Structured 70%, full-length FT | 33.85K | 6.65M | 0% | 0.13 | 0.00 | 81.75 | 0.722 | 0.214 |

**Quantization** (FP32 ORT = 88.70 mAP50_95, 0.651 ms)

| Method | Backend | mAP50_95 | Δ vs FP32 | p50 ms | FPS b8 | Size MB | cos vs FP32 |
|---|---|---:|---:|---:|---:|---:|---:|
| FP16 (ORT CPU) | onnxruntime | 88.68 | -0.02 | 0.749 | 1,668 | 0.92 | 1.00000 |
| FP16-compressed IR (OpenVINO) | openvino | 88.68 | -0.02 | 1.413 | 1,492 | 0.95 | 1.00000 |
| PTQ INT8 MinMax | onnxruntime | 88.09 | -0.61 | 0.415 | 3,333 | 0.49 | 0.99945 |
| PTQ INT8 Entropy | onnxruntime | 88.09 | -0.61 | 0.349 | 3,727 | 0.49 | 0.99945 |
| PTQ INT8 Percentile 99.99 | onnxruntime | 87.13 | -1.57 | 0.349 | 3,637 | 0.49 | 0.99942 |
| PTQ INT8 NNCF | openvino | 88.60 | -0.10 | 0.333 | 8,062 | 0.57 | 0.99962 |
| QAT → INT8 | onnxruntime | 87.28 | -1.42 | 0.409 | 3,279 | 0.49 | 0.99217 |
| QAT → INT8 NNCF | openvino | 88.00 | -0.70 | 0.358 | 8,219 | 0.57 | 0.99397 |

Fake-quant (simulated INT8) mAP50_95 in PyTorch: before QAT 88.71 → after QAT 88.03.

**Architecture + distillation** (0.5× width student)

| Model | Params | MACs | mAP50_95 | PyTorch ms | ORT ms |
|---|---:|---:|---:|---:|---:|
| Teacher (1.0×) | 476.89K | 92.47M | 88.70 | 2.104 | 0.651 |
| Student, labels only | 119.79K | 23.82M | 86.82 | 1.466 | 0.283 |
| Student + KD | 119.79K | 23.82M | 86.94 | 1.594 | 0.297 |

**Graph optimization**

| Graph | Nodes | Op histogram |
|---|---:|---|
| raw_no_folding | 60 | Constant×14, Conv×11, BatchNormalization×10, Relu×10, Unsqueeze×8, Concat×3, Slice×2, Resize×1, Sigmoid×1 |
| exported | 36 | Conv×11, Relu×10, Constant×9, Concat×2, Slice×2, Resize×1, Sigmoid×1 |
| onnxslim | 27 | Conv×11, Relu×10, Concat×2, Slice×2, Resize×1, Sigmoid×1 |
| ort_extended_fused | 16 | FusedConv×10, Concat×2, Resize×1, Conv×1, Split×1, Sigmoid×1 |

| ORT graph optimization level | p50 ms | FPS b8 |
|---|---:|---:|
| disabled | 1.402 | 883 |
| basic | 1.376 | 888 |
| extended | 1.254 | 919 |
| all | 0.704 | 1,740 |

**End-to-end (640×480 camera frame → result)**

| Pipeline | Capture | Preprocess | Inference | Postprocess | Total ms | FPS |
|---|---:|---:|---:|---:|---:|---:|
| naive: numpy pre + PyTorch eager FP32 | 0.143 | 0.079 | 2.410 | 0.128 | 2.778 | 360 |
| opencv blob + ORT FP32 | 0.117 | 0.038 | 0.741 | 0.105 | 1.018 | 982 |
| uint8 resize+LUT + OpenVINO FP32 | 0.112 | 0.046 | 0.963 | 0.099 | 1.239 | 807 |
| opencv blob + OpenVINO INT8 | 0.140 | 0.047 | 0.575 | 0.114 | 0.893 | 1119 |

Pre-processing variants: `numpy_naive` 0.065 ms (max |Δ| vs naive 0.000); `opencv_blob` 0.029 ms (max |Δ| vs naive 0.000); `uint8_resize_lut` 0.034 ms (max |Δ| vs naive 0.000)

**INT8 sensitivity:** simulated all-layer INT8 88.71 vs FP32 88.70. Most sensitive single layers: `head.0.conv` (-0.10), `head.1` (-0.08), `s1.1.conv` (-0.06).

<details><summary>Full benchmark matrix</summary>

| Exp | Variant | Backend | Prec | Params | MACs | Size MB | Mem MB | p50 ms | p99 ms | FPS b1 | FPS b8 | mAP50_95 ↑ | Δ | Speed-up |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| EXP-001 | baseline / pytorch_fp32 | pytorch | fp32 | 476.89K | 92.47M | 1.85 | 17.9 | 2.104 | 2.698 | 475 | 866 | 88.70 | +0.00 | 1.00× |
| EXP-002 | pytorch_bf16 / pytorch_bf16 | pytorch | bf16 | 476.89K | 92.47M | 1.85 | 16.7 | 2.009 | 3.120 | 498 | 1,433 | 88.58 | -0.12 | 1.05× |
| EXP-003 | conv_bn_fusion / pytorch_fused_fp32 | pytorch | fp32 | 476.23K | 91.55M | 1.83 | 17.2 | 2.263 | 3.134 | 442 | 953 | 88.70 | +0.00 | 0.93× |
| EXP-004 | torchscript_frozen / torchscript_fp32 | torchscript | fp32 | 476.89K | 92.47M | 1.83 | 22.7 | 1.555 | 1.805 | 643 | 1,218 | 88.70 | +0.00 | 1.35× |
| EXP-005 | onnx_export / ort_fp32 | onnxruntime | fp32 | 476.89K | 92.47M | 1.82 | 15.5 | 0.651 | 0.770 | 1,535 | 1,773 | 88.70 | +0.00 | 3.23× |
| EXP-006 | ort_graph_opt_levels / ort_fp32_opt_all | onnxruntime | fp32 | 476.89K | 92.47M | 1.82 | — | 0.704 | 0.915 | 1,421 | 1,740 | 88.70 | +0.00 | 2.99× |
| EXP-006 | ort_graph_opt_levels / ort_fp32_opt_basic | onnxruntime | fp32 | 476.89K | 92.47M | 1.82 | — | 1.376 | 1.600 | 727 | 888 | 88.70 | +0.00 | 1.53× |
| EXP-006 | ort_graph_opt_levels / ort_fp32_opt_disabled | onnxruntime | fp32 | 476.89K | 92.47M | 1.82 | — | 1.402 | 1.625 | 713 | 883 | 88.70 | +0.00 | 1.50× |
| EXP-006 | ort_graph_opt_levels / ort_fp32_opt_extended | onnxruntime | fp32 | 476.89K | 92.47M | 1.82 | — | 1.254 | 1.580 | 798 | 919 | 88.70 | +0.00 | 1.68× |
| EXP-007 | ort_fp16 / ort_fp16 | onnxruntime | fp16 | 476.89K | 92.47M | 0.92 | 16.3 | 0.749 | 0.972 | 1,336 | 1,668 | 88.68 | -0.02 | 2.81× |
| EXP-008 | openvino_fp32 / openvino_fp32 | openvino | fp32 | 476.89K | 92.47M | 1.85 | 47.2 | 1.119 | 1.576 | 894 | 1,257 | 88.70 | +0.00 | 1.88× |
| EXP-009 | openvino_fp16_ir / openvino_fp16ir | openvino | fp32 | 476.89K | 92.47M | 0.95 | 43.9 | 1.413 | 4.329 | 708 | 1,492 | 88.68 | -0.02 | 1.49× |
| EXP-010 | ptq_int8_ort_minmax / ort_int8_minmax | onnxruntime | int8 | 476.89K | 92.47M | 0.49 | 11.1 | 0.415 | 0.580 | 2,408 | 3,333 | 88.09 | -0.61 | 5.07× |
| EXP-011 | ptq_int8_ort_entropy / ort_int8_entropy | onnxruntime | int8 | 476.89K | 92.47M | 0.49 | 11.1 | 0.349 | 0.453 | 2,863 | 3,727 | 88.09 | -0.61 | 6.02× |
| EXP-012 | ptq_int8_ort_percentile / ort_int8_percentile | onnxruntime | int8 | 476.89K | 92.47M | 0.49 | 11.1 | 0.349 | 0.477 | 2,869 | 3,637 | 87.13 | -1.57 | 6.04× |
| EXP-013 | ptq_int8_openvino / openvino_int8_nncf | openvino | int8 | 476.89K | 92.47M | 0.57 | 46.0 | 0.333 | 0.540 | 2,999 | 8,062 | 88.60 | -0.10 | 6.31× |
| EXP-014 | qat_int8 / openvino_int8_qat | openvino | int8 | 476.89K | 92.47M | 0.57 | 47.8 | 0.358 | 0.976 | 2,791 | 8,219 | 88.00 | -0.70 | 5.87× |
| EXP-014 | qat_int8 / ort_int8_qat | onnxruntime | int8 | 476.89K | 92.47M | 0.49 | 11.1 | 0.409 | 0.631 | 2,446 | 3,279 | 87.28 | -1.42 | 5.15× |
| EXP-015 | unstructured_prune_50 / ort_fp32 | onnxruntime | fp32 | 476.89K | 92.47M | 1.82 | 15.9 | 0.693 | 1.051 | 1,443 | 1,759 | 87.78 | -0.92 | 3.04× |
| EXP-015 | unstructured_prune_50 / pytorch_fp32 | pytorch | fp32 | 476.89K | 92.47M | 1.85 | 17.9 | 2.628 | 4.530 | 381 | 1,080 | 87.78 | -0.92 | 0.80× |
| EXP-016 | structured_prune_10 / ort_fp32 | onnxruntime | fp32 | 364.80K | 70.34M | 1.39 | 14.3 | 0.773 | 1.080 | 1,294 | 1,681 | 87.97 | -0.73 | 2.72× |
| EXP-016 | structured_prune_10 / pytorch_fp32 | pytorch | fp32 | 364.80K | 70.34M | 1.42 | 17.5 | 2.340 | 3.310 | 427 | 867 | 87.97 | -0.73 | 0.90× |
| EXP-017 | structured_prune_30 / ort_fp32 | onnxruntime | fp32 | 223.51K | 42.18M | 0.86 | 13.1 | 0.562 | 1.042 | 1,779 | 2,347 | 86.14 | -2.56 | 3.74× |
| EXP-017 | structured_prune_30 / pytorch_fp32 | pytorch | fp32 | 223.51K | 42.18M | 0.88 | 16.2 | 1.410 | 1.635 | 709 | 1,463 | 86.14 | -2.56 | 1.49× |
| EXP-018 | structured_prune_50 / ort_fp32 | onnxruntime | fp32 | 119.79K | 23.82M | 0.46 | 11.1 | 0.306 | 0.530 | 3,268 | 4,618 | 82.95 | -5.75 | 6.87× |
| EXP-018 | structured_prune_50 / pytorch_fp32 | pytorch | fp32 | 119.79K | 23.82M | 0.49 | 16.2 | 1.412 | 2.389 | 708 | 2,269 | 82.95 | -5.75 | 1.49× |
| EXP-019 | structured_prune_70 / ort_fp32 | onnxruntime | fp32 | 33.85K | 6.65M | 0.13 | 10.1 | 0.234 | 0.349 | 4,278 | 7,642 | 68.36 | -20.34 | 9.00× |
| EXP-019 | structured_prune_70 / pytorch_fp32 | pytorch | fp32 | 33.85K | 6.65M | 0.16 | 8.9 | 0.628 | 0.907 | 1,593 | 3,849 | 68.36 | -20.34 | 3.35× |
| EXP-020 | width_0.5_no_kd / ort_fp32 | onnxruntime | fp32 | 119.79K | 23.82M | 0.46 | 11.2 | 0.283 | 0.432 | 3,535 | 4,610 | 86.82 | -1.88 | 7.44× |
| EXP-020 | width_0.5_no_kd / pytorch_fp32 | pytorch | fp32 | 119.79K | 23.82M | 0.49 | 16.0 | 1.466 | 2.723 | 682 | 2,098 | 86.82 | -1.88 | 1.43× |
| EXP-021 | width_0.5_kd / ort_fp32 | onnxruntime | fp32 | 119.79K | 23.82M | 0.46 | 11.2 | 0.297 | 0.395 | 3,362 | 4,611 | 86.94 | -1.76 | 7.07× |
| EXP-021 | width_0.5_kd / pytorch_fp32 | pytorch | fp32 | 119.79K | 23.82M | 0.49 | 16.0 | 1.594 | 3.369 | 627 | 2,330 | 86.94 | -1.76 | 1.32× |
| EXP-022 | combined_prune_int8 / prune30_openvino_int8 | openvino | int8 | 223.51K | 42.18M | 0.33 | 48.8 | 0.334 | 0.572 | 2,990 | 6,731 | 85.87 | -2.83 | 6.29× |
| EXP-022 | combined_prune_int8 / prune30_ort_int8 | onnxruntime | int8 | 223.51K | 42.18M | 0.24 | 10.4 | 0.267 | 0.353 | 3,746 | 5,060 | 85.45 | -3.25 | 7.88× |
| EXP-022 | combined_prune_int8 / prune50_openvino_int8 | openvino | int8 | 119.79K | 23.82M | 0.23 | 47.4 | 0.329 | 0.640 | 3,040 | 8,542 | 82.86 | -5.83 | 6.40× |
| EXP-022 | combined_prune_int8 / prune50_ort_int8 | onnxruntime | int8 | 119.79K | 23.82M | 0.14 | 10.1 | 0.249 | 0.418 | 4,015 | 6,132 | 82.34 | -6.36 | 8.45× |
| EXP-027 | structured_prune_50_long_ft / ort_fp32 | onnxruntime | fp32 | 119.79K | 23.82M | 0.46 | 11.0 | 0.316 | 0.439 | 3,160 | 4,656 | 87.93 | -0.77 | 6.65× |
| EXP-027 | structured_prune_70_long_ft / ort_fp32 | onnxruntime | fp32 | 33.85K | 6.65M | 0.13 | 10.0 | 0.214 | 0.286 | 4,678 | 6,546 | 81.75 | -6.95 | 9.84× |
| EXP-027 | structured_prune_50_long_ft / pytorch_fp32 | pytorch | fp32 | 119.79K | 23.82M | 0.49 | 16.0 | 1.235 | 1.783 | 809 | 2,566 | 87.93 | -0.77 | 1.70× |
| EXP-027 | structured_prune_70_long_ft / pytorch_fp32 | pytorch | fp32 | 33.85K | 6.65M | 0.16 | 8.9 | 0.722 | 1.212 | 1,385 | 3,151 | 81.75 | -6.95 | 2.91× |

</details>

## Facial alignment (FAN hourglass) — `fan_kp`

**Pruning** (NME; latency p50 ms)

| Experiment | Params | MACs | Sparsity | Size gz MB | before FT | after FT | PyTorch ms | ORT ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline | 467.25K | 111.44M | 0% | 1.66 | — | 3.15 | 2.297 | 0.873 |
| Unstructured 50% | 467.25K | 111.44M | 50% | 1.01 | 4.48 | 3.13 | 2.553 | 0.817 |
| Structured 10% | 357.38K | 84.87M | 0% | 1.27 | 21.56 | 3.22 | 2.928 | 1.018 |
| Structured 30% | 217.31K | 49.57M | 0% | 0.78 | 98.31 | 9.57 | 1.794 | 0.726 |
| Structured 50% | 117.28K | 28.59M | 0% | 0.42 | 102.19 | 7.78 | 1.683 | 0.397 |
| Structured 70% | 33.17K | 7.86M | 0% | 0.13 | 188.71 | 79.00 | 1.352 | 0.340 |
| Structured 50%, full-length FT | 117.28K | 28.59M | 0% | 0.42 | 102.19 | 3.87 | 1.644 | 0.400 |
| Structured 70%, full-length FT | 33.17K | 7.86M | 0% | 0.13 | 188.71 | 14.51 | 0.943 | 0.338 |

**Quantization** (FP32 ORT = 3.15 NME, 0.873 ms)

| Method | Backend | NME | Δ vs FP32 | p50 ms | FPS b8 | Size MB | cos vs FP32 |
|---|---|---:|---:|---:|---:|---:|---:|
| FP16 (ORT CPU) | onnxruntime | 3.15 | +0.00 | 1.085 | 1,161 | 0.90 | 1.00000 |
| FP16-compressed IR (OpenVINO) | openvino | 3.15 | +0.00 | 1.110 | 1,267 | 0.93 | 1.00000 |
| PTQ INT8 MinMax | onnxruntime | 3.15 | -0.00 | 0.535 | 2,625 | 0.47 | 0.99019 |
| PTQ INT8 Entropy | onnxruntime | 3.15 | -0.00 | 0.532 | 2,610 | 0.47 | 0.99019 |
| PTQ INT8 Percentile 99.99 | onnxruntime | 3.15 | +0.00 | 0.498 | 2,068 | 0.47 | 0.99339 |
| PTQ INT8 NNCF | openvino | 3.15 | +0.00 | 0.341 | 5,681 | 0.56 | 0.99478 |
| QAT → INT8 | onnxruntime | 3.14 | -0.01 | 0.495 | 2,608 | 0.47 | 0.98905 |
| QAT → INT8 NNCF | openvino | 3.14 | -0.01 | 0.388 | 6,517 | 0.56 | 0.99143 |

Fake-quant (simulated INT8) NME in PyTorch: before QAT 3.15 → after QAT 3.14.

**Architecture + distillation** (0.5× width student)

| Model | Params | MACs | NME | PyTorch ms | ORT ms |
|---|---:|---:|---:|---:|---:|
| Teacher (1.0×) | 467.25K | 111.44M | 3.15 | 2.297 | 0.873 |
| Student, labels only | 117.28K | 28.59M | 4.58 | 1.323 | 0.351 |
| Student + KD | 117.28K | 28.59M | 4.62 | 1.918 | 0.536 |

**Graph optimization**

| Graph | Nodes | Op histogram |
|---|---:|---|
| raw_no_folding | 41 | Conv×11, BatchNormalization×10, Relu×10, Constant×4, Concat×4, Resize×2 |
| exported | 27 | Conv×11, Relu×10, Constant×2, Resize×2, Concat×2 |
| onnxslim | 25 | Conv×11, Relu×10, Resize×2, Concat×2 |
| ort_extended_fused | 15 | FusedConv×10, Resize×2, Concat×2, Conv×1 |

| ORT graph optimization level | p50 ms | FPS b8 |
|---|---:|---:|
| disabled | 1.647 | 684 |
| basic | 1.635 | 679 |
| extended | 1.818 | 657 |
| all | 0.968 | 1,383 |

**End-to-end (640×480 camera frame → result)**

| Pipeline | Capture | Preprocess | Inference | Postprocess | Total ms | FPS |
|---|---:|---:|---:|---:|---:|---:|
| naive: numpy pre + PyTorch eager FP32 | 0.181 | 0.123 | 3.696 | 0.202 | 4.256 | 235 |
| opencv blob + ORT FP32 | 0.138 | 0.052 | 1.066 | 0.154 | 1.427 | 701 |
| uint8 resize+LUT + OpenVINO FP32 | 0.126 | 0.049 | 1.332 | 0.107 | 1.610 | 621 |
| opencv blob + OpenVINO INT8 | 0.100 | 0.033 | 0.537 | 0.083 | 0.768 | 1301 |

Pre-processing variants: `numpy_naive` 0.072 ms (max |Δ| vs naive 0.000); `opencv_blob` 0.031 ms (max |Δ| vs naive 0.000); `uint8_resize_lut` 0.041 ms (max |Δ| vs naive 0.000)

**INT8 sensitivity:** simulated all-layer INT8 3.15 vs FP32 3.15. Most sensitive single layers: `head` (+0.03), `d1.conv1.conv` (+0.00), `stem.1.conv` (+0.00).

<details><summary>Full benchmark matrix</summary>

| Exp | Variant | Backend | Prec | Params | MACs | Size MB | Mem MB | p50 ms | p99 ms | FPS b1 | FPS b8 | NME ↓ | Δ | Speed-up |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| EXP-001 | baseline / pytorch_fp32 | pytorch | fp32 | 467.25K | 111.44M | 1.82 | 17.6 | 2.297 | 2.526 | 435 | 890 | 3.15 | +0.00 | 1.00× |
| EXP-002 | pytorch_bf16 / pytorch_bf16 | pytorch | bf16 | 467.25K | 111.44M | 1.82 | 16.5 | 2.292 | 3.091 | 436 | 1,300 | 3.15 | -0.00 | 1.00× |
| EXP-003 | conv_bn_fusion / pytorch_fused_fp32 | pytorch | fp32 | 466.63K | 110.46M | 1.80 | 17.0 | 2.977 | 5.552 | 336 | 691 | 3.15 | +0.00 | 0.77× |
| EXP-004 | torchscript_frozen / torchscript_fp32 | torchscript | fp32 | 467.25K | 111.44M | 1.79 | 22.2 | 2.538 | 4.699 | 394 | 871 | 3.15 | +0.00 | 0.91× |
| EXP-005 | onnx_export / ort_fp32 | onnxruntime | fp32 | 467.25K | 111.44M | 1.78 | 16.3 | 0.873 | 1.269 | 1,146 | 1,368 | 3.15 | +0.00 | 2.63× |
| EXP-006 | ort_graph_opt_levels / ort_fp32_opt_all | onnxruntime | fp32 | 467.25K | 111.44M | 1.78 | — | 0.968 | 1.460 | 1,033 | 1,383 | 3.15 | +0.00 | 2.37× |
| EXP-006 | ort_graph_opt_levels / ort_fp32_opt_basic | onnxruntime | fp32 | 467.25K | 111.44M | 1.78 | — | 1.635 | 1.795 | 612 | 679 | 3.15 | +0.00 | 1.40× |
| EXP-006 | ort_graph_opt_levels / ort_fp32_opt_disabled | onnxruntime | fp32 | 467.25K | 111.44M | 1.78 | — | 1.647 | 2.428 | 607 | 684 | 3.15 | +0.00 | 1.39× |
| EXP-006 | ort_graph_opt_levels / ort_fp32_opt_extended | onnxruntime | fp32 | 467.25K | 111.44M | 1.78 | — | 1.818 | 2.545 | 550 | 657 | 3.15 | +0.00 | 1.26× |
| EXP-007 | ort_fp16 / ort_fp16 | onnxruntime | fp16 | 467.25K | 111.44M | 0.90 | 15.8 | 1.085 | 1.465 | 921 | 1,161 | 3.15 | +0.00 | 2.12× |
| EXP-008 | openvino_fp32 / openvino_fp32 | openvino | fp32 | 467.25K | 111.44M | 1.81 | 46.4 | 1.103 | 1.648 | 907 | 1,335 | 3.15 | +0.00 | 2.08× |
| EXP-009 | openvino_fp16_ir / openvino_fp16ir | openvino | fp32 | 467.25K | 111.44M | 0.93 | 45.8 | 1.110 | 1.365 | 901 | 1,267 | 3.15 | +0.00 | 2.07× |
| EXP-010 | ptq_int8_ort_minmax / ort_int8_minmax | onnxruntime | int8 | 467.25K | 111.44M | 0.47 | 11.1 | 0.535 | 0.657 | 1,868 | 2,625 | 3.15 | -0.00 | 4.29× |
| EXP-011 | ptq_int8_ort_entropy / ort_int8_entropy | onnxruntime | int8 | 467.25K | 111.44M | 0.47 | 11.1 | 0.532 | 0.833 | 1,880 | 2,610 | 3.15 | -0.00 | 4.32× |
| EXP-012 | ptq_int8_ort_percentile / ort_int8_percentile | onnxruntime | int8 | 467.25K | 111.44M | 0.47 | 11.1 | 0.498 | 0.879 | 2,007 | 2,068 | 3.15 | +0.00 | 4.61× |
| EXP-013 | ptq_int8_openvino / openvino_int8_nncf | openvino | int8 | 467.25K | 111.44M | 0.56 | 48.8 | 0.341 | 0.498 | 2,931 | 5,681 | 3.15 | +0.00 | 6.73× |
| EXP-014 | qat_int8 / openvino_int8_qat | openvino | int8 | 467.25K | 111.44M | 0.56 | 48.7 | 0.388 | 0.586 | 2,579 | 6,517 | 3.14 | -0.01 | 5.92× |
| EXP-014 | qat_int8 / ort_int8_qat | onnxruntime | int8 | 467.25K | 111.44M | 0.47 | 11.1 | 0.495 | 0.712 | 2,019 | 2,608 | 3.14 | -0.01 | 4.64× |
| EXP-015 | unstructured_prune_50 / ort_fp32 | onnxruntime | fp32 | 467.25K | 111.44M | 1.78 | 16.3 | 0.817 | 1.079 | 1,224 | 1,410 | 3.13 | -0.01 | 2.81× |
| EXP-015 | unstructured_prune_50 / pytorch_fp32 | pytorch | fp32 | 467.25K | 111.44M | 1.82 | 17.6 | 2.553 | 3.331 | 392 | 838 | 3.13 | -0.01 | 0.90× |
| EXP-016 | structured_prune_10 / ort_fp32 | onnxruntime | fp32 | 357.38K | 84.87M | 1.37 | 14.1 | 1.018 | 1.374 | 982 | 1,336 | 3.22 | +0.08 | 2.26× |
| EXP-016 | structured_prune_10 / pytorch_fp32 | pytorch | fp32 | 357.38K | 84.87M | 1.39 | 17.3 | 2.928 | 3.655 | 342 | 917 | 3.22 | +0.08 | 0.78× |
| EXP-017 | structured_prune_30 / ort_fp32 | onnxruntime | fp32 | 217.31K | 49.57M | 0.83 | 12.9 | 0.726 | 2.090 | 1,378 | 1,747 | 9.57 | +6.42 | 3.16× |
| EXP-017 | structured_prune_30 / pytorch_fp32 | pytorch | fp32 | 217.31K | 49.57M | 0.86 | 16.6 | 1.794 | 2.343 | 557 | 1,127 | 9.57 | +6.42 | 1.28× |
| EXP-018 | structured_prune_50 / ort_fp32 | onnxruntime | fp32 | 117.28K | 28.59M | 0.45 | 11.0 | 0.397 | 0.806 | 2,516 | 3,636 | 7.78 | +4.64 | 5.78× |
| EXP-018 | structured_prune_50 / pytorch_fp32 | pytorch | fp32 | 117.28K | 28.59M | 0.48 | 16.1 | 1.683 | 3.720 | 594 | 1,728 | 7.78 | +4.64 | 1.36× |
| EXP-019 | structured_prune_70 / ort_fp32 | onnxruntime | fp32 | 33.17K | 7.86M | 0.13 | 10.0 | 0.340 | 0.682 | 2,941 | 4,741 | 79.00 | +75.85 | 6.76× |
| EXP-019 | structured_prune_70 / pytorch_fp32 | pytorch | fp32 | 33.17K | 7.86M | 0.16 | 14.0 | 1.352 | 2.553 | 739 | 2,710 | 79.00 | +75.85 | 1.70× |
| EXP-020 | width_0.5_no_kd / ort_fp32 | onnxruntime | fp32 | 117.28K | 28.59M | 0.45 | 11.0 | 0.351 | 0.571 | 2,847 | 3,762 | 4.58 | +1.43 | 6.54× |
| EXP-020 | width_0.5_no_kd / pytorch_fp32 | pytorch | fp32 | 117.28K | 28.59M | 0.48 | 15.7 | 1.323 | 1.660 | 756 | 1,868 | 4.58 | +1.43 | 1.74× |
| EXP-021 | width_0.5_kd / ort_fp32 | onnxruntime | fp32 | 117.28K | 28.59M | 0.45 | 11.0 | 0.536 | 1.270 | 1,867 | 2,596 | 4.62 | +1.47 | 4.29× |
| EXP-021 | width_0.5_kd / pytorch_fp32 | pytorch | fp32 | 117.28K | 28.59M | 0.48 | 16.0 | 1.918 | 4.467 | 521 | 1,406 | 4.62 | +1.47 | 1.20× |
| EXP-022 | combined_prune_int8 / prune30_openvino_int8 | openvino | int8 | 217.31K | 49.57M | 0.32 | 49.7 | 0.468 | 0.796 | 2,138 | 6,008 | 9.80 | +6.65 | 4.91× |
| EXP-022 | combined_prune_int8 / prune30_ort_int8 | onnxruntime | int8 | 217.31K | 49.57M | 0.23 | 10.3 | 0.391 | 0.619 | 2,555 | 3,566 | 9.84 | +6.69 | 5.87× |
| EXP-022 | combined_prune_int8 / prune50_openvino_int8 | openvino | int8 | 117.28K | 28.59M | 0.22 | 48.2 | 0.347 | 0.614 | 2,881 | 6,631 | 7.85 | +4.70 | 6.62× |
| EXP-022 | combined_prune_int8 / prune50_ort_int8 | onnxruntime | int8 | 117.28K | 28.59M | 0.14 | 10.1 | 0.288 | 0.478 | 3,473 | 4,667 | 7.83 | +4.68 | 7.98× |
| EXP-027 | structured_prune_50_long_ft / ort_fp32 | onnxruntime | fp32 | 117.28K | 28.59M | 0.45 | 10.9 | 0.400 | 0.625 | 2,499 | 3,519 | 3.87 | +0.72 | 5.74× |
| EXP-027 | structured_prune_70_long_ft / ort_fp32 | onnxruntime | fp32 | 33.17K | 7.86M | 0.13 | 9.8 | 0.338 | 0.420 | 2,962 | 4,920 | 14.51 | +11.36 | 6.80× |
| EXP-027 | structured_prune_50_long_ft / pytorch_fp32 | pytorch | fp32 | 117.28K | 28.59M | 0.48 | 16.0 | 1.644 | 2.404 | 608 | 1,314 | 3.87 | +0.72 | 1.40× |
| EXP-027 | structured_prune_70_long_ft / pytorch_fp32 | pytorch | fp32 | 33.17K | 7.86M | 0.16 | 14.0 | 0.943 | 1.212 | 1,060 | 2,810 | 14.51 | +11.36 | 2.44× |

</details>
