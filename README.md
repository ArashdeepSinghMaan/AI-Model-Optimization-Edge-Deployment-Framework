# AI Model Optimization & Edge Deployment Framework

> Deep-learning model optimization, from trained PyTorch models to hardware-efficient edge deployment.

This repository implements the framework described in [`docs/PROJECT_SPEC.md`](docs/PROJECT_SPEC.md). It covers model-level, graph-level and runtime-level optimization, a unified multi-backend interface, conversion validation, standardized benchmarking, task-specific accuracy validation, experiment tracking and constraint-based configuration selection. It also contains the **first full set of results**: 4 model families × 25 executed experiment types, 160 benchmark records.

**Where the results come from.** Everything in [`reports/RESULTS.md`](reports/RESULTS.md) was measured on an x86 CPU: a 2-core Xeon VM with no GPU. The TensorRT / Jetson Orin path is fully written, but it has **not been executed**. That covers the engine builder, INT8 calibrator, TensorRT runtime backend, trtexec scripts, power and thermal logging, the Nsight scripts and the ROS2 node. EXP-025/026 stay open until the code is run on the device ([`deployment/jetson/README.md`](deployment/jetson/README.md)). The datasets are procedurally generated and seeded (`datasets/synthetic.py`). They give real, non-saturated metrics (top-1, mIoU, mAP50:95, NME), but they are not COCO/Cityscapes/300W.

---

## Results at a glance

Accuracy budget: ≤1 point (top-1 / mIoU / mAP50:95) or ≤0.25 NME versus the FP32 PyTorch baseline. Batch 1, 64×64 input, 2 threads, median latency.

| Task | Model | Baseline (PyTorch FP32) | Fastest config within budget | Latency | Speed-up | Accuracy |
|---|---|---|---|---:|---:|---|
| Classification (custom) | ShapeNet, 295K params | 1.51 ms, top-1 97.8 | QAT → OpenVINO INT8 | 0.24 ms | **6.3×** | 97.4 (−0.4) |
| Semantic segmentation | UNet-small, 488K | 3.52 ms, mIoU 98.15 | QAT → OpenVINO INT8 | 0.56 ms | **6.3×** | 98.38 (+0.23) |
| Object detection | CenterNet-small, 477K | 2.10 ms, mAP50:95 88.7 | PTQ → OpenVINO INT8 (NNCF) | 0.33 ms | **6.3×** | 88.6 (−0.1) |
| Facial alignment (FAN) | Hourglass, 467K | 2.30 ms, NME 3.15 | PTQ → OpenVINO INT8 (NNCF) | 0.34 ms | **6.7×** | 3.15 (±0) |

End to end, from a 640×480 camera frame to a result: **2.2 → 0.67 ms (cls), 6.1 → 1.28 ms (seg), 2.8 → 0.89 ms (det), 4.3 → 0.77 ms (FAN)**. This compares naive numpy preprocessing + eager PyTorch with OpenCV fused preprocessing + OpenVINO INT8.

![accuracy vs latency](reports/figures/accuracy_vs_latency.png)

### What the experiments showed

1. **The runtime matters as much as the model.** Moving the *same* FP32 weights from eager PyTorch to ONNX Runtime gave 2.5–3.4× at batch 1, with zero accuracy change and validation cosine 1.0. Most of that comes from ORT's `ALL` optimization level: NCHWc layout transforms plus Conv+ReLU fusion. `disabled` → `all` alone is 1.7–2.1× (EXP-006). BN is already folded at export: the raw graph has 58 nodes, the ORT-fused graph 21 (UNet).
2. **INT8 was almost free in accuracy on all four tasks**, and gave another 1.4–1.7× over FP32 on ORT and 2.1–3.4× on OpenVINO. OpenVINO+NNCF was consistently the fastest INT8 path and was far ahead at batch 8: 2.9–8.2K FPS against 1.2–4.9K for ORT QDQ. Per-layer sensitivity analysis (EXP-023) found no layer whose quantization alone cost more than 0.1 points (these synthetic tasks are INT8-friendly; real data may differ). For these models, nothing needs to stay in FP16.
3. **The calibration method matters for detection.** ORT Percentile(99.99) lost 1.57 mAP50:95, against 0.61 for MinMax/Entropy and 0.10 for NNCF. Clipping the heatmap/regression activation tails hurts box precision. Classification, segmentation and FAN were insensitive to the method.
4. **QAT is not automatically better.** QAT (2–3 epochs, fake-quant + STE) helped segmentation (+0.24 mIoU, partly just extra training). It was neutral for FAN and *hurt* detection by 1.4 mAP via ORT. Plain PTQ was already near lossless, so QAT had nothing to recover.
5. **FP16 is a GPU optimization, not a CPU one.** ORT FP16 on CPU was 15–25% *slower* than FP32 in three of the four models, because of the inserted Cast ops (EXP-007). On Jetson, FP16 is expected to be a major win. That cannot be measured here.
6. **Unstructured pruning compresses but does not accelerate.** 50% sparsity kept accuracy and shrank the gzip size by about 40%, with **no** latency gain on dense kernels (EXP-015).
7. **Structured pruning tolerance depends on the task and on the fine-tune budget.** With a short fine-tune (2–3 epochs), classification, segmentation and detection held up to 30–50% channel removal. FAN degraded sharply: NME 3.15 → 7.8 at 50%. With a full-length fine-tune (EXP-027), the 50% models recovered almost completely: FAN 7.8 → 3.9, cls 95.6 → 97.6, seg 95.9 → 97.95. At 70%, segmentation collapsed (mIoU ≈ 37) even with full fine-tuning, while classification (93.8 top-1) and detection (81.75 mAP50:95) degraded gracefully. There is a capacity cliff between 50% and 70% for the UNet.
8. **Fewer MACs ≠ lower latency.** Structured 10% pruning made seg/FAN *slower* on ORT (1.40 → 1.91 ms for the UNet). The pruned layers had 12/28 channels instead of 16/32. In a follow-up, pruning the same models with channels rounded to multiples of 16 brought the latency back below the dense model (UNet 1.51 → 1.00 ms; `reports/pruning_channel_alignment.json`). Coarser rounding also removes more channels, so that result is suggestive, not isolated. Pruning must be **hardware-aware**: align channels to the SIMD/Tensor-Core width.
9. **Knowledge distillation gave mixed results** with a single setting (α = 0.5, same epochs). It improved the 0.5×-width classifier (96.2 → 96.8 top-1). It was neutral for detection (+0.1) and slightly negative for segmentation and FAN. Structured pruning 50% + full-length fine-tuning produces the *same architecture* as the 0.5× student, and it beat that student on every task: 97.6 vs 96.8, 97.95 vs 97.56, 87.9 vs 86.9 mAP, NME 3.87 vs 4.58. Inheriting the teacher's weights was worth more than distilling its outputs.
10. **Once inference is optimized, the rest of the pipeline matters (Amdahl).** With eager PyTorch, frame copy + preprocessing + postprocessing were 8–13% of end-to-end time. With OpenVINO INT8 they became 22–36%. The fused OpenCV `blobFromImage` preprocessing was about 2× faster than step-by-step numpy, with identical output. Detection decode (peak NMS + top-k) is the largest postprocessing cost, at about 0.11 ms per frame.

Full tables per model (pruning, quantization, distillation, graph, end to end, sensitivity, full benchmark matrix): **[`reports/RESULTS.md`](reports/RESULTS.md)**. Raw records: `results/results.jsonl`, `reports/benchmark_matrix.csv`, and `experiments/EXP-*/`.

> **Measurement noise.** This is a shared cloud VM. Repeated latency measurements of the same model vary by roughly ±10%, so treat differences under 15% as noise. The relative orderings above (eager vs ORT, FP32 vs INT8, dense vs pruned) are far outside that band.

---

## Quick start

```bash
pip install -r requirements.txt
pytest -q tests/                                         # 19 tests: fusion exactness, export validation, quant math, metrics
python scripts/run_experiments.py --task all             # ~55 min on 2 CPU cores; trains, optimizes, benchmarks, logs
python scripts/run_experiments.py --stage pruning_long   # EXP-027
python scripts/generate_report.py                        # -> reports/RESULTS.md + reports/figures/
AMO_QUICK=1 python scripts/run_experiments.py --task custom_cls   # 2-minute smoke test
```

**Constraint-based selection** (spec §28/§45: "what is the fastest configuration that satisfies my constraints?"):

```text
$ python scripts/select_config.py --task det_centernet --min-acc 88 --max-memory 20
7 configurations satisfy the constraints; top 5 by latency:
  EXP-011 ptq_int8_ort_entropy  ort_int8_entropy  onnxruntime  int8  mAP50_95=88.09  0.349 ms  3727 FPS(b8)  mem=11.1 MB
  EXP-010 ptq_int8_ort_minmax   ort_int8_minmax   onnxruntime  int8  mAP50_95=88.09  0.415 ms  3333 FPS(b8)  mem=11.1 MB
  ...   (OpenVINO INT8 is faster but excluded here: its runtime adds ~48 MB RSS)
```

**Unified backend API** (spec §33):

```python
from runtimes.backends import OptimizedModel
m = OptimizedModel("artifacts/seg_unet/ov_int8/model.xml", backend="openvino", precision="int8").load()
out = m.infer(x)            # NCHW float32 numpy -> numpy
stats = m.benchmark()       # latency p50/p90/p99, FPS
# backends: pytorch | torchscript | onnxruntime (cpu/cuda/tensorrt/openvino EP) | openvino | tensorrt
```

## Repository layout

```text
configs/experiments.yaml      experiment registry (EXP-001 … EXP-027), task configs, accuracy budgets
models/                       custom/ShapeNet, semantic_segmentation/UNetSmall, object_detection/CenterNetSmall, fan/FANSmall
datasets/synthetic.py         seeded procedural datasets (shapes, multi-object scenes + masks + boxes, 5-landmark faces)
tasks/registry.py             per-task data, targets, loss, distillation loss, backend-agnostic evaluate()
profiling/                    params/MACs, per-layer timing, torch.profiler; nsight/ + system/ scripts for Jetson
optimization/
  fusion/conv_bn.py           exact Conv+BN folding
  pruning/prune.py            structured (dependency-aware L1 channel) + unstructured (global magnitude)
  quantization/fake_quant.py  scale/zero-point math, QAT (STE), per-layer sensitivity
  quantization/backend_ptq.py ORT static QDQ (MinMax/Entropy/Percentile), OpenVINO NNCF
  graph/onnx_graph.py         op histograms, onnxslim, ORT-fused graph dump
  (distillation)              common/train.py teacher= + Task.kd_loss
conversion/export.py          ONNX / TorchScript / FP16 ONNX / OpenVINO IR + output validation
conversion/tensorrt/          TensorRT 10 engine builder + entropy INT8 calibrator (on-device)
runtimes/backends.py          unified OptimizedModel over 5 backends
pre/postprocessing/           3 equivalent preprocessing variants; CenterNet decode, seg argmax, FAN subpixel decode
benchmarking/                 latency/throughput harness, isolated-process memory probe
accuracy/metrics.py           top-1/F1, pixel-acc/mIoU/Dice, mAP50 & mAP50:95/P/R/F1, NME/PCK
experiments/                  tracking (git commit, env, hardware, model hash, dataset fingerprint) + per-record JSON
deployment/jetson|docker|ros2 Orin bench + power/thermal monitor + trtexec; Dockerfiles; ROS2 inference node
scripts/                      run_experiments.py, generate_report.py, select_config.py
reports/                      RESULTS.md, figures/, profiles/, graphs/, sensitivity/, end_to_end/
artifacts/<task>/             every trained/optimized/exported model (.pt, .onnx, OpenVINO IR)
docs/                         spec, fundamentals, optimization, runtimes, hardware notes
```

## Status against the roadmap (spec §41)

| Phase | Status |
|---|---|
| 0 Foundations | ✅ `docs/fundamentals`, MAC/param/activation accounting |
| 1 PyTorch profiling | ✅ per-layer time/MACs/activations, torch.profiler (`reports/profiles/`) |
| 2 PyTorch optimization | ✅ BF16, fusion, unstructured + structured pruning, PTQ, QAT, sensitivity, KD, width reduction |
| 3 Export | ✅ ONNX (validated, dynamic batch), TorchScript (trace + freeze) |
| 4 ONNX Runtime | ✅ CPU EP, 4 graph-optimization levels, FP16, INT8 QDQ ×3 calibrators |
| 5 OpenVINO | ✅ FP32, FP16-IR, INT8 (NNCF) on CPU |
| 6 TensorRT | ⏳ code complete (`conversion/tensorrt/`, `TensorRTBackend`), not run — needs NVIDIA GPU |
| 7 Jetson Orin | ⏳ scripts complete (`deployment/jetson/`), not run — needs device |
| 8 CUDA optimization | ⏳ not started (CUDA Graphs via `trtexec --useCudaGraph` scripted) |
| 9 End-to-end pipeline | ✅ CPU camera-frame pipeline per task; ROS2 node written, not run |
| 10 Multi-backend framework | ✅ unified `OptimizedModel` over pytorch/torchscript/ORT/OpenVINO/TensorRT |

**Suggested next steps:** run EXP-025/026 on Orin; switch to real datasets behind the same `Task` interface; add channel-alignment (`round_to=8/16`) as a pruning parameter and re-run EXP-016–019; tune KD (α, temperature, feature distillation); fill in the power and thermal columns.
