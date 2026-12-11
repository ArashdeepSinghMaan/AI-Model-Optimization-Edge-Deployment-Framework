# Fundamentals (Phase 0)

## Parameters, MACs, FLOPs
- **Conv2d MACs** = `H_out · W_out · C_out · (C_in / groups) · K_h · K_w`. FLOPs ≈ 2 × MACs. `profiling/complexity.py` counts both per layer.
- **Parameters** set the model size. **MACs** set the arithmetic. **Activation size** (`act_kb` in `reports/profiles/*_layers.json`) sets memory traffic. These three are independent. The UNet has about as many parameters as the CenterNet but roughly 2.7× the MACs, because its decoder runs at full 64×64 resolution.

## Why fewer FLOPs ≠ lower latency
Latency ≈ max(compute time, memory time) + fixed overheads. Fixed overheads include operator dispatch, kernel launch, thread synchronization and Python.
- **Arithmetic intensity** = FLOPs / bytes moved. Early high-resolution layers with few channels are *memory-bound*. Deep, low-resolution layers are *compute-bound*.
- At small batch sizes, per-operator overhead (~5–20 µs per op on CPU, ~5 µs kernel launch on GPU) can dominate. That is why eager PyTorch is 3–5× slower than ONNX Runtime here, with identical arithmetic.
- A layer with 50% zero weights still does 100% of the dense MACs unless the kernel skips zeros (EXP-015).

## Latency vs throughput
- **Latency** (batch 1, p50/p99) matters for a robot's control loop. **Throughput** (batch 8 FPS) matters for offline or multi-stream processing.
- Batching amortizes overhead. Several INT8 variants gain much more at batch 8 than at batch 1 (see the FPS b8 column).

## Measuring correctly
Fix the thread count (`AMO_THREADS`) and warm up. Report the median and p99, not the mean. Measure memory in a fresh process. Never compare numbers taken under different power modes or clocks (on Jetson, use `nvpmodel` + `jetson_clocks`).
