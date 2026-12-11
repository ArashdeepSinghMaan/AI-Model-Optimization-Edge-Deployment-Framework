# Hardware notes

## Measured platform (this run)
x86-64 Intel Xeon @ 2.30 GHz cloud VM, 2 logical cores, no GPU. All backends were pinned to 2 intra-op threads. Absolute numbers are specific to this VM, which is shared and noisy. The *relative* comparisons (backend vs backend, FP32 vs INT8, dense vs pruned) are what transfer.

What carries over to Jetson Orin, and what does not:
- **Transfers**: pruning tolerance, accuracy effect of INT8 per layer, which layers are sensitive, the calibration-method ranking, the importance of fusion, and the pre/post-processing share of end-to-end time.
- **Does not transfer**: absolute speed-ups. INT8 speed on CPU depends on VNNI/AMX. On Orin it depends on Tensor Core INT8 and the TensorRT tactics. On Orin, FP16 is a large win, whereas on CPU it is a loss (EXP-007). Memory-bound behaviour also differs: Orin uses LPDDR5 shared between CPU and GPU, so zero-copy is possible.

## Jetson Orin target (pending)
See `deployment/jetson/README.md`. Record for every run: power mode (`nvpmodel -q`), whether `jetson_clocks` was on, JetPack/TensorRT versions, sustained (last-60 s) FPS rather than peak FPS, VDD_IN power, FPS/W, energy per inference, and max GPU temperature.
