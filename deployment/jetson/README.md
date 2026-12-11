# Jetson Orin deployment (EXP-025 / EXP-026 — pending hardware)

Nothing in this folder has been executed yet: the results in `reports/RESULTS.md` were produced on an x86 CPU without an NVIDIA GPU. These are the steps to fill in the TensorRT rows of the benchmark matrix on the device.

1. **Environment**: JetPack 6.x (TensorRT 10, CUDA 12). Use `deployment/docker/Dockerfile.jetson` or install `requirements-jetson.txt` natively.
2. **Fix clocks and record the power mode**: `sudo nvpmodel -m 0 && sudo jetson_clocks`. Benchmarks without fixed clocks aren't comparable.
3. **Copy the ONNX artifacts** produced on the workstation (`artifacts/<task>/model.onnx`, `structured50.onnx`, `student_w050_kd.onnx`, `model_int8_minmax.onnx`).
4. **Build engines**: `deployment/jetson/build_trtexec.sh artifacts/seg_unet/model.onnx seg 64`. For INT8, use `python -m conversion.tensorrt.build_engine --precision int8 --calib calib.npy`. Get `calib.npy` with `python -c "from tasks import registry; import numpy as np; np.save('calib.npy', registry.get('seg_unet').calibration_batch())"`.
5. **Validate the engine against PyTorch**: `bench_orin.py` evaluates val-set accuracy with the same metric code.
6. **Run a sustained benchmark with power logging** (≥10 min, for thermal saturation):
   ```bash
   python deployment/jetson/power_monitor.py --duration 660 --out logs/p.csv &
   python deployment/jetson/bench_orin.py --task seg_unet --engine engines/seg_fp16.engine --precision fp16 --exp EXP-025 --power-csv logs/p.csv
   ```
7. **Profile**: `nsys profile -t cuda,nvtx,osrt -o logs/seg python deployment/jetson/bench_orin.py ...` (see `profiling/nsight/`).
8. **Regenerate the report**: `python scripts/generate_report.py`. Then `python scripts/select_config.py --task seg_unet --max-power 15 --objective fps_per_watt` uses the power fields.
