#!/usr/bin/env bash
# System timeline (Nsight Systems) and kernel analysis (Nsight Compute) on Jetson Orin / dGPU.
# Usage: profiling/nsight/profile_orin.sh seg_unet engines/seg_fp16.engine
set -euo pipefail
TASK=${1:?task}; ENGINE=${2:?engine}
mkdir -p logs
# CPU<->GPU timeline: shows H2D/D2H copies, kernel gaps, pre/post-processing on CPU
nsys profile -t cuda,nvtx,osrt,cudnn,cublas --cuda-memory-usage=true -o logs/${TASK}_nsys --force-overwrite true \
  python deployment/jetson/bench_orin.py --task "$TASK" --engine "$ENGINE" --duration 10
nsys stats --report cuda_gpu_kern_sum,cuda_gpu_mem_time_sum logs/${TASK}_nsys.nsys-rep | tee logs/${TASK}_nsys_summary.txt
# Per-kernel metrics (occupancy, DRAM throughput) for the first 50 kernels
ncu --set full --launch-count 50 -o logs/${TASK}_ncu --force-overwrite \
  python deployment/jetson/bench_orin.py --task "$TASK" --engine "$ENGINE" --duration 2
