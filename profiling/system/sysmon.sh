#!/usr/bin/env bash
# Lightweight system monitor during a benchmark: tegrastats on Jetson, else top/free/nvidia-smi.
OUT=${1:-logs/sysmon.log}; mkdir -p "$(dirname "$OUT")"
if command -v tegrastats >/dev/null; then exec tegrastats --interval 500 --logfile "$OUT"; fi
while true; do
  { date +%T; top -bn1 | head -12; free -m; command -v nvidia-smi >/dev/null && \
    nvidia-smi --query-gpu=utilization.gpu,memory.used,power.draw,temperature.gpu --format=csv,noheader; } >> "$OUT"
  sleep 1
done
