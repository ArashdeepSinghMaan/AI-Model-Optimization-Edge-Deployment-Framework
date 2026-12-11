"""Jetson Orin power / thermal / clock logging via tegrastats (spec sections 37, 38).

    python deployment/jetson/power_monitor.py --duration 600 --out logs/orin_power.csv &
    python deployment/jetson/bench_orin.py --task seg_unet --engine seg_fp16.engine --duration 600

Parses VDD_IN (total board power), VDD_CPU_GPU_CV, GPU frequency, GPU/CPU temperature.
Run the benchmark for >=10 minutes to observe thermal saturation: report sustained
(last-60s) FPS, not peak FPS. Status: written for JetPack 6 tegrastats format; not
executed in this repository's CPU-only results.
"""
import argparse
import csv
import re
import subprocess
import time

PAT = {
    "power_in_mw": re.compile(r"VDD_IN (\d+)mW"),
    "power_cpu_gpu_cv_mw": re.compile(r"VDD_CPU_GPU_CV (\d+)mW"),
    "gpu_util_pct": re.compile(r"GR3D_FREQ (\d+)%"),
    "gpu_temp_c": re.compile(r"gpu@([\d.]+)C"),
    "cpu_temp_c": re.compile(r"cpu@([\d.]+)C"),
    "ram_used_mb": re.compile(r"RAM (\d+)/"),
}


def parse(line):
    out = {"t": time.time()}
    for k, p in PAT.items():
        m = p.search(line)
        out[k] = float(m.group(1)) if m else None
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--duration", type=float, default=60)
    ap.add_argument("--interval-ms", type=int, default=200)
    ap.add_argument("--out", default="orin_power.csv")
    a = ap.parse_args()
    proc = subprocess.Popen(["tegrastats", "--interval", str(a.interval_ms)], stdout=subprocess.PIPE, text=True)
    t_end = time.time() + a.duration
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["t", *PAT])
        w.writeheader()
        for line in proc.stdout:
            w.writerow(parse(line))
            if time.time() > t_end:
                break
    proc.terminate()


if __name__ == "__main__":
    main()
