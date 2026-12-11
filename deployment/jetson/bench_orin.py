"""On-device benchmark for Jetson Orin: accuracy + latency + sustained FPS + power,
logged in the same record format as the CPU results (so select_config.py works on both).

    sudo nvpmodel -m 0 && sudo jetson_clocks          # MAXN, fixed clocks (record the mode!)
    python deployment/jetson/power_monitor.py --duration 660 --out logs/p.csv &
    python deployment/jetson/bench_orin.py --task seg_unet --engine seg_fp16.engine \
        --precision fp16 --exp EXP-025 --power-csv logs/p.csv --duration 600

Status: not executed in this repository's results (no Jetson available to the run).
"""
import argparse
import csv
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
import numpy as np

from tasks import registry
from runtimes.backends import OptimizedModel
from benchmarking.bench import measure_latency
from experiments.tracking import log_record


def nvpmodel():
    try:
        return subprocess.check_output(["nvpmodel", "-q"], text=True).strip().splitlines()[0]
    except Exception:
        return "unknown"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--engine", required=True)
    ap.add_argument("--precision", default="fp16")
    ap.add_argument("--exp", default="EXP-025")
    ap.add_argument("--duration", type=float, default=600, help="sustained run (s) for thermal behaviour")
    ap.add_argument("--power-csv")
    a = ap.parse_args()
    t = registry.get(a.task)
    m = OptimizedModel(a.engine, "tensorrt", a.precision, device="cuda").load()
    acc = t.evaluate(m.infer)
    lat = measure_latency(m.infer, (1, 3, t.input_size, t.input_size))
    x = np.random.randn(1, 3, t.input_size, t.input_size).astype(np.float32)
    fps_trace, t0 = [], time.time()
    while time.time() - t0 < a.duration:
        s, n = time.time(), 0
        while time.time() - s < 1.0:
            m.infer(x); n += 1
        fps_trace.append(n / (time.time() - s))
    rec = {"exp_id": a.exp, "exp_name": f"tensorrt_{a.precision}_orin", "task": t.name, "family": t.family,
           "variant": f"trt_{a.precision}", "backend": "tensorrt", "precision": a.precision,
           "primary_metric": t.primary, "higher_is_better": t.higher_is_better, "accuracy": acc[t.primary],
           "metrics": acc, "latency_ms": lat["latency_p50_ms"], "latency_p90_ms": lat["latency_p90_ms"],
           "latency_p99_ms": lat["latency_p99_ms"], "fps": lat["fps"], "throughput_b8_fps": None,
           "fps_peak_1s": max(fps_trace), "fps_sustained_last60s": float(np.mean(fps_trace[-60:])),
           "power_mode": nvpmodel(), "model_path": a.engine}
    if a.power_csv and os.path.exists(a.power_csv):
        rows = list(csv.DictReader(open(a.power_csv)))
        p = [float(r["power_in_mw"]) for r in rows if r["power_in_mw"]]
        tg = [float(r["gpu_temp_c"]) for r in rows if r["gpu_temp_c"]]
        rec["power_w"] = float(np.mean(p[-300:])) / 1000
        rec["fps_per_watt"] = rec["fps_sustained_last60s"] / rec["power_w"]
        rec["energy_mj_per_inference"] = rec["power_w"] / rec["fps_sustained_last60s"] * 1000
        rec["gpu_temp_max_c"] = max(tg) if tg else None
    rec["hardware_override"] = {"device": "jetson-orin"}
    log_record(rec)
    print(rec)


if __name__ == "__main__":
    main()
