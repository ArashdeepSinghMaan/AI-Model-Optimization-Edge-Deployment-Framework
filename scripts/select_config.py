"""Constraint-based configuration selection (spec sections 28 and 45):

  "What is the fastest configuration of this model that satisfies my accuracy,
   memory, power, and hardware constraints?"

    python scripts/select_config.py --task seg_unet --min-acc 80 --max-latency 2 --max-memory 60
    python scripts/select_config.py --task fan_kp --max-acc 3.5 --objective throughput

Accuracy constraints use the task's primary metric (--min-acc for higher-is-better metrics,
--max-acc for error metrics such as NME). Power constraints apply to records that carry a
`power_w` field (logged on Jetson via deployment/jetson/power_monitor.py).
"""
import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from experiments.tracking import load_records


def select(records, task, min_acc=None, max_acc=None, max_latency=None, max_memory=None, max_power=None,
           max_size=None, backends=None, objective="latency"):
    cand = []
    for r in records:
        if r["task"] != task or r["exp_id"] == "EXP-006":
            continue
        if backends and r["backend"] not in backends:
            continue
        a = r["accuracy"]
        if min_acc is not None and a < min_acc:
            continue
        if max_acc is not None and a > max_acc:
            continue
        if max_latency is not None and r["latency_ms"] > max_latency:
            continue
        if max_memory is not None and (r.get("memory_mb") is None or r["memory_mb"] > max_memory):
            continue
        if max_size is not None and (r.get("size_mb") is None or r["size_mb"] > max_size):
            continue
        if max_power is not None and (r.get("power_w") is None or r["power_w"] > max_power):
            continue
        cand.append(r)
    key = {"latency": lambda r: r["latency_ms"], "throughput": lambda r: -r["throughput_b8_fps"],
           "accuracy": lambda r: -r["accuracy"] if r["higher_is_better"] else r["accuracy"],
           "fps_per_watt": lambda r: -(r["fps"] / r["power_w"]) if r.get("power_w") else 0}[objective]
    return sorted(cand, key=key)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--min-acc", type=float)
    ap.add_argument("--max-acc", type=float)
    ap.add_argument("--max-latency", type=float, help="ms, batch 1")
    ap.add_argument("--max-memory", type=float, help="MB")
    ap.add_argument("--max-size", type=float, help="MB on disk")
    ap.add_argument("--max-power", type=float, help="W (Jetson records only)")
    ap.add_argument("--backends", nargs="*")
    ap.add_argument("--objective", default="latency", choices=["latency", "throughput", "accuracy", "fps_per_watt"])
    ap.add_argument("--top", type=int, default=5)
    a = ap.parse_args()
    res = select(load_records(), a.task, a.min_acc, a.max_acc, a.max_latency, a.max_memory, a.max_power,
                 a.max_size, a.backends, a.objective)
    if not res:
        print("No configuration satisfies the constraints.")
        return 1
    print(f"{len(res)} configurations satisfy the constraints; top {min(a.top, len(res))} by {a.objective}:")
    for r in res[: a.top]:
        print(f"  {r['exp_id']} {r['exp_name']:<24} {r['variant']:<26} {r['backend']:<12} {r['precision']:<5} "
              f"{r['primary_metric']}={r['accuracy']:.2f}  {r['latency_ms']:.3f} ms  "
              f"{r['throughput_b8_fps']:.0f} FPS(b8)  mem={r.get('memory_mb') or 0:.1f} MB  -> {r.get('model_path')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
