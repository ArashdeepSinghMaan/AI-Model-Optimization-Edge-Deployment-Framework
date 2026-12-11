"""Standard latency / throughput / memory measurement (spec sections 24, 2.3)."""
import gc
import os
import time
import numpy as np
import psutil


def measure_latency(fn, input_shape, warmup=30, iters=300, min_time_s=1.5, seed=0):
    """Batch latency distribution for fn(x). Runs at least `iters` iterations and at
    least `min_time_s` seconds so short models get a stable estimate."""
    x = np.random.default_rng(seed).standard_normal(input_shape).astype(np.float32)
    for _ in range(warmup):
        fn(x)
    times = []
    t_end = time.perf_counter() + min_time_s
    while len(times) < iters or time.perf_counter() < t_end:
        t0 = time.perf_counter()
        fn(x)
        times.append(time.perf_counter() - t0)
        if len(times) > 20 * iters:
            break
    t = np.array(times) * 1e3
    bs = input_shape[0]
    p50 = float(np.median(t))
    return {"latency_mean_ms": float(t.mean()), "latency_p50_ms": p50,
            "latency_p90_ms": float(np.percentile(t, 90)), "latency_p99_ms": float(np.percentile(t, 99)),
            "latency_std_ms": float(t.std()), "fps": 1000.0 * bs / p50, "batch": bs, "iters": len(t)}


def rss_mb():
    return psutil.Process(os.getpid()).memory_info().rss / 2 ** 20


def measure_memory(load_fn, infer_fn, input_shape):
    """Process RSS increase from loading the model + running one inference (CPU proxy
    for runtime memory; on Jetson use tegrastats / cudaMemGetInfo instead)."""
    gc.collect()
    before = rss_mb()
    load_fn()
    infer_fn(np.zeros(input_shape, np.float32))
    return max(rss_mb() - before, 0.0)


def file_size_mb(path):
    if path is None or not os.path.exists(path):
        return None
    if os.path.isdir(path):
        return sum(os.path.getsize(os.path.join(path, f)) for f in os.listdir(path)) / 2 ** 20
    size = os.path.getsize(path)
    if path.endswith(".xml"):  # OpenVINO IR = xml + bin
        b = path[:-4] + ".bin"
        size += os.path.getsize(b) if os.path.exists(b) else 0
    if path.endswith(".onnx") and os.path.exists(path + ".data"):
        size += os.path.getsize(path + ".data")
    return size / 2 ** 20
