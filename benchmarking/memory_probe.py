"""Isolated memory measurement: run in a fresh process so allocator reuse from earlier
experiments can't hide a model's footprint. Prints RSS delta (MB) of load + 1 inference
after the runtime library itself has been imported."""
import json
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def main():
    backend, path, precision, size, batch = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
    import numpy as np
    from benchmarking.bench import rss_mb
    if backend in ("pytorch", "torchscript"):
        import torch  # noqa
    elif backend == "onnxruntime":
        import onnxruntime  # noqa
    elif backend == "openvino":
        import openvino  # noqa
    from runtimes.backends import OptimizedModel
    before = rss_mb()
    m = OptimizedModel(path, backend, precision).load()
    m.infer(np.zeros((batch, 3, size, size), np.float32))
    print(json.dumps({"mem_mb": rss_mb() - before}))


if __name__ == "__main__":
    main()
