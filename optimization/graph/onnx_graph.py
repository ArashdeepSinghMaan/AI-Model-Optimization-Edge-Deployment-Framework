"""ONNX graph inspection and optimization (spec section 12)."""
from collections import Counter


def op_histogram(path):
    import onnx
    m = onnx.load(path)
    return dict(Counter(n.op_type for n in m.graph.node)), len(m.graph.node)


def slim(src, dst):
    """Constant folding, dead-node elimination, redundant op removal via onnxslim."""
    import onnxslim
    import onnx
    m = onnxslim.slim(onnx.load(src))
    onnx.save(m, dst)
    return dst


def ort_optimized_graph(src, dst, level="all"):
    """Ask ONNX Runtime to dump the graph after its fusions (Conv+Relu, etc.)."""
    from runtimes.backends import ONNXRuntimeBackend
    ONNXRuntimeBackend(src, graph_opt=level, save_optimized=dst).load()
    return dst
