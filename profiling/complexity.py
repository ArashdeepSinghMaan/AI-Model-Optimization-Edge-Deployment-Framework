"""Model profiling: parameters, MACs/FLOPs, per-layer time (spec sections 23, 41 phase 1)."""
import io
import contextlib
import torch
import torch.nn as nn


def count_params(model):
    return sum(p.numel() for p in model.parameters())


def count_nonzero(model):
    return sum(int((p != 0).sum()) for p in model.parameters())


def macs(model, input_size=64):
    from thop import profile
    import copy
    m = copy.deepcopy(model).eval()
    with contextlib.redirect_stdout(io.StringIO()):
        mac, _ = profile(m, inputs=(torch.randn(1, 3, input_size, input_size),), verbose=False)
    # thop counts bilinear upsampling partially; convs dominate these models.
    return int(mac)


def layer_breakdown(model, input_size=64, runs=30):
    """Per-module latency via forward hooks (leaf Conv/BN/ReLU/Linear + Up blocks),
    plus per-layer MACs and activation size. Returns list of dict rows."""
    model.eval()
    torch.set_num_threads(2)
    import time
    rows, stats, hooks = {}, {}, []
    for name, mod in model.named_modules():
        if isinstance(mod, (nn.Conv2d, nn.Linear, nn.BatchNorm2d, nn.ReLU)):
            def pre(m, i, name=name):
                stats.setdefault(name, []).append(-time.perf_counter())

            def post(m, i, o, name=name):
                stats[name][-1] += time.perf_counter()
                if name not in rows:
                    w = getattr(m, "weight", None)
                    mac = 0
                    if isinstance(m, nn.Conv2d):
                        mac = o.numel() * m.in_channels // m.groups * m.kernel_size[0] * m.kernel_size[1]
                    elif isinstance(m, nn.Linear):
                        mac = m.in_features * m.out_features
                    rows[name] = {"layer": name, "type": type(m).__name__,
                                  "out_shape": "x".join(map(str, o.shape[1:])),
                                  "params": 0 if w is None else w.numel(), "macs": mac,
                                  "act_kb": o.numel() * 4 / 1024}
            hooks += [mod.register_forward_pre_hook(pre), mod.register_forward_hook(post)]
    x = torch.randn(1, 3, input_size, input_size)
    with torch.no_grad():
        for _ in range(5):
            model(x)
        stats.clear()
        for _ in range(runs):
            model(x)
    for h in hooks:
        h.remove()
    out = []
    for name, r in rows.items():
        t = sorted(stats[name])
        r["time_ms"] = t[len(t) // 2] * 1e3
        out.append(r)
    tot = sum(r["time_ms"] for r in out)
    for r in out:
        r["time_pct"] = 100 * r["time_ms"] / tot
    return out


def torch_profiler_table(model, input_size=64, row_limit=12):
    from torch.profiler import profile, ProfilerActivity
    x = torch.randn(1, 3, input_size, input_size)
    with torch.no_grad():
        for _ in range(5):
            model(x)
        with profile(activities=[ProfilerActivity.CPU], record_shapes=False) as prof:
            for _ in range(20):
                model(x)
    return prof.key_averages().table(sort_by="self_cpu_time_total", row_limit=row_limit)
