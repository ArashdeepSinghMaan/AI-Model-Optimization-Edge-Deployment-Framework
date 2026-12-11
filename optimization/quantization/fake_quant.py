"""INT8 simulation in PyTorch: quantization concepts, QAT and per-layer sensitivity
(spec sections 9, 10, 43).

  q = clamp(round(x / scale) + zero_point, qmin, qmax);  x_hat = (q - zero_point) * scale
Weights: symmetric, per-output-channel int8 (zero_point = 0).
Activations: asymmetric, per-tensor uint8, range tracked with an EMA observer.
Straight-through estimator gradients come from torch.fake_quantize_* ops.

QAT here fine-tunes the FP32 weights *under* INT8 simulation; the resulting model is
then exported normally and quantized by the deployment backend (ORT / OpenVINO /
TensorRT), which is how QAT is used with those toolchains.
"""
import copy
import torch
import torch.nn as nn
import torch.nn.functional as F


def quant_params(lo, hi, symmetric, bits=8):
    if symmetric:
        qmax = 2 ** (bits - 1) - 1
        scale = torch.clamp(torch.maximum(lo.abs(), hi.abs()) / qmax, min=1e-8)
        return scale, torch.zeros_like(scale, dtype=torch.int32), -qmax, qmax
    qmin, qmax = 0, 2 ** bits - 1
    lo, hi = torch.clamp(lo, max=0), torch.clamp(hi, min=0)
    scale = torch.clamp((hi - lo) / (qmax - qmin), min=1e-8)
    zp = torch.clamp(torch.round(qmin - lo / scale), qmin, qmax).to(torch.int32)
    return scale, zp, qmin, qmax


def fq_weight(w, bits=8):
    lo = w.detach().flatten(1).min(1).values
    hi = w.detach().flatten(1).max(1).values
    s, zp, qmin, qmax = quant_params(lo, hi, True, bits)
    return torch.fake_quantize_per_channel_affine(w, s.float(), zp, 0, qmin, qmax)


class ActObserverFQ(nn.Module):
    def __init__(self, momentum=0.05, bits=8):
        super().__init__()
        self.register_buffer("lo", torch.tensor(0.0)); self.register_buffer("hi", torch.tensor(0.0))
        self.register_buffer("init", torch.tensor(0))
        self.m, self.bits, self.enabled, self.observe = momentum, bits, True, True

    def forward(self, x):
        if self.observe:
            lo, hi = x.detach().min(), x.detach().max()
            if self.init == 0:
                self.lo.copy_(lo); self.hi.copy_(hi); self.init.fill_(1)
            else:
                self.lo.mul_(1 - self.m).add_(self.m * lo); self.hi.mul_(1 - self.m).add_(self.m * hi)
        if not self.enabled:
            return x
        s, zp, qmin, qmax = quant_params(self.lo, self.hi, False, self.bits)
        return torch.fake_quantize_per_tensor_affine(x, s.float(), zp, qmin, qmax)


class QConv2d(nn.Conv2d):
    """Conv2d with fake-quantized input activation and weights."""
    @classmethod
    def from_float(cls, c: nn.Conv2d):
        q = cls(c.in_channels, c.out_channels, c.kernel_size, c.stride, c.padding, c.dilation, c.groups,
                c.bias is not None)
        q.load_state_dict(c.state_dict())
        q.act_fq = ActObserverFQ()
        q.wq = True
        return q

    def forward(self, x):
        w = fq_weight(self.weight) if self.wq else self.weight
        return self._conv_forward(self.act_fq(x), w, self.bias)


class QLinear(nn.Linear):
    @classmethod
    def from_float(cls, l: nn.Linear):
        q = cls(l.in_features, l.out_features, l.bias is not None)
        q.load_state_dict(l.state_dict())
        q.act_fq = ActObserverFQ(); q.wq = True
        return q

    def forward(self, x):
        w = fq_weight(self.weight) if self.wq else self.weight
        return F.linear(self.act_fq(x), w, self.bias)


def _swap(model, only=None):
    names = []
    for name, mod in list(model.named_modules()):
        for cname, child in list(mod.named_children()):
            full = f"{name}.{cname}" if name else cname
            if only is not None and full != only:
                continue
            if type(child) is nn.Conv2d:
                setattr(mod, cname, QConv2d.from_float(child)); names.append(full)
            elif type(child) is nn.Linear:
                setattr(mod, cname, QLinear.from_float(child)); names.append(full)
    return names


def prepare_qat(model, only=None):
    """Returns a copy with Conv/Linear replaced by fake-quant versions.
    BN is kept un-fused during QAT (folded later by the exporter/compiler)."""
    m = copy.deepcopy(model)
    m.qlayers = _swap(m, only)
    return m


@torch.no_grad()
def calibrate(model, batches):
    model.eval()
    for mod in model.modules():
        if isinstance(mod, ActObserverFQ):
            mod.enabled = False; mod.observe = True; mod.init.fill_(0); mod.m = 0.1
    for x in batches:
        model(x)
    for mod in model.modules():
        if isinstance(mod, ActObserverFQ):
            mod.enabled = True; mod.observe = False


def convert_to_float(qmodel):
    """Strip fake-quant wrappers -> plain FP32 nn.Module (QAT-tuned weights) for export."""
    m = copy.deepcopy(qmodel)
    for name, mod in list(m.named_modules()):
        for cname, child in list(mod.named_children()):
            if isinstance(child, QConv2d):
                c = nn.Conv2d(child.in_channels, child.out_channels, child.kernel_size, child.stride,
                              child.padding, child.dilation, child.groups, child.bias is not None)
                c.weight.data, c.bias = child.weight.data, child.bias
                setattr(mod, cname, c)
            elif isinstance(child, QLinear):
                l = nn.Linear(child.in_features, child.out_features, child.bias is not None)
                l.weight.data, l.bias = child.weight.data, child.bias
                setattr(mod, cname, l)
    return m


def set_observe(model, flag):
    for mod in model.modules():
        if isinstance(mod, ActObserverFQ):
            mod.observe = flag


def quantization_error_demo(x: torch.Tensor):
    """Scale / zero-point / error of per-tensor symmetric vs asymmetric vs per-channel."""
    out = {}
    for sym in (True, False):
        s, zp, qmin, qmax = quant_params(x.min(), x.max(), sym)
        xq = torch.fake_quantize_per_tensor_affine(x, float(s), int(zp), qmin, qmax)
        out["per_tensor_" + ("sym" if sym else "asym")] = {
            "scale": float(s), "zero_point": int(zp), "mse": float(((x - xq) ** 2).mean())}
    if x.dim() == 4:
        xq = fq_weight(x)
        out["per_channel_sym"] = {"mse": float(((x - xq) ** 2).mean())}
    return out
