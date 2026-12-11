"""Conv + BatchNorm folding in PyTorch (spec section 12: operator fusion).

BN(conv(x)) = gamma * (Wx + b - mu) / sqrt(var + eps) + beta
            = (gamma/sigma * W) x + (beta + gamma/sigma * (b - mu))
so BN disappears at inference. ONNX exporters / TensorRT / OpenVINO do this
automatically; doing it in PyTorch shows the cost of *not* fusing in eager mode."""
import copy
import torch
import torch.nn as nn
from common.layers import ConvBNAct


@torch.no_grad()
def fold(conv: nn.Conv2d, bn: nn.BatchNorm2d) -> nn.Conv2d:
    fused = nn.Conv2d(conv.in_channels, conv.out_channels, conv.kernel_size, conv.stride,
                      conv.padding, conv.dilation, conv.groups, bias=True)
    scale = bn.weight / torch.sqrt(bn.running_var + bn.eps)
    fused.weight.copy_(conv.weight * scale[:, None, None, None])
    b = conv.bias if conv.bias is not None else torch.zeros_like(bn.running_mean)
    fused.bias.copy_(bn.bias + (b - bn.running_mean) * scale)
    return fused


def fuse_model(model: nn.Module) -> nn.Module:
    m = copy.deepcopy(model).eval()
    n = 0
    for mod in m.modules():
        if isinstance(mod, ConvBNAct) and isinstance(mod.bn, nn.BatchNorm2d):
            mod.conv = fold(mod.conv, mod.bn)
            mod.bn = nn.Identity()
            n += 1
    m.fused_count = n
    return m
