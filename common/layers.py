"""Shared building blocks. Every model is built from ConvBNAct so that fusion,
pruning and quantization utilities can treat all model families uniformly."""
import torch
import torch.nn as nn
import torch.nn.functional as F


def ch(c: int, width: float) -> int:
    """Scale a channel count by a width multiplier (rounded to a multiple of 4)."""
    return max(4, int(round(c * width / 4)) * 4)


class ConvBNAct(nn.Module):
    def __init__(self, cin, cout, k=3, stride=1, act=True):
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, k, stride, k // 2, bias=False)
        self.bn = nn.BatchNorm2d(cout)
        self.act = nn.ReLU() if act else nn.Identity()

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


class Up(nn.Module):
    """Bilinear x2 upsample + concat skip + conv. Export-friendly (Resize op)."""

    def __init__(self, cin, cskip, cout):
        super().__init__()
        self.conv1 = ConvBNAct(cin + cskip, cout)
        self.conv2 = ConvBNAct(cout, cout)

    def forward(self, x, skip):
        x = F.interpolate(x, scale_factor=2.0, mode="bilinear", align_corners=False)
        return self.conv2(self.conv1(torch.cat([x, skip], 1)))
