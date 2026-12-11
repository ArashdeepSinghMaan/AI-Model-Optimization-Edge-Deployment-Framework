"""Anchor-free CenterNet-style detector (stride 4).

Single output tensor [N, C+4, H/4, W/4]:
  channels [0:C]   class heatmaps (sigmoid applied in-graph)
  channels [C:C+2] box width/height in output-grid units
  channels [C+2:]  sub-cell centre offset
A single output keeps every backend (ONNX/ORT/OpenVINO/TensorRT) interchangeable;
decode + peak NMS live in postprocessing/ so they can be profiled separately.
"""
import torch
import torch.nn as nn
from common.layers import ConvBNAct, Up, ch


class CenterNetSmall(nn.Module):
    def __init__(self, num_classes=4, width=1.0):
        super().__init__()
        self.nc = num_classes
        c = [ch(x, width) for x in (16, 32, 64, 128)]
        self.s1 = nn.Sequential(ConvBNAct(3, c[0]), ConvBNAct(c[0], c[1], stride=2))          # /2
        self.s2 = nn.Sequential(ConvBNAct(c[1], c[1]), ConvBNAct(c[1], c[2], stride=2))       # /4
        self.s3 = nn.Sequential(ConvBNAct(c[2], c[2]), ConvBNAct(c[2], c[3], stride=2),
                                ConvBNAct(c[3], c[3]))                                        # /8
        self.up = Up(c[3], c[2], c[2])                                                       # /4
        self.head = nn.Sequential(ConvBNAct(c[2], c[2]), nn.Conv2d(c[2], num_classes + 4, 1))
        nn.init.constant_(self.head[-1].bias[:num_classes], -2.19)  # prior p=0.1

    def forward(self, x):
        f2 = self.s2(self.s1(x))
        f3 = self.s3(f2)
        o = self.head(self.up(f3, f2))
        return torch.cat([torch.sigmoid(o[:, : self.nc]), o[:, self.nc:]], 1)
