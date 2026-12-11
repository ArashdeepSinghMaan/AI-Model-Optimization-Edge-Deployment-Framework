"""Small UNet encoder/decoder for semantic segmentation (full-resolution output,
large activation tensors -> exposes memory-bandwidth behaviour)."""
import torch.nn as nn
from common.layers import ConvBNAct, Up, ch


class UNetSmall(nn.Module):
    def __init__(self, num_classes=5, width=1.0):
        super().__init__()
        c = [ch(x, width) for x in (16, 32, 64, 128)]
        self.e1 = nn.Sequential(ConvBNAct(3, c[0]), ConvBNAct(c[0], c[0]))
        self.e2 = nn.Sequential(ConvBNAct(c[0], c[1], stride=2), ConvBNAct(c[1], c[1]))
        self.e3 = nn.Sequential(ConvBNAct(c[1], c[2], stride=2), ConvBNAct(c[2], c[2]))
        self.b = nn.Sequential(ConvBNAct(c[2], c[3], stride=2), ConvBNAct(c[3], c[3]))
        self.d3 = Up(c[3], c[2], c[2])
        self.d2 = Up(c[2], c[1], c[1])
        self.d1 = Up(c[1], c[0], c[0])
        self.head = nn.Conv2d(c[0], num_classes, 1)

    def forward(self, x):
        e1 = self.e1(x)
        e2 = self.e2(e1)
        e3 = self.e3(e2)
        b = self.b(e3)
        return self.head(self.d1(self.d2(self.d3(b, e3), e2), e1))
