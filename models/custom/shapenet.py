"""Custom controlled-experiment model: a plain VGG-style CNN classifier.
Simple topology on purpose, so that each optimization's effect is easy to attribute."""
import torch.nn as nn
from common.layers import ConvBNAct, ch


class ShapeNet(nn.Module):
    def __init__(self, num_classes=4, width=1.0):
        super().__init__()
        c = [ch(x, width) for x in (16, 32, 64, 128)]
        self.features = nn.Sequential(
            ConvBNAct(3, c[0]), ConvBNAct(c[0], c[0]),
            ConvBNAct(c[0], c[1], stride=2), ConvBNAct(c[1], c[1]),
            ConvBNAct(c[1], c[2], stride=2), ConvBNAct(c[2], c[2]),
            ConvBNAct(c[2], c[3], stride=2), ConvBNAct(c[3], c[3]),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(c[3], num_classes)

    def forward(self, x):
        return self.fc(self.pool(self.features(x)).flatten(1))
