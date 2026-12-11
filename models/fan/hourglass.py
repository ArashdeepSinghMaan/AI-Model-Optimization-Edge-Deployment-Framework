"""Small single-stack hourglass for facial-landmark heatmap regression (FAN family).
Output: [N, K, H/2, W/2] heatmaps, one per keypoint."""
import torch.nn as nn
from common.layers import ConvBNAct, Up, ch


class FANSmall(nn.Module):
    def __init__(self, num_keypoints=5, width=1.0):
        super().__init__()
        c = [ch(x, width) for x in (16, 32, 64, 128)]
        self.stem = nn.Sequential(ConvBNAct(3, c[0]), ConvBNAct(c[0], c[1], stride=2))        # /2
        self.e1 = nn.Sequential(ConvBNAct(c[1], c[2], stride=2), ConvBNAct(c[2], c[2]))       # /4
        self.e2 = nn.Sequential(ConvBNAct(c[2], c[3], stride=2), ConvBNAct(c[3], c[3]))       # /8
        self.d2 = Up(c[3], c[2], c[2])                                                       # /4
        self.d1 = Up(c[2], c[1], c[1])                                                       # /2
        self.head = nn.Conv2d(c[1], num_keypoints, 1)

    def forward(self, x):
        s = self.stem(x)
        e1 = self.e1(s)
        e2 = self.e2(e1)
        return self.head(self.d1(self.d2(e2, e1), s))
