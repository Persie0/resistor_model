"""Estimate stripe color using vertical statistics and local chromatic contrast."""

import torch
from torch import nn
from torch.nn import functional as F


def statistics(x):
    x = F.avg_pool2d(x, (8, 2))
    mid = x[:, :, 1:7]
    mean = mid.mean(2)
    return torch.cat([mean, mid.amax(2), mid.amin(2), x.mean(2)], 1)


class StripeColors(nn.Module):
    def __init__(self):
        super().__init__()
        layers = []
        channels = 30
        for width, k in [(48, 3), (64, 5), (64, 5), (64, 5), (48, 3)]:
            layers.extend(
                [nn.Conv1d(channels, width, k, padding=k // 2, bias=False), nn.BatchNorm1d(width), nn.SiLU()]
            )
            channels = width
        self.layers = nn.Sequential(*layers, nn.Dropout(0.15), nn.Conv1d(48, 12, 1))

    def forward(self, stats):
        mean = stats[:, :3]
        chroma = mean / (0.06 + mean.mean(1, keepdim=True))
        raw = torch.cat([stats, chroma], 1)
        context = F.avg_pool1d(raw, 17, 1, 8)
        return self.layers(torch.cat([raw - 0.5, (raw - context) * 3], 1)).transpose(1, 2)


def fuse(seg, evidence, weight):
    # Preserve the log-sum-exp of stripe logits at each location. Color
    # refinement must not change the probability of background or body.
    base = seg[:, :, 2:]
    mixed = base + (evidence - base) * weight
    normalizer = base[:, :, :1] - base.log_softmax(-1)[:, :, :1]
    return torch.cat([seg[:, :, :2], mixed.log_softmax(-1) + normalizer], -1)


class StripeXL(nn.Module):
    def __init__(self, weight):
        super().__init__()
        from .horizontal import HorizontalXL

        self.reader = HorizontalXL()
        self.color = StripeColors()
        self.weight = weight

    def forward(self, rgb):
        result = self.reader(rgb)
        stats = statistics(rgb)
        pair = self.color(torch.cat([stats, stats.flip(2)], 0))
        left, right = pair.chunk(2, dim=0)
        evidence = (left + right.flip(1)) * 0.5
        result["seg"] = fuse(result["seg"], evidence, self.weight)
        return result
