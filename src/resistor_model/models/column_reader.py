"""Ordered 64 x 256 RGB reader with four mobile inference outputs."""

from __future__ import annotations

import torch
from torch import nn

OUTPUTS = ("seg", "ctr", "dir", "cnt")


class InvertedResidual(nn.Module):
    def __init__(self, cin, cout, stride=(1, 1)):
        super().__init__()
        hidden = 3 * cin
        self.residual = cin == cout and stride == (1, 1)
        self.block = nn.Sequential(
            nn.Conv2d(cin, hidden, 1, bias=False),
            nn.BatchNorm2d(hidden),
            nn.Hardswish(),
            nn.Conv2d(hidden, hidden, (3, 5), stride, (1, 2), groups=hidden, bias=False),
            nn.BatchNorm2d(hidden),
            nn.Hardswish(),
            nn.Conv2d(hidden, cout, 1, bias=False),
            nn.BatchNorm2d(cout),
        )

    def forward(self, x):
        y = self.block(x)
        return x + y if self.residual else y


class ColumnAttention(nn.Module):
    """Each channel group independently chooses which of four rows to trust."""

    def __init__(self, width):
        super().__init__()
        self.score = nn.Conv2d(width, 4, 1)

    def forward(self, x):
        weights = self.score(x).softmax(dim=2).unsqueeze(2)
        heads = x.reshape(x.shape[0], 4, -1, 4, 128)
        return (weights * heads).sum(3).flatten(1, 2)


class EncoderBlock(nn.Module):
    """Pre-norm transformer with explicit QKV for portable export."""

    def __init__(self, width):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, width * 3)
        self.scale = (width // 4) ** -0.5
        self.drop = nn.Dropout(0.1)
        self.out = nn.Linear(width, width)
        self.ff = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, 2 * width),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(2 * width, width),
        )

    def forward(self, x):
        qkv = self.qkv(self.norm(x)).reshape(x.shape[0], x.shape[1], 3, 4, -1)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        weights = ((q @ k.transpose(-2, -1)) * self.scale).softmax(dim=-1)
        mix = (self.drop(weights) @ v).transpose(1, 2).reshape_as(x)
        x = x + self.drop(self.out(mix))
        return x + self.drop(self.ff(x))


class ColumnReader(nn.Module):
    """Proposal or compute-reduced variant with the same labels and decoder."""

    def __init__(self, compact=False, attention=True):
        super().__init__()
        if compact:
            width = 64
            self.cnn = nn.Sequential(
                nn.AvgPool2d((8, 1)),
                nn.Conv2d(3, 32, (3, 5), (2, 2), (1, 2), bias=False),
                nn.BatchNorm2d(32),
                nn.Hardswish(),
                nn.Conv2d(32, width, (1, 5), padding=(0, 2), bias=False),
                nn.BatchNorm2d(width),
                nn.Hardswish(),
            )
        else:
            width = 128
            self.cnn = nn.Sequential(
                nn.Conv2d(3, 24, 3, 2, 1, bias=False),
                nn.BatchNorm2d(24),
                nn.Hardswish(),
                InvertedResidual(24, 32, (2, 1)),
                InvertedResidual(32, 32),
                InvertedResidual(32, 64, (2, 1)),
                InvertedResidual(64, 64),
                InvertedResidual(64, 64),
                InvertedResidual(64, 128, (2, 1)),
                InvertedResidual(128, 128),
                InvertedResidual(128, 128),
            )
        self.pool = ColumnAttention(width) if attention else None
        self.context = nn.Parameter(torch.randn(1, 1, width) * 0.02)
        self.position = nn.Parameter(torch.randn(1, 129, width) * 0.02)
        self.encoder = nn.Sequential(
            *(EncoderBlock(width) for _ in range(2 if compact else 3)), nn.LayerNorm(width)
        )
        self.seg = nn.Linear(width, 14)
        self.ctr = nn.Linear(width, 1)
        nn.init.constant_(self.ctr.bias, -2.19)
        self.direction = nn.Linear(width, 2)
        self.count = nn.Linear(width, 4)

    def encode(self, rgb):
        x = self.cnn(rgb)
        columns = self.pool(x) if self.pool is not None else x.mean(dim=2)
        context = self.context.expand(rgb.shape[0], -1, -1)
        sequence = torch.cat((context, columns.transpose(1, 2)), dim=1)
        return self.encoder(sequence + self.position)

    def forward(self, rgb):
        tokens = self.encode(rgb)
        local, global_ = tokens[:, 1:], tokens[:, 0]
        return {
            "seg": self.seg(local),
            "ctr": self.ctr(local).squeeze(-1),
            "dir": self.direction(global_),
            "cnt": self.count(global_),
        }
