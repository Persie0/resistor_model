"""Refine 128 local stripe tokens using the context of the whole resistor."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from .column_reader import OUTPUTS, ColumnReader, EncoderBlock


class HorizontalReader(nn.Module):
    """The local path keeps narrow bands. The coarse path sees their arrangement."""

    def __init__(self):
        super().__init__()
        self.local = ColumnReader(compact=True)
        self.pack = nn.Linear(8 * 64, 256)
        self.global_token = nn.Linear(64, 256)
        self.position = nn.Parameter(torch.randn(1, 17, 256) * 0.02)
        self.transformer = nn.Sequential(*(EncoderBlock(256) for _ in range(4)), nn.LayerNorm(256))
        self.unpack = nn.Linear(256, 8 * 64)
        self.detail = nn.Sequential(
            nn.Conv1d(64, 192, 5, padding=2, bias=False),
            nn.BatchNorm1d(192),
            nn.GELU(),
            nn.Dropout(0.12),
            nn.Conv1d(192, 64, 5, padding=2),
        )
        self.update = nn.Sequential(nn.Linear(128, 192), nn.GELU(), nn.Dropout(0.12), nn.Linear(192, 64))
        self.global_update = nn.Linear(256, 64)
        for layer in (self.update[-1], self.global_update):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, rgb):
        features = self.local.encode(rgb)
        cls, columns = features[:, 0], features[:, 1:]
        chunks = self.pack(columns.reshape(rgb.shape[0], 16, 8 * 64))
        token = self.global_token(cls).unsqueeze(1)
        context = self.transformer(torch.cat((token, chunks), dim=1) + self.position)
        fine = self.detail(columns.transpose(1, 2)).transpose(1, 2)
        coarse = self.unpack(context[:, 1:]).reshape_as(columns)
        x = columns + self.update(torch.cat((coarse, fine), dim=-1))
        global_features = cls + self.global_update(context[:, 0])
        return {
            "seg": self.local.seg(x),
            "ctr": self.local.ctr(x).squeeze(-1),
            "dir": self.local.direction(global_features),
            "cnt": self.local.count(global_features),
        }


def _restore_width(logits):
    # 12 pixels of edge padding at each end map to six output columns.
    # Treat center logits as one channel to use the mobile bilinear operator.
    spatial = logits[:, 6:-6].reshape(logits.shape[0], 116, -1).transpose(1, 2).unsqueeze(2)
    restored = F.interpolate(spatial, size=(1, 128), mode="bilinear", align_corners=False)
    return restored.squeeze(2).transpose(1, 2).reshape_as(logits)


class HorizontalXL(nn.Module):
    """Combine tight and padded crops in both orientations in one inference call."""

    def __init__(self):
        super().__init__()
        self.first = HorizontalReader()
        self.second = HorizontalReader()

    def forward(self, rgb):
        scaled = F.interpolate(rgb, size=(56, 232), mode="bilinear", align_corners=False)
        padded = F.pad(scaled, (12, 12, 4, 4), mode="replicate")
        views = torch.cat((rgb, rgb.flip(-1), padded, padded.flip(-1)), dim=0)
        a, b = self.first(views), self.second(views)
        out = {}
        for k in OUTPUTS:
            # Only the second reader has supervision for direction.
            y = b[k] if k == "dir" else (a[k] + b[k]) * 0.5
            tight, mirror, loose, reverse = y.chunk(4, dim=0)
            if k != "cnt":
                mirror, reverse = mirror.flip(1), reverse.flip(1)
            other = loose + reverse
            if k in ("seg", "ctr"):
                other = _restore_width(other)
            out[k] = (tight + mirror + other) * 0.25
        return out
