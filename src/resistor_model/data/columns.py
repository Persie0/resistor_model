"""Dense supervision for rectified crops. Direction is never inferred from color."""

from __future__ import annotations

import cv2
import numpy as np
import torch

from .augment import PhotometricAugment
from .dataset import ResistorBandDataset

OUTSIDE, BODY, IGNORE = 0, 1, -100


class LinearRelight(PhotometricAugment):
    """Correlated illuminant shift and exposure before the camera perturbations."""

    def __init__(self, seed):
        super().__init__(seed=seed, exposure_ev=0, wb_range=(1.0, 1.0), gamma_range=(0.9, 1.1))

    def __call__(self, image):
        if self.rng.random() < 0.18:
            return image.copy()
        warm, tint = self.rng.uniform(-0.24, 0.24), self.rng.uniform(-0.08, 0.08)
        gain = np.exp(np.array([warm, tint, -warm], dtype=np.float32))
        x = np.where(image <= 0.04045, image / 12.92, ((image + 0.055) / 1.055) ** 2.4)
        x *= gain * 2 ** self.rng.uniform(-1.5, 1.5)
        gray = x.mean(axis=-1, keepdims=True)
        x = (gray + (x - gray) * self.rng.uniform(0.85, 1.12)).clip(0, 1)
        x = np.where(x <= 0.0031308, 12.92 * x, 1.055 * x ** (1 / 2.4) - 0.055)
        if self.rng.random() < 0.18:
            h, w = x.shape[:2]
            s = self.rng.uniform(0.45, 0.85)
            x = cv2.resize(cv2.resize(x, None, fx=s, fy=s, interpolation=cv2.INTER_AREA), (w, h))
        if self.rng.random() < 0.12:
            x = cv2.blur(x, (int(self.rng.choice([3, 5])), 1))
        return super().__call__(x)


class ColumnDataset(ResistorBandDataset):
    def __init__(self, manifest, *, train=False, seed=42, **kwargs):
        super().__init__(
            manifest,
            output_size=(64, 256),
            sequence_bins=128,
            seed=seed,
            geometric_augment=train,
            jitter_strength=0.65,
            **kwargs,
        )
        if train:
            self.augmenter = LinearRelight(seed)
            self.augmenter2 = LinearRelight(seed + 100003)

    def _sample_targets(self, ref, transformed, body):
        targets = self._targets(transformed, 256)
        n = int(targets["count"])
        bins = np.arange(128, dtype=np.float32)
        centers = targets["slot_centers"][:n].numpy() * 128
        half = targets["slot_widths"][:n].numpy() * 64
        columns = bins + 0.5
        seg = np.full(128, IGNORE, dtype=np.int64)
        if body:
            seg[:] = OUTSIDE
            seg[(columns >= body[0] / 2) & (columns < body[2] / 2)] = BODY
        elif n:
            # Unknown body extents outside the first/last stripe.
            seg[(columns >= centers[0]) & (columns <= centers[-1])] = BODY
        heat = np.zeros(128, np.float32)
        uncertain = np.zeros(128, bool)
        for i, (center, width) in enumerate(zip(centers, half)):
            dist = np.abs(columns - center)
            uncertain |= np.abs(dist - width) <= 1
            seg[dist < width] = int(targets["slot_colors"][i]) + 2
            heat = np.maximum(heat, np.exp(-0.5 * (bins - min(127, int(center))) ** 2))
        seg[uncertain] = IGNORE
        first = ref.resistor.first_band_index
        side = IGNORE
        complete = n == len(transformed) and 3 <= n <= 6
        if complete and first is not None:
            order = sorted(range(n), key=lambda i: sum(transformed[i]["bbox"][::2]))
            if first in (order[0], order[-1]):
                side = int(first == order[-1])
        return {
            "seg": torch.from_numpy(seg),
            "ctr": torch.from_numpy(heat),
            "dir": side,
            "cnt": n - 3 if complete else IGNORE,
            "colors": targets["slot_colors"],
        }
