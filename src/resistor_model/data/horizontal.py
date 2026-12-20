"""Horizontal body crops with optional tight framing and mild alignment error."""

from __future__ import annotations

import hashlib

import cv2
import numpy as np

from ..tools.import_roboflow_coco import source_group_id
from ..tools.import_roboflow_yolo import roboflow_capture_group_id
from .columns import ColumnDataset, LinearRelight
from .geom_aug import apply_flips


class BodyCrops(ColumnDataset):
    def __init__(self, path, *, mode="train", seed=42, **kwargs):
        super().__init__(path, train=False, seed=seed, **kwargs)
        if mode not in {"train", "body", "direct", "legacy"}:
            raise ValueError(f"Unknown crop mode: {mode}")
        self.mode = mode
        if mode == "train":
            self.augmenter = LinearRelight(seed)
        if mode == "body":
            self.samples = [s for s in self.samples if s.resistor.bbox or s.resistor.polygon]
        self.cache = {}

    def _crop(self, index):
        if self.mode == "direct":
            sample = self.samples[index]
            path = self.image_root / sample.image
            image = cv2.imread(str(path))
            if image is None:
                raise FileNotFoundError(path)
            w = image.shape[1]
            bands = [
                {"color": b.color, "bbox": [b.bbox[0] * 256 / w, 0, b.bbox[2] * 256 / w, 64]}
                for b in sample.resistor.bands
            ]
            return cv2.resize(image, (256, 64))[:, :, ::-1].astype(np.float32) / 255, bands, [0, 0, 256, 64]
        if index not in self.cache:
            rgb, bands, body = super()._crop(index)
            self.cache[index] = (rgb, bands, body)
        rgb, bands, body = self.cache[index]
        if self.mode == "legacy":
            return rgb, bands, body
        rng = self.geom_rng
        train = self.mode == "train"
        # Undo the standard margins for a tightly segmented body. Mix in
        # looser framing during training so small segmentation errors are safe.
        z = rng.uniform(-0.2, 1.25) if train else 1.0
        sx, sy = 1 + 0.10 * z, 1 + 0.16 * z
        if not body:
            sx, sy = 1 + 0.06 * z, 1 + 0.38 * z
        dx, dy = (rng.uniform(-5, 5), rng.uniform(-2, 2)) if train else (0.0, 0.0)
        x0, y0 = (1 - sx) * 127.5 + dx, (1 - sy) * 31.5 + dy
        crop = cv2.warpAffine(
            rgb, np.float32([[sx, 0, x0], [0, sy, y0]]), (256, 64), borderMode=cv2.BORDER_REPLICATE
        )

        def project(box):
            return [box[0] * sx + x0, box[1] * sy + y0, box[2] * sx + x0, box[3] * sy + y0]

        boxes = [{"color": b["color"], "bbox": project(b["bbox"])} for b in bands]
        if body:
            boxes.append({"bbox": project(body)})
        if train:
            crop, boxes = apply_flips(crop, boxes, rng, 0.5, 0.5)
        bounds = boxes.pop()["bbox"] if body else []
        return crop, boxes, bounds


def filter_extra(extra, real):
    """Remove shared capture families and exact duplicates, keep one per source."""

    def family(s):
        return roboflow_capture_group_id(s.image).casefold()

    def digest(ds, s):
        return hashlib.sha256((ds.image_root / s.image).read_bytes()).digest()

    families = {family(s) for s in real.samples}
    sources = {source_group_id(s.image) for s in real.samples}
    hashes = {digest(real, s) for s in real.samples}
    keep = []
    for s in extra.samples:
        source = source_group_id(s.image)
        if source in sources or family(s) in families:
            continue
        checksum = digest(extra, s)
        if checksum in hashes:
            continue
        sources.add(source)
        hashes.add(checksum)
        keep.append(s)
    extra.samples = keep
    return len(keep)
