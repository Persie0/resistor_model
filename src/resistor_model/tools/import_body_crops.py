"""Recover weak 1-D labels from already horizontal good_cropped photographs."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import re
from collections import Counter
from pathlib import Path

import cv2

from resistor_model.decoder import _decode_one

# The legacy YAML declares 10 classes but enumerates 11. The ID order also
# appears in the source dataset's code/fix_boxed.py.
COLORS = ["black", "blue", "brown", "gold", "green", "gray", "orange", "red", "violet", "white", "yellow"]
STAMP = re.compile(r"20\d{12}_\d+")
NOMINAL = re.compile(r"(\d+(?:\.\d+)?)([kMG]?)Ω ±(\d+(?:\.\d+)?)%")


def parse_columns(label):
    """Ignore invalid vertical coordinates. Require plausible, separated x ranges."""
    match = NOMINAL.match(label.name)
    if not match:
        return None
    scale = {"": 1, "k": 1e3, "M": 1e6, "G": 1e9}[match[2]]
    ohms, tol = float(match[1]) * scale, float(match[3])
    columns = []
    for row in label.read_text().splitlines():
        if not row.strip():
            continue
        try:
            c, x, _, w, _ = row.split()
            index, x, w = int(c), float(x), float(w)
        except ValueError:
            return None
        if not (
            0 <= index < len(COLORS) and 0.025 < x < 0.975 and 0.022 < w < 0.17 and w / 2 <= x <= 1 - w / 2
        ):
            return None
        columns.append((x, w, COLORS[index]))
    columns.sort()
    if not 3 <= len(columns) <= 6 or any(b[0] - a[0] < 0.065 for a, b in itertools.pairwise(columns)):
        return None
    colors = [item[2] for item in columns]
    matches = []
    for seq, index in [(colors, 0), (colors[::-1], len(colors) - 1)]:
        result = _decode_one(seq)
        if (
            seq[0] != "black"
            and result.valid
            and math.isclose(result.ohms, ohms)
            and result.tolerance_percent == tol
        ):
            matches.append(index)
    if not matches:
        return None
    return columns, matches[0] if len(matches) == 1 else None


def prepare(root, reference, output):
    stamps = set(STAMP.findall(reference.read_text()))
    seen = set()
    for line in reference.read_text().splitlines():
        path = reference.parent / json.loads(line)["image"]
        seen.add(hashlib.sha256(path.read_bytes()).hexdigest())
    counts = Counter()
    output.parent.mkdir(exist_ok=True, parents=True)
    with output.open("x") as f:
        for label in sorted(root.rglob("*.txt")):
            counts["inspected"] += 1
            parsed = parse_columns(label)
            path = label.with_suffix(".jpg")
            if parsed is None or not path.is_file() or stamps.intersection(STAMP.findall(label.name)):
                continue
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if digest in seen:
                continue
            seen.add(digest)
            img = cv2.imread(str(path))
            if img is None or img.shape[0] >= img.shape[1]:
                continue
            h, w = img.shape[:2]
            columns, first = parsed
            # The vertical span describes a column, never a detection box.
            bands = [
                {"color": color, "bbox": [(x - bw / 2) * w, 0, (x + bw / 2) * w, h]}
                for x, bw, color in columns
            ]
            family = hashlib.sha256(label.parent.name.encode()).hexdigest()
            fold = int(family[:8], 16) % 10
            split = "test" if fold == 0 else "val" if fold == 1 else "train"
            counts[split] += 1
            part = {"id": digest, "bands": bands, "bbox": [0, 0, w - 1, h - 1], "first_band_index": first}
            row = {"image": str(path.resolve()), "session_id": family, "split": split, "resistors": [part]}
            f.write(json.dumps(row) + "\n")
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    print(prepare(**vars(parser.parse_args())))


if __name__ == "__main__":
    main()
