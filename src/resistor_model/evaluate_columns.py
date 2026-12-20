"""Evaluate the spatial control, gap-aware reader and selective electrical output."""

from __future__ import annotations

import argparse
import json
from itertools import pairwise, zip_longest
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from resistor_model.column_decode import decode_columns
from resistor_model.constants import BAND_COLORS, COLOR_TO_INDEX
from resistor_model.data.columns import ColumnDataset
from resistor_model.data.horizontal import BodyCrops
from resistor_model.decoder import decode_resistor
from resistor_model.export_columns import load_reader
from resistor_model.models.column_reader import OUTPUTS
from resistor_model.train_columns import checked_splits, peak_colors


def _key(result):
    return round(result.ohms, 8), result.tolerance_percent, result.tempco_ppm


def summarize(rows):
    n = len(rows)
    confusion = np.zeros((13, 13), dtype=int)
    repeats = repeat_exact = exact = count = peaks = ambiguous = 0
    eligible = []
    for truth, control, scan in rows:
        for a, b in zip_longest(truth, scan.colors):
            confusion[COLOR_TO_INDEX.get(a, 12), COLOR_TO_INDEX.get(b, 12)] += 1
        repeated = any(c == d for c, d in pairwise(truth))
        repeats += repeated
        repeat_exact += repeated and scan.colors == truth
        exact += scan.colors == truth
        count += len(scan.colors) == len(truth)
        peaks += control == truth
        result = decode_resistor(list(truth))
        ambiguous += result.ambiguous
        if result.valid:
            options = [_key(r) for r in scan.readings]
            expected = _key(result)
            share = scan.readings[0].share if options else 0.0
            tied = len(options) >= 2 and np.isclose(share, scan.readings[1].share)
            correct = bool(expected in options[:1] and not tied)
            eligible.append((correct, expected in options, 0.0 if tied else share, scan.retained_mass))
    # Do not dereference a tied top-1 as an accepted result. Mass is measured
    # before the optional prior, and one legal direction often has ~0.5 mass.
    curve = []
    for threshold in (0.5, 0.7, 0.8, 0.9, 0.95, 0.99):
        accepted = [ok for ok, _, share, mass in eligible if share > threshold and mass >= 0.2]
        wrong = len(accepted) - sum(accepted)
        curve.append(
            {
                "share_above": threshold,
                "accepted": len(accepted),
                "wrong": wrong,
                "coverage": len(accepted) / len(eligible) if eligible else None,
                "wrong_per_accepted": wrong / len(accepted) if accepted else None,
                "wrong_per_eligible": wrong / len(eligible) if eligible else None,
            }
        )
    return {
        "n": n,
        "control_exact": peaks,
        "interval_exact": exact,
        "interval_count": count,
        "repeated": repeats,
        "repeat_exact": repeat_exact,
        "ambiguous_labels": ambiguous,
        "eligible": len(eligible),
        "tuple_top1": sum(r[0] for r in eligible),
        "tuple_top3": sum(r[1] for r in eligible),
        "curve": curve,
        "confusion_labels": BAND_COLORS + ["absent"],
        "confusion": confusion.tolist(),
    }


@torch.inference_mode()
def evaluate(
    root,
    checkpoint,
    split="val",
    mirror=False,
    series_bonus=0.0,
    direction_weight=0.0,
    body_only=False,
    photos=None,
):
    reader = load_reader(checkpoint)
    if photos:
        data = BodyCrops(photos, mode="direct", split=split)
    else:
        ids = checked_splits(root)
        kwargs = {"allowed_resistor_ids": ids[split]}
        path = root / "manifest.jsonl"
        data = BodyCrops(path, mode="body", **kwargs) if body_only else ColumnDataset(path, **kwargs)
    if not data:
        raise ValueError(f"No data in {split}")
    rows = []
    for batch in DataLoader(data, 32):
        out = reader(batch["image"])
        if mirror:
            reverse = reader(batch["image"].flip(-1))
            for name in OUTPUTS:
                other = reverse[name] if name == "cnt" else reverse[name].flip(1)
                out[name] = (out[name] + other) * 0.5
        predictions = peak_colors(out)
        for i, labels in enumerate(batch["colors"]):
            truth = tuple(BAND_COLORS[j] for j in labels if j >= 0)
            control = tuple(BAND_COLORS[j] for j in predictions[i] if j >= 0)
            scan = decode_columns(
                *(out[k][i].numpy() for k in OUTPUTS),
                series_bonus=series_bonus,
                direction_weight=direction_weight,
            )
            rows.append((truth, control, scan))
    return dict(
        split=split,
        framing="direct" if photos else "body" if body_only else "legacy",
        mirror=mirror,
        series_bonus=series_bonus,
        direction_weight=direction_weight,
        **summarize(rows),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", choices=["val", "test"], default="val")
    framing = parser.add_mutually_exclusive_group()
    framing.add_argument("--body-only", action="store_true", help="Tight body crops from annotated bodies")
    framing.add_argument("--photos", type=Path, help="Pre-aligned crop manifest with explicit splits")
    parser.add_argument("--mirror", action="store_true")
    parser.add_argument("--series-bonus", type=float, default=0.0)
    parser.add_argument("--direction-weight", type=float, default=0.0)
    args = vars(parser.parse_args())
    output = args.pop("output")
    report = evaluate(**args)
    output.parent.mkdir(exist_ok=True, parents=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(
        json.dumps({k: v for k, v in report.items() if k not in ("curve", "confusion", "confusion_labels")})
    )


if __name__ == "__main__":
    main()
