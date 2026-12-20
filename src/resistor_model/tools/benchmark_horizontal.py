"""Paired FP32 mobile evaluation on aligned crops, without exporting any photos."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from resistor_model.column_decode import decode_columns
from resistor_model.constants import BAND_COLORS
from resistor_model.data.horizontal import BodyCrops
from resistor_model.decoder import _decode_one, decode_resistor
from resistor_model.evaluate_columns import _key, summarize
from resistor_model.export_columns import load_reader
from resistor_model.models.column_reader import OUTPUTS
from resistor_model.train_columns import checked_splits, peak_colors


class Mobile:
    def __init__(self, path):
        from ai_edge_litert.interpreter import Interpreter

        info = json.loads((path / "reader.json").read_text())
        model = (path / "reader.tflite").read_bytes()
        if hashlib.sha256(model).hexdigest() != info["tflite_sha256"]:
            raise ValueError(f"{path}: model and metadata do not match")
        self.runtime = Interpreter(model_content=model, num_threads=1)
        self.runtime.allocate_tensors()
        self.image = self.runtime.get_input_details()[0]["index"]
        details = self.runtime.get_output_details()
        self.outputs = [details[info["tflite_positions"][k]]["index"] for k in OUTPUTS]

    def __call__(self, image):
        self.runtime.set_tensor(self.image, image.permute(1, 2, 0).numpy()[None])
        self.runtime.invoke()
        return [self.runtime.get_tensor(i)[0] for i in self.outputs]


def paired(groups, delta):
    """Sample whole capture groups with replacement, keeping the per-image estimand."""
    _, indices = np.unique(groups, return_inverse=True)
    total = np.bincount(indices, weights=delta)
    counts = np.bincount(indices)
    sample = np.random.default_rng(42).integers(len(total), size=(10000, len(total)))
    boot = total[sample].sum(1) / counts[sample].sum(1)
    return {
        "groups": len(counts),
        "gained": int((delta > 0).sum()),
        "lost": int((delta < 0).sum()),
        "difference_pp": 100 * delta.mean(),
        "ci95_pp": np.percentile(100 * boot, [2.5, 97.5]).tolist(),
    }


def _colors(labels):
    return tuple(BAND_COLORS[j] for j in labels if j >= 0)


def _selection(rows, first):
    counts = Counter()
    for (truth, _, scan), start in zip(rows, first, strict=True):
        counts[scan.recommendation] += 1
        if scan.strict_recommendation == "review_value":
            counts["strict_review"] += 1
        if scan.sequence_support >= 0.5:
            counts["supported"] += 1
            counts["supported_exact"] += int(truth == scan.colors)
        # Recovered labels use the orientation disambiguated by the source
        # nominal value. An unknown start is scored only if both ends agree.
        if start is None:
            result = decode_resistor(list(truth))
        else:
            result = _decode_one(list(truth if start == 0 else truth[::-1]))
        if not result.valid:
            continue
        counts["scorable"] += 1
        expected = _key(result)
        options = [_key(r) for r in scan.readings]
        tied = len(options) > 1 and np.isclose(scan.readings[0].share, scan.readings[1].share)
        correct = expected in options[:1] and not tied
        counts["correct_first"] += int(correct)
        counts["correct_top3"] += int(expected in options)
        if scan.recommendation == "review_value":
            counts["review_scorable"] += 1
            counts["review_correct"] += int(correct)
            if scan.strict_recommendation == "review_value":
                counts["strict_scorable"] += 1
                counts["strict_correct"] += int(correct)
    return dict(counts)


@torch.inference_mode()
def benchmark(data, compact, xl):
    if not len(data):
        raise ValueError("Empty split")
    models = {k: Mobile(path) for k, path in [("compact", compact), ("xl", xl)]}
    reader = load_reader(xl / "best.pt").to(memory_format=torch.channels_last)
    rows = {k: [] for k in models}
    errors = {k: 0.0 for k in OUTPUTS}
    mismatch = Counter()
    for batch in DataLoader(data, 8):
        images = batch["image"]
        reference = reader(images.contiguous(memory_format=torch.channels_last))
        for i, image in enumerate(images):
            truth = _colors(batch["colors"][i])
            for name, mobile in models.items():
                y = mobile(image)
                out = {k: torch.from_numpy(a[None]) for k, a in zip(OUTPUTS, y, strict=True)}
                scan = decode_columns(*y)
                rows[name].append((truth, _colors(peak_colors(out)[0]), scan))
                if name == "xl":
                    ref = [reference[k][i].numpy() for k in OUTPUTS]
                    for k, a, b in zip(OUTPUTS, y, ref, strict=True):
                        errors[k] = max(errors[k], float(abs(a - b).max()))
                    expected = decode_columns(*ref)
                    mismatch["colors"] += int(expected.colors != scan.colors)
                    mismatch["review"] += int(expected.recommendation != scan.recommendation)
                    mismatch["top3"] += int(
                        [_key(r) for r in expected.readings] != [_key(r) for r in scan.readings]
                    )
    first = [r.resistor.first_band_index for r in data.samples]
    groups = [r.session_id or r.image for r in data.samples]
    exact = {k: np.array([t == s.colors for t, _, s in v], int) for k, v in rows.items()}
    return {
        **{k: dict(**summarize(v), selection=_selection(v, first)) for k, v in rows.items()},
        "paired": paired(groups, exact["xl"] - exact["compact"]),
        "xl_tflite_vs_pytorch": {"mismatch": dict(mismatch), "max_logit_error": errors},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/rres-v4"))
    parser.add_argument("--photos", type=Path)
    parser.add_argument("--compact", type=Path, default=Path("runs/real"))
    parser.add_argument("--xl", type=Path, default=Path("runs/xl"))
    parser.add_argument(
        "--compare-stripe", action="store_true", help="label the two input readers xl_v1 and stripe_xl"
    )
    parser.add_argument("--split", choices=["val", "test"], default="val")
    args = parser.parse_args()
    ids = checked_splits(args.root)[args.split]
    datasets = {
        mode: BodyCrops(args.root / "manifest.jsonl", allowed_resistor_ids=ids, mode=mode)
        for mode in ("body", "legacy")
    }
    if args.photos:
        datasets["direct"] = BodyCrops(args.photos, mode="direct", split=args.split)
    report = {}
    for mode, data in datasets.items():
        report[mode] = benchmark(data, args.compact, args.xl)
        print(mode, len(data), {k: report[mode][k]["interval_exact"] for k in ("compact", "xl")}, flush=True)
    if args.compare_stripe:
        for row in report.values():
            row["xl_v1"] = row.pop("compact")
            row["stripe_xl"] = row.pop("xl")
            row["stripe_tflite_vs_pytorch"] = row.pop("xl_tflite_vs_pytorch")
    (args.xl / f"{args.split}.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
