"""Cache frozen V2 predictions for paired decoder and subpixel shift experiments."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from resistor_model.column_decode import decode_columns
from resistor_model.constants import BAND_COLORS
from resistor_model.data.dataset import ResistorBandDataset


def score_cache(cache):
    """Compare frozen slots to the same gap decoder, with V2 slots as peaks."""
    n = cache["count_logits"].argmax(-1)
    pred = np.where(np.arange(6) < n[..., None], cache["slot_color_logits"].argmax(-1), -100)
    truth = cache["target"][0]
    repeated = ((truth[:, :-1] == truth[:, 1:]) & (truth[:, 1:] >= 0)).any(1)
    exact = (pred == truth).all(-1)
    # V2 has a single background channel and no orientation or heatmap.
    # Average adjacent columns, then seed sparse peaks from the existence head.
    dense = cache["dense_logits"][0].reshape(len(truth), 128, 2, 13).mean(2)
    seg = np.concatenate((np.full_like(dense[:, :, :1], -100.0), dense[:, :, -1:], dense[:, :, :-1]), -1)
    centers = (128 * cache["slot_center"][0]).astype(int).clip(0, 127)
    logits = cache["slot_exist_logits"][0]
    counts = cache["count_logits"][0, :, 3:]
    alternative = []
    for i, labels in enumerate(truth):
        heat = np.full(128, -15.0)
        np.maximum.at(heat, centers[i], logits[i])
        result = decode_columns(seg[i], heat, np.zeros(2), counts[i])
        alternative.append(tuple(BAND_COLORS[j] for j in labels if j >= 0) == result.colors)
    return {
        "sha256": str(cache["sha256"]),
        "samples": len(truth),
        "shifts": list(map(float, cache["shifts"])),
        "exact": exact.sum(1).tolist(),
        "repeats": int(repeated.sum()),
        "exact_repeats": exact[:, repeated].sum(1).tolist(),
        "changed": int((pred != pred[:1]).any(axis=(0, 2)).sum()),
        "interval_exact": sum(alternative),
        "interval_repeats": int(np.sum(repeated & alternative)),
    }


def main():
    from ai_edge_litert.interpreter import Interpreter

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--split", choices=["val", "test"], default="val")
    args = p.parse_args()
    digest = hashlib.sha256(args.model.read_bytes()).hexdigest()
    interpreter = Interpreter(model_path=str(args.model), num_threads=3)
    interpreter.allocate_tensors()
    (image,) = interpreter.get_input_details()
    outputs = interpreter.get_output_details()
    ids = set(json.loads((args.root / "splits.json").read_text())[args.split])
    shifts = (0.0, -0.5, 0.5)
    predictions = []
    for shift in shifts:
        ds = ResistorBandDataset(
            args.root / "manifest.jsonl",
            allowed_resistor_ids=ids,
            output_size=(128, 768),
            source_shift_px=shift,
        )
        rows = []
        for sample in ds:
            tensor = sample["image"].permute(1, 2, 0).numpy()[None]
            interpreter.set_tensor(image["index"], tensor)
            interpreter.invoke()
            row = {d["name"]: interpreter.get_tensor(d["index"])[0] for d in outputs}
            row["target"] = sample["slot_colors"].numpy()
            rows.append(row)
        predictions.append({k: np.stack([r[k] for r in rows]) for k in rows[0]})
    cache = {k: np.stack([d[k] for d in predictions]) for k in predictions[0]}
    args.output.parent.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(args.output, **cache, sha256=digest, shifts=shifts)
    print(json.dumps(score_cache({**cache, "sha256": digest, "shifts": shifts})))


if __name__ == "__main__":
    main()
