"""Score frozen V2 at native resolution on the same aligned test frames."""

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from ai_edge_litert.interpreter import Interpreter

from resistor_model.data.dataset import ResistorBandDataset
from resistor_model.train_columns import checked_splits


def score(runtime, data, mode):
    inp = runtime.get_input_details()[0]["index"]
    outputs = {d["name"]: d["index"] for d in runtime.get_output_details()}
    exact = count = 0
    for sample in data:
        if mode == "direct":
            bgr = cv2.imread(sample["image_path"])
            if bgr is None:
                raise FileNotFoundError(sample["image_path"])
            rgb = cv2.resize(bgr, (768, 128))[:, :, ::-1].astype(np.float32) / 255
        else:
            rgb = sample["image"].permute(1, 2, 0).numpy()
            # Undo the 5% and 8% standard body margins at V2 resolution.
            matrix = np.float32([[1.1, 0, -0.1 * 383.5], [0, 1.16, -0.16 * 63.5]])
            rgb = cv2.warpAffine(rgb, matrix, (768, 128), borderMode=cv2.BORDER_REPLICATE)
        runtime.set_tensor(inp, rgb[None])
        runtime.invoke()
        n = runtime.get_tensor(outputs["count_logits"])[0].argmax()
        slots = runtime.get_tensor(outputs["slot_color_logits"])[0].argmax(-1)
        truth = sample["slot_colors"].numpy()
        count += int(n == (truth >= 0).sum())
        exact += int(np.array_equal(np.where(np.arange(6) < n, slots, -100), truth))
    return {"n": len(data), "count": count, "exact": exact}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/rres-v4"))
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--photos", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    ids = checked_splits(args.root)["test"]
    body = ResistorBandDataset(args.root / "manifest.jsonl", allowed_resistor_ids=ids)
    body.samples = [s for s in body.samples if s.resistor.bbox or s.resistor.polygon]
    direct = ResistorBandDataset(args.photos, split="test")
    runtime = Interpreter(model_path=str(args.model), num_threads=1)
    runtime.allocate_tensors()
    results = {"sha256": hashlib.sha256(args.model.read_bytes()).hexdigest()}
    for mode, data in [("body", body), ("direct", direct)]:
        results[mode] = score(runtime, data, mode)
        print(mode, results[mode], flush=True)
    args.output.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
