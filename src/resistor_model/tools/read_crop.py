"""Run an exported LiteRT column reader on horizontal body crops."""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from resistor_model.column_decode import decode_columns


def run(model_dir: Path, images: list[Path], repeat=1, strict=False):
    from ai_edge_litert.interpreter import Interpreter

    info = json.loads((model_dir / "reader.json").read_text())
    model = (model_dir / "reader.tflite").read_bytes()
    if hashlib.sha256(model).hexdigest() != info["tflite_sha256"]:
        raise ValueError("model and metadata do not match")
    interpreter = Interpreter(model_content=model, num_threads=1)
    interpreter.allocate_tensors()
    (image,) = interpreter.get_input_details()
    outputs = interpreter.get_output_details()
    positions = info["tflite_positions"]
    for path in images:
        bgr = cv2.imread(str(path))
        if bgr is None:
            raise ValueError(f"unreadable crop: {path}")
        rgb = cv2.cvtColor(cv2.resize(bgr, (256, 64)), cv2.COLOR_BGR2RGB)
        interpreter.set_tensor(image["index"], rgb[None].astype(np.float32) / 255.0)
        interpreter.invoke()
        timings = []
        for _ in range(repeat - 1):
            start = perf_counter()
            interpreter.invoke()
            timings.append(1000 * (perf_counter() - start))
        logits = [interpreter.get_tensor(outputs[positions[k]]["index"])[0] for k in info["outputs"]]
        scan = decode_columns(*logits)
        row = {"file": str(path), "ambiguous": scan.ambiguous, **asdict(scan)}
        if info.get("architecture") == "horizontal_xl":
            row["recommendation"] = scan.strict_recommendation if strict else scan.recommendation
        if timings:
            row["warm_invoke_ms_p50_p95"] = np.percentile(timings, [50, 95]).tolist()
        yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument(
        "--strict", action="store_true", help="XL only, require top share above 0.9 for review"
    )
    parser.add_argument("--repeat", type=int, default=1, help="include one warmup, time subsequent invokes")
    parser.add_argument("images", type=Path, nargs="+")
    for result in run(**vars(parser.parse_args())):
        print(json.dumps(result))


if __name__ == "__main__":
    main()
