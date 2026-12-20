"""Export a column checkpoint to FP32 ONNX and optionally LiteRT. Verify both."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn

from resistor_model.constants import BAND_COLORS
from resistor_model.models.column_reader import OUTPUTS, ColumnReader


def load_reader(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    settings = checkpoint["settings"]
    if settings.get("architecture") == "stripe_xl":
        from resistor_model.models.stripe import StripeXL

        reader = StripeXL(settings["weight"])
    elif settings.get("architecture") in ("horizontal", "horizontal_xl"):
        from resistor_model.models.horizontal import HorizontalReader, HorizontalXL

        reader = HorizontalXL() if settings["architecture"] == "horizontal_xl" else HorizontalReader()
    else:
        reader = ColumnReader(**settings)
    reader.load_state_dict(checkpoint["model"])
    return reader.eval()


class MobileWrapper(nn.Module):
    def __init__(self, reader):
        super().__init__()
        self.reader = reader

    def forward(self, image):
        result = self.reader(image.permute(0, 3, 1, 2))
        return tuple(result[name] for name in OUTPUTS)


def _verify(model, inputs, run):
    errors = dict.fromkeys(OUTPUTS, 0.0)
    with torch.no_grad():
        for image in inputs:
            ref = model(image)
            result = run(image.numpy())
            for name, expected, actual in zip(OUTPUTS, ref, result, strict=True):
                np.testing.assert_allclose(actual, expected.numpy(), atol=1e-4, rtol=1e-4)
                errors[name] = max(errors[name], float(np.abs(actual - expected.numpy()).max()))
    return errors


def export(checkpoint: Path, output: Path, lite=False, crops=()):
    import onnxruntime as ort

    output.mkdir(exist_ok=True, parents=True)
    model = MobileWrapper(load_reader(checkpoint)).eval()
    sample = torch.rand(1, 64, 256, 3, generator=torch.Generator().manual_seed(7))
    inputs = [sample, torch.zeros_like(sample)]
    for path in crops:
        bgr = cv2.imread(str(path))
        if bgr is None:
            raise ValueError(f"unreadable crop: {path}")
        rgb = cv2.cvtColor(cv2.resize(bgr, (256, 64)), cv2.COLOR_BGR2RGB)
        image = torch.from_numpy(rgb).float().unsqueeze(0) / 255.0
        inputs.extend((image, image.flip(2)))
    info = {
        "input": "image",
        "shape": list(sample.shape),
        "layout": "NHWC",
        "dtype": "float32",
        "range": [0, 1],
        "channels": "RGB",
        "labels": ["outside", "body", *BAND_COLORS],
        "direction": ["left", "right"],
        "counts": [3, 4, 5, 6],
        "outputs": list(OUTPUTS),
        "shapes": [list(t.shape) for t in model(sample)],
        "parity_inputs": len(inputs),
    }
    from resistor_model.models.horizontal import HorizontalXL
    from resistor_model.models.stripe import StripeXL

    if isinstance(model.reader, (HorizontalXL, StripeXL)):
        info["architecture"] = "horizontal_xl"
        if isinstance(model.reader, StripeXL):
            info["stripe_weight"] = model.reader.weight
        info["preprocessing"] = (
            "Tight horizontal body, resize to 256x64. Both orientations are scored internally."
        )
        info["parameters"] = sum(p.numel() for p in model.parameters())
        info["decoder"] = {"direction_weight": 0.0, "series_bonus": 0.0}
    path = output / "reader.onnx"
    torch.onnx.export(
        model, sample, path, input_names=["image"], output_names=list(OUTPUTS), opset_version=18, dynamo=False
    )
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    info["onnx_error"] = _verify(model, inputs, lambda a: session.run(list(OUTPUTS), {"image": a}))
    info["onnx_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    if lite:
        import litert_torch
        from ai_edge_litert.interpreter import Interpreter

        path = output / "reader.tflite"
        litert_torch.convert(model, (sample,)).export(str(path))
        runtime = Interpreter(model_path=str(path), num_threads=1)
        runtime.allocate_tensors()
        (inp,) = runtime.get_input_details()
        outputs = runtime.get_output_details()
        # LiteRT conversion may change tensor names/order. Shapes are unique.
        positions = [
            next(i for i, d in enumerate(outputs) if list(d["shape"]) == shape) for shape in info["shapes"]
        ]
        info["tflite_positions"] = dict(zip(OUTPUTS, positions))
        info["tflite_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()

        def run(a):
            runtime.set_tensor(inp["index"], a)
            runtime.invoke()
            return [runtime.get_tensor(outputs[i]["index"]) for i in positions]

        info["tflite_error"] = _verify(model, inputs, run)
    (output / "reader.json").write_text(json.dumps(info, indent=2) + "\n")
    return info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--lite", action="store_true")
    parser.add_argument("--crops", nargs="*", default=[], help="rectified crops for parity checks")
    args = parser.parse_args()
    print(json.dumps(export(**vars(args)), indent=2))


if __name__ == "__main__":
    main()
