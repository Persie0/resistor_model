"""Pack only the released code, documentation and model artifacts."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo


def bundle(path, stripe=False):
    assets = Path("generated/stripe-xl" if stripe else "generated/horizontal-xl")
    info = json.loads((assets / "reader.json").read_text())
    for fmt in ("onnx", "tflite"):
        digest = hashlib.sha256((assets / f"reader.{fmt}").read_bytes()).hexdigest()
        if digest != info[fmt + "_sha256"]:
            raise ValueError(f"{fmt} and reader.json do not match")
    sources = (
        subprocess.check_output(
            ["git", "ls-files", "src", "pyproject.toml", "docs/column_reader.md", "tests/test_horizontal.py"]
        )
        .decode()
        .splitlines()
    )
    files = {f: Path(f) for f in sources}
    for name in (
        "reader.tflite",
        "reader.onnx",
        "reader.json",
        "best.pt",
        "latency.json",
        "test.json",
        "paint.json" if stripe else "v2-test.json",
        "val.json",
    ):
        files["runs/xl/" + name] = assets / name
    files["README.md"] = assets / "results.md"
    files["benchmark.py"] = Path("generated/horizontal-xl/training/benchmark.py")
    if stripe:
        files["tests/test_stripe.py"] = Path("tests/test_stripe.py")
        for run in ("stripe", "rendered", "phone"):
            for ext in ("jsonl", "pt"):
                name = f"training/{run}.{ext}"
                files[name] = assets / name
    else:
        files["compare_v2.py"] = assets / "training/compare_v2.py"
        for run in ("xa", "xb"):
            for name in ("metrics.jsonl", "settings.json"):
                files[f"runs/{run}/{name}"] = assets / "training" / run / name
    with ZipFile(path, "w") as archive:
        for name, source in sorted(files.items()):
            entry = ZipInfo(("stripe-xl/" if stripe else "horizontal-xl/") + name)
            entry.external_attr = 0o100644 << 16
            archive.writestr(entry, source.read_bytes(), compress_type=ZIP_DEFLATED, compresslevel=6)
    with ZipFile(path) as archive:
        if archive.testzip():
            raise ValueError("Bundle failed CRC validation")


if __name__ == "__main__":
    bundle(Path(sys.argv[1]), "--stripe" in sys.argv)
