"""Measure single-thread FP32 invoke time on the same host, outside the scanner."""

import argparse
import json
from pathlib import Path
from time import perf_counter_ns

import numpy as np
from ai_edge_litert.interpreter import Interpreter


def benchmark(path):
    model = Interpreter(model_path=str(path), num_threads=1)
    model.allocate_tensors()
    (image,) = model.get_input_details()
    rng = np.random.default_rng(42)
    model.set_tensor(image["index"], rng.random(image["shape"], dtype=np.float32))
    for _ in range(5):
        model.invoke()
    samples = []
    for _ in range(60):
        start = perf_counter_ns()
        model.invoke()
        samples.append((perf_counter_ns() - start) / 1e6)
    return {
        "bytes": path.stat().st_size,
        "input": image["shape"].tolist(),
        "p50_p95_ms": np.percentile(samples, [50, 95]).tolist(),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("models", type=Path, nargs="+")
    args = p.parse_args()
    print(json.dumps({path.parent.name + "/" + path.name: benchmark(path) for path in args.models}, indent=2))
