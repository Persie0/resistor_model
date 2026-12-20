import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from resistor_model.constants import COLOR_TO_INDEX
from resistor_model.data.columns import IGNORE, ColumnDataset
from resistor_model.data.schema import load_manifest, write_manifest
from resistor_model.decoder import _decode_one
from resistor_model.tools.render_resistors import (
    export_mesh,
    generate,
    render,
    sample_part,
)
from resistor_model.train_columns import checked_splits

CODE = ["brown", "black", "black", "red", "brown", "red"]


def test_render_deterministic_and_aligned(tmp_path: Path):
    a, b = tmp_path / "a", tmp_path / "b"
    for path in (a, b):
        generate(
            path, 3, 83, colors=CODE, body=(81, 170, 223), angle=36.0, tilt=5.0, damage=0.8, background="wood"
        )
    for f in a.iterdir():
        assert f.read_bytes() == (b / f.name).read_bytes()
    with pytest.raises(FileExistsError):
        generate(a, 2, 1)
    records = load_manifest(a / "manifest.jsonl")
    write_manifest(records, tmp_path / "roundtrip.jsonl")
    assert load_manifest(tmp_path / "roundtrip.jsonl") == records
    for line in (a / "manifest.jsonl").read_text().splitlines():
        row = json.loads(line)
        ids = cv2.imread(str(a / row["mask"]), cv2.IMREAD_UNCHANGED)
        assert ids.shape == (240, 384)
        assert row["split"] == "train"
        assert set(np.unique(ids)) == set(range(8))
        for i, band in enumerate(row["resistors"][0]["bands"]):
            y, x = np.where(ids == i + 2)
            assert band["bbox"] == [x.min(), y.min(), x.max() + 1, y.max() + 1]
            assert band["color"] == CODE[i]
    ds = ColumnDataset(a / "manifest.jsonl")
    s = ds[0]
    assert s["dir"] == 0 and s["cnt"] == 3
    assert s["ctr"].eq(1).sum() == 6
    assert s["colors"].tolist() == [COLOR_TO_INDEX[c] for c in CODE]
    assert s["seg"].eq(IGNORE).any()
    assert s["seg"].eq(0).any() and s["seg"].eq(1).any()
    # Rotating an axis-aligned box back would turn a ring into a broad blob.
    _, bands, _ = ds._crop(0)
    assert max(b["bbox"][2] - b["bbox"][0] for b in bands) < 30


def test_known_first_band_tracks_reversal(tmp_path):
    generate(tmp_path, 1, 21, angle=180.0, tilt=0.0, colors=CODE)
    ds = ColumnDataset(tmp_path / "manifest.jsonl", train=True, hflip_prob=1.0, vflip_prob=1.0)
    ds.jitter_strength = 0.0
    assert ds[0]["dir"] == 0
    ds.hflip_prob = 0.0
    reversed_sample = ds[0]
    assert reversed_sample["dir"] == 1
    assert reversed_sample["colors"].tolist() == [COLOR_TO_INDEX[c] for c in reversed(CODE)]
    assert ColumnDataset(tmp_path / "manifest.jsonl", split="val").samples == []


def test_codes_coverage_and_no_clipping():
    rng = np.random.default_rng(42)
    parts = [sample_part(rng) for _ in range(250)]
    assert {len(p.colors) for p in parts} == {3, 4, 5, 6}
    assert {c for part in parts for c in part.colors} == set(COLOR_TO_INDEX)
    for part in parts:
        assert _decode_one(list(part.colors)).valid
        assert part.colors[0] != "black"
        assert np.all(np.diff(np.array(part.edges).flatten()) > 0)
    for angle in [-155, -90, -15, 0, 40, 120]:
        _, mask, ann, _ = render(sample_part(rng, CODE, radius=0.45), rng, angle=angle, tilt=-12, scale=0.95)
        assert not mask[[0, -1]].any() and not mask[:, [0, -1]].any()
        assert len(ann["bands"]) == 6
    with pytest.raises(ValueError):
        sample_part(rng, ["silver", "brown", "red"])


def test_refuse_train_leakage(tmp_path):
    generate(tmp_path, 2, 2)
    manifest = tmp_path / "manifest.jsonl"
    rows = [json.loads(line) for line in manifest.read_text().splitlines()]
    rid = [r["resistors"][0]["id"] for r in rows]
    splits = tmp_path / "splits.json"
    splits.write_text(json.dumps({"train": rid[:1], "val": rid[1:]}))
    with pytest.raises(ValueError, match="use --synthetic"):
        checked_splits(tmp_path)
    for i, row in enumerate(rows):
        row["session_id"] = "same"
        row["split"] = None
        row["resistors"][0]["id"] = str(i)
    manifest.write_text("\n".join(map(json.dumps, rows)))
    splits.write_text(json.dumps({"train": ["0"], "val": ["1"]}))
    with pytest.raises(ValueError, match="crosses splits"):
        checked_splits(tmp_path)


def test_mesh_matches_part(tmp_path):
    trimesh = pytest.importorskip("trimesh")
    part = sample_part(np.random.default_rng(5), CODE)
    export_mesh(part, tmp_path / "part.glb")
    scene = trimesh.load(str(tmp_path / "part.glb"), force="scene")
    assert len(scene.geometry) == 9
    for i, (left, right) in enumerate(part.edges):
        m = scene.geometry[f"{i + 1}_{part.colors[i]}"]
        np.testing.assert_allclose(m.bounds[:, 0], [left, right], atol=1e-6)
