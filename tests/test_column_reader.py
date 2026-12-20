import json

import numpy as np
import pytest
import torch

from resistor_model.column_decode import decode_columns
from resistor_model.constants import COLOR_TO_INDEX
from resistor_model.data.columns import ColumnDataset
from resistor_model.export_columns import export
from resistor_model.models.column_reader import OUTPUTS, ColumnReader
from resistor_model.tools.render_resistors import generate
from resistor_model.train_columns import peak_colors, reader_loss


@pytest.mark.parametrize("compact", [False, True])
def test_model_training_and_masked_direction(tmp_path, compact):
    generate(tmp_path, 2, seed=3)
    path = tmp_path / "manifest.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    for row in rows:
        del row["resistors"][0]["first_band_index"]
    path.write_text("\n".join(map(json.dumps, rows)))
    ds = ColumnDataset(path, train=True, two_views=True)
    b = next(iter(torch.utils.data.DataLoader(ds, batch_size=2)))
    assert (b["dir"] == -100).all()
    m = ColumnReader(compact=compact)
    features = m.cnn(b["image"])
    assert features.shape == (2, 64 if compact else 128, 4, 128)
    out = m(b["image"])
    assert tuple(out.keys()) == OUTPUTS
    assert [v.shape for v in out.values()] == [(2, 128, 14), (2, 128), (2, 2), (2, 4)]
    loss = reader_loss(out, b, m(b["image_view2"]))
    loss.backward()
    assert torch.isfinite(loss)
    assert m.direction.weight.grad.abs().sum() == 0
    assert m.pool.score.weight.grad.abs().sum() > 0
    assert m.ctr.weight.grad.abs().sum() > 0


def _logits(colors, centers=None):
    centers = centers if centers is not None else list(range(12, 12 + 18 * len(colors), 18))
    seg = np.full((128, 14), -12.0)
    seg[:, 1] = 12.0
    ctr = np.full(128, -12.0)
    cnt = np.full(4, -12.0)
    cnt[max(0, len(colors) - 3)] = 12.0
    for p, c in zip(centers, colors):
        seg[p - 3 : p + 4, 1] = -12.0
        seg[p - 3 : p + 4, COLOR_TO_INDEX[c] + 2] = 12.0
        ctr[p] = 8.0
    return seg, ctr, np.zeros(2), cnt


@pytest.mark.parametrize(
    "colors,ohms,tolerance,tempco",
    [
        (["yellow", "violet", "orange"], 47000.0, 20.0, None),
        (["brown", "black", "red", "gold"], 1000.0, 5.0, None),
        (["silver", "gold", "black", "red"], 2.0, 10.0, None),
        (["brown", "black", "black", "red", "gold"], 10000.0, 5.0, None),
        (["brown", "black", "black", "silver", "brown", "red"], 1.0, 1.0, 50.0),
    ],
)
def test_electrical_tuples(colors, ohms, tolerance, tempco):
    logits = _logits(colors)
    scan = decode_columns(*logits)
    assert scan.colors == tuple(colors)
    assert (ohms, tolerance, tempco) in [(r.ohms, r.tolerance_percent, r.tempco_ppm) for r in scan.readings]
    out = {k: torch.tensor(v)[None] for k, v in zip(OUTPUTS, logits)}
    assert peak_colors(out)[0, : len(colors)].tolist() == [COLOR_TO_INDEX[c] for c in colors]


def test_both_directions_and_merged_equal_outcome():
    seg, ctr, _, cnt = _logits(["brown", "black", "red", "brown"])
    logits = seg, ctr, np.array([-3.0, 3.0]), cnt
    neutral = decode_columns(*logits)
    assert neutral.ambiguous
    assert len(neutral.readings) == 2 and neutral.readings[0].share == pytest.approx(0.5)
    learned = decode_columns(*logits, direction_weight=1.0)
    assert learned.readings[0].ohms == 12.0 and learned.readings[0].share > 0.99
    palindrome = decode_columns(*_logits(["brown", "black", "black", "brown"]))
    assert not palindrome.ambiguous
    assert len(palindrome.readings) == 1
    assert palindrome.readings[0].share == pytest.approx(1.0)


def test_missing_peak_clipped_evidence_and_no_gap():
    seg, ctr, d, cnt = _logits(["red", "red", "orange", "gold"])
    ctr[30] = -12.0
    # An isolated color run is evidence, an empty body region is not.
    assert decode_columns(seg, ctr, d, cnt).colors == ("red", "red", "orange", "gold")
    ctr[30] = 8.0
    seg[12:31] = seg[12]
    assert decode_columns(seg, ctr, d, cnt).colors == ("red", "orange", "gold")
    seg[:] = -12.0
    seg[:, 1] = 12.0
    assert not decode_columns(seg, ctr, d, cnt).readings
    black = _logits(["black"])
    assert not decode_columns(*black).readings
    assert decode_columns(*black, allow_zero=True).readings[0].ohms == 0.0


def test_export_parity(tmp_path):
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    m = ColumnReader(compact=True)
    path = tmp_path / "m.pt"
    torch.save({"model": m.state_dict(), "settings": {"compact": True}}, path)
    info = export(path, tmp_path)
    assert max(info["onnx_error"].values()) < 1e-4
    assert info["shape"] == [1, 64, 256, 3]
