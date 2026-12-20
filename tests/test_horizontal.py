import json

import cv2
import numpy as np
import pytest
import torch

from resistor_model.constants import COLOR_TO_INDEX
from resistor_model.data.horizontal import BodyCrops, filter_extra
from resistor_model.export_columns import export, load_reader
from resistor_model.models.column_reader import OUTPUTS
from resistor_model.models.horizontal import HorizontalReader, HorizontalXL
from resistor_model.tools.import_body_crops import parse_columns, prepare
from resistor_model.train_horizontal import center_color_loss, combine


def test_horizontal_warm_start_and_gradient():
    model = HorizontalReader().eval()
    x = torch.rand(2, 3, 64, 256)
    result = model(x)
    assert tuple(result) == OUTPUTS
    for key, base in model.local(x).items():
        torch.testing.assert_close(result[key], base)
    result["seg"].sum().backward()
    assert model.update[-1].weight.grad.abs().sum() > 0
    # The zero-initialized residual blocks the context gradient on step one.
    with torch.no_grad():
        model.update[-1].weight.normal_(std=0.01)
    model(x)["seg"].square().mean().backward()
    assert model.pack.weight.grad.abs().sum() > 0
    assert model.detail[0].weight.grad.abs().sum() > 0


@torch.no_grad()
def test_xl_is_mirror_equivariant_and_batch_independent():
    reader = HorizontalXL().eval()
    x = torch.rand(2, 3, 64, 256)
    both = reader(x)
    flipped = reader(x.flip(-1))
    first = reader(x[:1])
    assert tuple(both) == OUTPUTS
    for name in OUTPUTS:
        expected = both[name] if name == "cnt" else both[name].flip(1)
        torch.testing.assert_close(expected, flipped[name], atol=2e-5, rtol=2e-5)
        torch.testing.assert_close(both[name][:1], first[name], atol=2e-5, rtol=2e-5)


def test_center_color_loss_masks_collisions():
    seg = torch.randn(2, 128, 14, requires_grad=True)
    truth = torch.tensor([[2, 2, 3, -100, -100, -100]] * 2)
    heat = torch.zeros(2, 128)
    heat[:, [5, 14, 36]] = 1
    heat[1, 14] = 0
    loss = center_color_loss({"seg": seg}, {"colors": truth, "ctr": heat})
    loss.backward()
    assert torch.isfinite(loss)
    assert seg.grad[1].abs().sum() == 0
    assert seg.grad[0, :, :2].abs().sum() == 0
    assert torch.where(seg.grad[0].abs().sum(-1) > 0)[0].tolist() == [5, 14, 36]


def label_file(root, classes=(2, 0, 7, 3), stem="1kΩ ±5%"):
    root.mkdir(exist_ok=True)
    label = root / (stem + ".txt")
    label.write_text("".join(f"{c} {x} 1.7 0.06 3.8\n" for c, x in zip(classes, (0.2, 0.35, 0.55, 0.8))))
    return label


@pytest.mark.parametrize("classes,expected", [((2, 0, 7, 3), 0), ((3, 7, 0, 2), 3)])
def test_legacy_columns_ignore_y_and_reject_wrong_value(tmp_path, classes, expected):
    label = label_file(tmp_path, classes)
    assert parse_columns(label)[1] == expected
    wrong = label_file(tmp_path, classes, "10kΩ ±5%")
    assert parse_columns(wrong) is None
    label.write_text(label.read_text().replace("0.35", "0.21"))
    assert parse_columns(label) is None
    label.write_text("bad row")
    assert parse_columns(label) is None


def test_prepare_direct_crop_split_and_exclusions(tmp_path):
    root = tmp_path / "photos"
    root.mkdir()
    ref = tmp_path / "reference.jsonl"
    ref.write_text(json.dumps({"image": "20251010010101_123.jpg"}) + "\n")
    image = np.zeros((32, 144, 3), dtype=np.uint8)
    cv2.imwrite(str(tmp_path / "20251010010101_123.jpg"), image)
    for i, stem in enumerate(["A", "B", "C", "20251010010101_123", "D"]):
        label = label_file(root / "group", stem="1kΩ ±5%_" + stem)
        image[:, :, 2] = [0, 90, 90, 120, 255][i]
        cv2.imwrite(str(label.with_suffix(".jpg")), image)
    out = tmp_path / "aligned.jsonl"
    prepare(root, ref, out)
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert len(rows) == 2
    assert rows[0]["split"] == rows[1]["split"]
    data = BodyCrops(out, mode="direct", split=rows[0]["split"])
    sample = data[1]
    assert sample["image"].shape == (3, 64, 256)
    assert sample["image"][0].mean() > 0.95
    assert sample["colors"].tolist() == [COLOR_TO_INDEX[c] for c in ("brown", "black", "red", "gold")] + [
        -100,
        -100,
    ]
    assert sample["dir"] == 0 and sample["cnt"] == 1
    assert torch.where(sample["ctr"] == 1)[0].tolist() == [25, 44, 70, 102]
    assert filter_extra(BodyCrops(out), data) == 0


def test_xl_checkpoint_and_onnx(tmp_path):
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    paths = [tmp_path / "first.pt", tmp_path / "second.pt"]
    for path in paths:
        torch.save(
            {"settings": {"architecture": "horizontal"}, "model": HorizontalReader().state_dict()}, path
        )
    output = tmp_path / "xl.pt"
    combine(*paths, output)
    assert isinstance(load_reader(output), HorizontalXL)
    info = export(output, tmp_path)
    assert info["shapes"] == [[1, 128, 14], [1, 128], [1, 2], [1, 4]]
    assert max(info["onnx_error"].values()) < 1e-4
    assert 20_000_000 < (tmp_path / "reader.onnx").stat().st_size < 22_000_000


def test_review_does_not_promote_ambiguous_or_weak_scans():
    from dataclasses import replace

    from resistor_model.column_decode import Reading, Scan

    scan = Scan(
        ("brown", "black", "red", "gold"), (15, 35, 60, 101), (Reading(1000, 5, None, 0.91),), 0.36, 0.63
    )
    assert scan.recommendation == "review_value"
    assert replace(scan, colors=("brown", "black", "red", "brown")).recommendation == "check_direction"
    assert replace(scan, sequence_support=0.49).recommendation == "retake"
    assert replace(scan, readings=(Reading(12, 5, None, 0.99),)).recommendation == "retake"
    assert replace(scan, retained_mass=0.1).recommendation == "retake"


def test_paired_evaluation_groups_repeated_photos():
    from resistor_model.tools.benchmark_horizontal import paired

    result = paired(["a", "a", "b"], np.array([1, 1, -1]))
    assert (result["groups"], result["gained"], result["lost"]) == (2, 2, 1)
    assert result["difference_pp"] == pytest.approx(100 / 3)
    assert result["ci95_pp"] == [-100.0, 100.0]
