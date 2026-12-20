import numpy as np
import torch

from resistor_model.column_decode import Reading, Scan
from resistor_model.models.stripe import StripeXL, fuse
from resistor_model.tools.render_resistors import render, sample_part


def test_color_blending_preserves_body_probability():
    logits = torch.randn(4, 128, 14)
    evidence = torch.randn(4, 128, 12)
    out = fuse(logits, evidence, 0.2)
    torch.testing.assert_close(out.softmax(-1)[:, :, :2], logits.softmax(-1)[:, :, :2])
    torch.testing.assert_close(fuse(logits, evidence, 0), logits)
    assert not torch.allclose(out[:, :, 2:], logits[:, :, 2:])


@torch.no_grad()
def test_color_specialist_mirrors_with_input():
    model = StripeXL(0.2).eval()
    x = torch.rand(1, 3, 64, 256)
    a = model(x)
    b = model(x.flip(-1))
    for k in a:
        torch.testing.assert_close(a[k] if k == "cnt" else a[k].flip(1), b[k], atol=2e-5, rtol=2e-5)


def test_phone_mode_keeps_the_same_projected_bands():
    part = sample_part(np.random.default_rng(42), colors=["red", "red", "brown", "gold"])
    x, mask, labels, _ = render(part, np.random.default_rng(11))
    y, other, truth, scene = render(part, np.random.default_rng(11), phone=True)
    assert scene["phone"] and not np.array_equal(x, y)
    assert labels == truth
    np.testing.assert_array_equal(mask, other)


def test_strict_reading_threshold():
    def scan(share):
        return Scan(
            ("brown", "black", "red", "gold"), (15, 35, 60, 101), (Reading(1000, 5, None, share),), 0.36, 0.63
        )

    assert scan(0.9).recommendation == "review_value"
    assert scan(0.9).strict_recommendation == "retake"
    assert scan(0.91).strict_recommendation == "review_value"
