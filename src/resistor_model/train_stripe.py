"""Fit a local color specialist on training crops and attach it to a frozen XL."""

import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset

from .data.horizontal import BodyCrops
from .models.stripe import StripeColors, StripeXL, statistics
from .train import _atomic_torch_save
from .train_columns import checked_splits


def data(ds):
    features, targets = [], []
    for batch in DataLoader(ds, batch_size=64):
        features.append(statistics(batch["image"]))
        truth = batch["colors"]
        centers = batch["ctr"] == 1
        idx = centers.long().cumsum(1).sub(1).clamp(0, 5)
        colors = truth.gather(1, idx).masked_fill(~centers, -100)
        colors[centers.sum(1) != (truth >= 0).sum(1)] = -100
        targets.append(colors)
    return torch.cat(features), torch.cat(targets)


def average(states):
    return {
        k: torch.stack([x[k] for x in states]).mean(0) if v.is_floating_point() else v
        for k, v in states[0].items()
    }


def train(args):
    groups = checked_splits(args.root)

    def split(name):
        return [
            data(BodyCrops(args.root / "manifest.jsonl", mode="body", allowed_resistor_ids=groups[name])),
            data(BodyCrops(args.photos, mode="direct", split=name)),
        ]

    body, direct = split("train")
    sources = [body] * 3 + [direct]
    if args.rendered:
        ds = BodyCrops(args.rendered, mode="body", split="train")
        sources.append(data(Subset(ds, range(min(len(ds), 768)))))
    x, y = [torch.cat(items) for items in zip(*sources)]
    val = split("val")
    torch.manual_seed(110)
    net = StripeColors()
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 36)
    states = []
    for epoch in range(36):
        net.train()
        for idx in torch.randperm(len(x)).split(96):
            u, v = x[idx], y[idx]
            if torch.rand(()) > 0.5:
                u, v = u.flip(2), v.flip(1)
            gain = (
                torch.randn(len(idx), 1, 1) * 0.15 + torch.randn(len(idx), 3, 1).repeat(1, 4, 1) * 0.045
            ).exp()
            u = (u * gain + torch.randn_like(u) * 0.008).clamp(0, 1)
            loss = F.cross_entropy(net(u).transpose(1, 2), v, label_smoothing=0.04)
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()
        net.eval()
        with torch.no_grad():
            scores = {}
            for name, (u, v) in zip(("body", "direct"), val):
                pred = net(u)
                hit = (pred.argmax(2) == v) | (v < 0)
                scores[name] = {
                    "center_exact": int(hit.all(1).sum()),
                    "loss": float(F.cross_entropy(pred.transpose(1, 2), v)),
                }
            print(json.dumps(dict(epoch=epoch + 1, **scores)), flush=True)
        if epoch >= 30:
            states.append({k: v.clone() for k, v in net.state_dict().items()})
    return average(states)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/rres-v4"))
    parser.add_argument("--photos", type=Path, default=Path("data/extra/aligned.jsonl"))
    parser.add_argument("--rendered", type=Path)
    parser.add_argument("--base", type=Path, default=Path("generated/horizontal-xl/best.pt"))
    parser.add_argument("--specialist", type=Path, help="Use existing averaged weights instead of training")
    parser.add_argument("--weight", type=float, default=0.2)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    state = (
        torch.load(args.specialist, weights_only=True, map_location="cpu") if args.specialist else train(args)
    )
    model = StripeXL(args.weight)
    model.reader.load_state_dict(torch.load(args.base, weights_only=True, map_location="cpu")["model"])
    model.color.load_state_dict(state)
    _atomic_torch_save(
        {"settings": {"architecture": "stripe_xl", "weight": args.weight}, "model": model.state_dict()},
        args.output,
    )


if __name__ == "__main__":
    main()
