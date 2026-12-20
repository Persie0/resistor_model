"""Fine-tune a horizontal reader from a compact checkpoint, then combine two readers."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import torch
from torch.nn import functional as F
from torch.utils.data import ConcatDataset, DataLoader

from .data.horizontal import BodyCrops, filter_extra
from .models.horizontal import HorizontalReader, HorizontalXL
from .train import ModelEMA, _atomic_torch_save, _seed_everything
from .train_columns import checked_splits, reader_loss, validate


def center_color_loss(out, batch):
    # Directly supervise the color at each center, even for narrow bands
    # whose edges were ignored during rasterization.
    targets = batch["colors"]
    centers = batch["ctr"] == 1
    rank = centers.long().cumsum(1).sub(1).clamp(0, 5)
    labels = targets.gather(1, rank).masked_fill(~centers, -100)
    valid = centers.sum(1) == (targets >= 0).sum(1)
    labels[~valid] = -100
    ce = F.cross_entropy(out["seg"][:, :, 2:].transpose(1, 2), labels, label_smoothing=0.035, reduction="sum")
    return ce / (labels >= 0).sum().clamp_min(1)


def train(args):
    _seed_everything(args.seed)
    cv2.setNumThreads(1)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ids = checked_splits(args.root)
    path = args.root / "manifest.jsonl"
    real = BodyCrops(path, allowed_resistor_ids=ids["train"], seed=args.seed)
    samples = [real]
    if args.extra:
        extra = BodyCrops(args.extra, seed=args.seed + 3)
        print("extra source groups", filter_extra(extra, BodyCrops(path)))
        samples.append(extra)
    if args.photos:
        extra = BodyCrops(args.photos, seed=args.seed + 3, split="train")
        print("aligned photos", len(extra))
        samples.append(extra)
    train_ds = ConcatDataset(samples)
    val = {}
    for mode in ("body", "legacy"):
        data = BodyCrops(path, mode=mode, allowed_resistor_ids=ids["val"])
        val[mode] = DataLoader(data, 48)
    if args.photos:
        val["photos"] = DataLoader(BodyCrops(args.photos, mode="body", split="val"), 48)
    model = HorizontalReader()
    init = torch.load(args.init, map_location="cpu", weights_only=True)
    model.local.load_state_dict(init["model"])
    model = model.to(device, memory_format=torch.channels_last)
    ema = ModelEMA(model, 0.94)
    new = [p for k, p in model.named_parameters() if not k.startswith("local.")]
    opt = torch.optim.AdamW(
        [{"params": model.local.parameters(), "lr": 0.00018}, {"params": new, "lr": 0.0007}],
        weight_decay=0.04,
        fused=True,
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs, eta_min=1e-5)
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "settings.json").write_text(json.dumps(vars(args), default=str, indent=2))
    best = (-1, -1, -1.0)
    for epoch in range(args.epochs):
        start = time.monotonic()
        model.train()
        order = torch.randperm(len(real))
        if args.extra or args.photos:
            idx = torch.randperm(len(extra))[: args.extra_count] + len(real)
            order = torch.cat([order, idx])
            order = order[torch.randperm(len(order))]
        loader = DataLoader(train_ds, batch_size=args.batch_size, sampler=order.tolist())
        total = 0.0
        for batch in loader:
            b = {k: v.to(device) for k, v in batch.items() if isinstance(v, torch.Tensor)}
            opt.zero_grad(set_to_none=True)
            out = model(b["image"].contiguous(memory_format=torch.channels_last))
            loss = reader_loss(out, b) + 0.6 * center_color_loss(out, b)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            ema.update(model)
            total += float(loss.detach())
        sched.step()
        metrics = {key: validate(ema.model, dl, device) for key, dl in val.items()}
        body, legacy = metrics["body"], metrics["legacy"]
        photo_score = metrics["photos"]["exact"] * 0.5 if args.photos else 0
        key = (2 * body["exact"] + legacy["exact"] + photo_score, body["repeats_correct"], -body["loss"])
        metrics.update(
            epoch=epoch + 1, loss=round(total / len(loader), 4), seconds=round(time.monotonic() - start, 2)
        )
        if key > best:
            best = key
            _atomic_torch_save(
                {
                    "settings": {"architecture": "horizontal"},
                    "model": ema.model.state_dict(),
                    "metrics": metrics,
                },
                args.output / "best.pt",
            )
        print(json.dumps(metrics), flush=True)
        with (args.output / "metrics.jsonl").open("a") as f:
            f.write(json.dumps(metrics) + "\n")


def combine(first, second, output):
    xl = HorizontalXL()
    for module, path in [(xl.first, first), (xl.second, second)]:
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        module.load_state_dict(ckpt["model"])
    _atomic_torch_save({"model": xl.state_dict(), "settings": {"architecture": "horizontal_xl"}}, output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/rres-v4"))
    parser.add_argument("--init", type=Path)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--extra", type=Path)
    source.add_argument("--photos", type=Path)
    parser.add_argument("--extra-count", type=int, default=300)
    parser.add_argument("--seed", type=int, default=74)
    parser.add_argument("--batch-size", type=int, default=40)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--combine", type=Path, nargs=2)
    args = parser.parse_args()
    if args.combine:
        combine(*args.combine, args.output)
    elif args.init:
        train(args)
    else:
        parser.error("provide --init or --combine")


if __name__ == "__main__":
    main()
