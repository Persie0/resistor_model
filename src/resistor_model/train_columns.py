"""Training and validation for the four-output column reader."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import torch
from torch.nn import functional as F
from torch.utils.data import ConcatDataset, DataLoader, Subset

from resistor_model.data.columns import IGNORE, ColumnDataset
from resistor_model.data.schema import load_manifest
from resistor_model.models.column_reader import ColumnReader
from resistor_model.runtime import resolve_split_ids
from resistor_model.train import ModelEMA, _atomic_torch_save, _seed_everything


def masked_ce(logits, labels, **kwargs):
    # Unknown directions are common. Mean reduction on an all-ignored batch is NaN.
    total = F.cross_entropy(logits, labels, ignore_index=IGNORE, reduction="sum", **kwargs)
    return total / (labels != IGNORE).sum().clamp_min(1)


def reader_loss(out, batch, second=None):
    weights = out["seg"].new_ones(14)
    weights[:2] = 0.25
    seg = masked_ce(out["seg"].transpose(1, 2), batch["seg"], weight=weights, label_smoothing=0.05)
    y = batch["ctr"]
    logits = out["ctr"]
    p = logits.sigmoid()
    pos = y.eq(1)
    focal = torch.where(pos, F.softplus(-logits) * (1 - p) ** 2, F.softplus(logits) * p**2 * (1 - y) ** 4)
    center = focal.sum() / pos.sum().clamp_min(1)
    loss = (
        seg + center + 0.5 * masked_ce(out["dir"], batch["dir"]) + 0.2 * masked_ce(out["cnt"], batch["cnt"])
    )
    if second is not None:
        kl = F.kl_div(second["seg"].log_softmax(-1), out["seg"].detach().softmax(-1), reduction="none").sum(
            -1
        )
        known = batch["seg"] != IGNORE
        loss = loss + 0.5 * (kl * known).sum() / known.sum().clamp_min(1)
    return loss


def checked_splits(root):
    path = root / "manifest.jsonl"
    ids = resolve_split_ids(path, {"data": {"splits_file": root / "splits.json"}})
    owner = {rid: name for name, group in ids.items() for rid in group}
    seen = {}
    for row in load_manifest(path):
        for part in row.resistors:
            if part.id.startswith("synthetic-"):
                raise ValueError("use --synthetic for renders, never the real manifest")
            if part.id not in owner:
                raise ValueError(f"{part.id} is missing from splits.json")
            split = owner[part.id]
            if row.split and row.split != split:
                raise ValueError(f"{part.id} has conflicting split labels")
            for key in (("image", row.image), ("session", row.session_id)):
                if key[1] and seen.setdefault(key, split) != split:
                    raise ValueError(f"{key} crosses splits")
    return ids


def _seed_worker(_):
    dataset = torch.utils.data.get_worker_info().dataset
    for i, subset in enumerate(dataset.datasets):
        ds = subset.dataset if isinstance(subset, Subset) else subset
        ds.reseed_augmenters(torch.initial_seed() + i)


def peak_colors(out):
    """Unconstrained spatial control, using count and strongest local maxima."""
    ctr = out["ctr"]
    maxima = ctr == F.max_pool1d(ctr.unsqueeze(1), 5, 1, 2).squeeze(1)
    peaks = ctr.masked_fill(~maxima, -torch.inf).topk(6).indices
    count = (out["cnt"].argmax(-1) + 3).minimum(maxima.sum(-1))
    keep = torch.arange(6, device=ctr.device)[None] < count[:, None]
    peaks = peaks.masked_fill(~keep, 128).sort(1).values
    votes = F.avg_pool1d(out["seg"].softmax(-1).transpose(1, 2)[:, 2:], 5, 1, 2)
    return votes.argmax(1).gather(1, peaks.clamp_max(127)).masked_fill(~keep, IGNORE)


@torch.no_grad()
def validate(model, loader, device):
    model.eval()
    exact = count = repeated = repeats_correct = 0
    loss = 0.0
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items() if isinstance(v, torch.Tensor)}
        truth = batch["colors"]
        out = model(batch["image"])
        loss += float(reader_loss(out, batch)) * len(truth)
        correct = (peak_colors(out) == truth).all(1)
        repeat = ((truth[:, :-1] == truth[:, 1:]) & (truth[:, 1:] >= 0)).any(1)
        exact += int(correct.sum())
        count += int((out["cnt"].argmax(1) == batch["cnt"]).sum())
        repeated += int(repeat.sum())
        repeats_correct += int((repeat & correct).sum())
    n = len(loader.dataset)
    return {
        "n": n,
        "exact": exact,
        "count": count,
        "repeated": repeated,
        "repeats_correct": repeats_correct,
        "loss": round(loss / n, 5),
    }


def train(args):
    cv2.setNumThreads(1)
    _seed_everything(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ids = checked_splits(args.root)
    real = ColumnDataset(
        args.root / "manifest.jsonl",
        allowed_resistor_ids=ids["train"],
        train=True,
        seed=args.seed,
        two_views=args.consistency,
    )
    val = ColumnDataset(args.root / "manifest.jsonl", allowed_resistor_ids=ids["val"])
    if not real or not val:
        raise ValueError("real train and validation data are required")
    validation = DataLoader(val, args.batch_size)
    synthetic = None
    if args.repeat_real:
        # Same optimization budget as adding renders, with fresh augmentation.
        synthetic = ColumnDataset(
            args.root / "manifest.jsonl",
            allowed_resistor_ids=ids["train"],
            train=True,
            seed=args.seed + 1,
            two_views=args.consistency,
        )
    elif args.synthetic:
        synthetic = ColumnDataset(
            args.synthetic / "manifest.jsonl",
            train=True,
            seed=args.seed + 1,
            split="train",
            two_views=args.consistency,
        )
        real_sessions = {
            row.session_id for row in load_manifest(args.root / "manifest.jsonl") if row.session_id
        }
        if any(s.session_id in real_sessions for s in synthetic.samples):
            raise ValueError("render sessions overlap real sessions")
        if not synthetic or not all(s.resistor.id.startswith("synthetic-") for s in synthetic.samples):
            raise ValueError("expected train-only render manifest")
    settings = {"compact": args.compact, "attention": not args.mean_pool}
    model = ColumnReader(**settings).to(device, memory_format=torch.channels_last)
    ema = ModelEMA(model, args.ema)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.05)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs, eta_min=args.lr * 0.03)
    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output / "metrics.jsonl").exists():
        raise FileExistsError("choose a fresh output directory for each run")
    metadata = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    (args.output / "settings.json").write_text(json.dumps(metadata, indent=2))
    print(
        "parameters",
        sum(p.numel() for p in model.parameters()),
        "device",
        device,
        "real",
        len(real),
        "supplement pool",
        len(synthetic) if synthetic else 0,
        flush=True,
    )
    best = (-1, float("-inf"))
    for epoch in range(args.epochs):
        start = time.monotonic()
        sets = [real]
        if synthetic:
            size = min(len(synthetic), round(len(real) * args.render_ratio))
            indices = torch.randperm(len(synthetic))[:size].tolist()
            sets.append(Subset(synthetic, indices))
        loader = DataLoader(
            ConcatDataset(sets),
            args.batch_size,
            shuffle=True,
            num_workers=args.workers,
            worker_init_fn=_seed_worker,
        )
        model.train()
        train_loss = 0.0
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items() if isinstance(v, torch.Tensor)}
            opt.zero_grad(set_to_none=True)
            out = model(batch["image"].contiguous(memory_format=torch.channels_last))
            second = model(batch["image_view2"]) if args.consistency else None
            loss = reader_loss(out, batch, second)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            ema.update(model)
            train_loss += float(loss.detach()) * len(batch["image"])
        scheduler.step()
        metrics = validate(ema.model, validation, device)
        metrics.update(
            epoch=epoch + 1,
            train_loss=round(train_loss / len(loader.dataset), 5),
            seconds=round(time.monotonic() - start, 2),
        )
        print(json.dumps(metrics), flush=True)
        with (args.output / "metrics.jsonl").open("a") as fh:
            fh.write(json.dumps(metrics) + "\n")
        key = (metrics["exact"], -metrics["loss"])
        if key > best:
            best = key
            _atomic_torch_save(
                {"model": ema.model.state_dict(), "settings": settings, "metrics": metrics},
                args.output / "best.pt",
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    supplement = parser.add_mutually_exclusive_group()
    supplement.add_argument("--synthetic", type=Path)
    supplement.add_argument("--repeat-real", action="store_true", help="match render budget with real crops")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--compact", action="store_true")
    parser.add_argument("--mean-pool", action="store_true")
    parser.add_argument("--consistency", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--render-ratio", type=float, default=0.5)
    parser.add_argument("--epochs", type=int, default=180)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=0.002)
    parser.add_argument("--ema", type=float, default=0.98)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    if args.render_ratio < 0 or args.epochs < 1 or args.batch_size < 1 or not 0 <= args.ema < 1:
        parser.error("invalid training parameters")
    train(args)


if __name__ == "__main__":
    main()
