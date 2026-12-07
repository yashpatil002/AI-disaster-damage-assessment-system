"""Train the floodwater segmentation U-Net on Sen1Floods11.

Usage
-----
    python ai_models/flood_segmentation/train.py --epochs 20 --batch-size 8

The script trains on ``data/train/flood``, validates on
``data/validation/flood`` and finally evaluates on the *held out*
``data/test/flood`` split.  Measured metrics are written next to the weights
as ``metrics.json``.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from ai_models.flood_segmentation.model import build_model, count_parameters  # noqa: E402
from ai_models.training.common import resolve_device, set_seed, write_metrics  # noqa: E402

DATA_DIR = PROJECT_ROOT / "data"
WEIGHTS_DIR = PROJECT_ROOT / "ai_models" / "flood_segmentation" / "weights"
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def _log(msg: str) -> None:
    print(f"[train_flood_seg] {msg}", flush=True)


# ---------------------------------------------------------------- dataset
class FloodTileDataset(Dataset):
    """Sen1Floods11 tiles.

    Each sample is (image, flood mask, valid-pixel mask).  The valid mask marks
    pixels that carry a human label in the Sen1Floods11 "LabelHand" raster
    (-1 = unknown / no data).  Invalid pixels are excluded from the loss and
    from every reported metric, so no-data areas cannot inflate the score.
    """

    def __init__(self, root: Path, augment: bool = False):
        self.images = sorted(p for p in root.glob("*.jpg"))
        self.masks = {p.name.replace("_mask.png", ""): p for p in root.glob("*_mask.png")}
        self.valids = {p.name.replace("_valid.png", ""): p for p in root.glob("*_valid.png")}
        self.items = [(p, self.masks[p.stem]) for p in self.images if p.stem in self.masks]
        self.augment = augment
        if not self.items:
            raise SystemExit(f"No flood tiles found in {root}. "
                             "Run scripts/prepare_dataset.py --dataset sen1 first.")

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        img_path, mask_path = self.items[idx]
        img = np.asarray(Image.open(img_path).convert("RGB"), dtype=np.uint8)
        mask = np.asarray(Image.open(mask_path).convert("L"), dtype=np.uint8)
        mask = (mask > 127).astype(np.uint8)

        valid_path = self.valids.get(img_path.stem)
        if valid_path is not None:
            valid = np.asarray(Image.open(valid_path).convert("L"), dtype=np.uint8)
            valid = (valid > 127)
        else:
            valid = np.ones_like(mask, dtype=bool)

        if self.augment:
            if random.random() < 0.5:
                img = img[:, ::-1]
                mask = mask[:, ::-1]
                valid = valid[:, ::-1]
            if random.random() < 0.5:
                img = img[::-1]
                mask = mask[::-1]
                valid = valid[::-1]
            k = random.randint(0, 3)
            if k:
                img = np.rot90(img, k)
                mask = np.rot90(mask, k)
                valid = np.rot90(valid, k)
            if random.random() < 0.3:
                img = np.clip(img.astype(np.float32) * random.uniform(0.8, 1.2)
                              + random.uniform(-12, 12), 0, 255).astype(np.uint8)

        img = np.ascontiguousarray(img)
        mask = np.ascontiguousarray(mask)
        valid = np.ascontiguousarray(valid)

        x = (img.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
        x = np.transpose(x, (2, 0, 1))
        y = torch.from_numpy(mask.astype(np.float32)).unsqueeze(0)
        v = torch.from_numpy(valid.astype(np.float32)).unsqueeze(0)
        return torch.from_numpy(x), y, v


# ---------------------------------------------------------------- losses
class MaskedDiceBCELoss(nn.Module):
    """BCE + Dice loss restricted to the labelled (valid) pixels."""

    def __init__(self, pos_weight: float = 2.0):
        super().__init__()
        self.pos_weight = torch.tensor(pos_weight)
        self.smooth = 1.0

    def forward(self, logits, target, valid):
        valid = valid.clamp(min=0.0, max=1.0)
        bce = nn.functional.binary_cross_entropy_with_logits(
            logits, target, pos_weight=self.pos_weight.to(logits.device), reduction="none")
        bce = (bce * valid).sum() / valid.sum().clamp(min=1.0)

        probs = torch.sigmoid(logits) * valid
        tgt = target * valid
        inter = (probs * tgt).sum()
        dice = 1.0 - (2 * inter + self.smooth) / (probs.sum() + tgt.sum() + self.smooth)
        return bce + dice


# ---------------------------------------------------------------- metrics
@torch.no_grad()
def evaluate(model, loader, device, threshold: float = 0.5) -> dict:
    """Metrics computed only over pixels that carry a human label."""
    model.eval()
    tp = fp = fn = tn = 0
    for x, y, v in loader:
        x, y, v = x.to(device), y.to(device), v.to(device)
        logits = model(x)
        probs = torch.sigmoid(logits)
        pred = (probs >= threshold).float()
        pv = (pred * v)
        yv = (y * v)
        tp += float(((pv == 1) & (yv == 1)).sum())
        fp += float(((pv == 1) & (yv == 0)).sum())
        fn += float(((pv == 0) & (yv == 1)).sum())
        tn += float(((pv == 0) & (yv == 0)).sum())
    return metrics_from_counts(tp, fp, fn, tn)


def metrics_from_counts(tp, fp, fn, tn) -> dict:
    eps = 1e-9
    precision = tp / (tp + fp + eps)
    recall = tp / (tp + fn + eps)
    iou = tp / (tp + fp + fn + eps)
    dice = (2 * tp) / (2 * tp + fp + fn + eps)
    f1 = (2 * precision * recall) / (precision + recall + eps)
    return {
        "iou": round(iou, 4),
        "dice": round(dice, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "accuracy": round((tp + tn) / (tp + fp + fn + tn + eps), 4),
        "true_positives": int(tp), "false_positives": int(fp),
        "false_negatives": int(fn), "true_negatives": int(tn),
    }


# ---------------------------------------------------------------- training
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--tile-size", type=int, default=256)
    ap.add_argument("--base", type=int, default=32)
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--resume", action="store_true",
                    help="Continue from an existing checkpoint in the weights folder.")
    args = ap.parse_args()

    set_seed(args.seed)
    device = resolve_device(args.device)

    train_ds = FloodTileDataset(DATA_DIR / "train" / "flood", augment=True)
    val_ds = FloodTileDataset(DATA_DIR / "validation" / "flood", augment=False)
    test_ds = FloodTileDataset(DATA_DIR / "test" / "flood", augment=False)
    _log(f"tiles: train={len(train_ds)} val={len(val_ds)} test={len(test_ds)}")

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.num_workers, drop_last=True,
                              persistent_workers=args.num_workers > 0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, num_workers=0)

    model = build_model(num_classes=1, base=args.base).to(device)
    _log(f"model parameters: {count_parameters(model):,}")
    criterion = MaskedDiceBCELoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs))

    best_val = 0.0
    history = []
    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    ckpt = WEIGHTS_DIR / "flood_unet.pt"

    start_epoch = 1
    if args.resume and ckpt.exists():
        state = torch.load(ckpt, map_location="cpu")
        model.load_state_dict(state["model_state"])
        best_val = float(state.get("val_iou", 0.0))
        start_epoch = int(state.get("epoch", 0)) + 1
        _log(f"resumed from {ckpt} (epoch {start_epoch}, best val IoU {best_val:.4f})")

    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        t0 = time.time()
        running = 0.0
        n_batches = 0
        for x, y, v in train_loader:
            x, y, v = x.to(device), y.to(device), v.to(device)
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y, v)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            running += float(loss.detach())
            n_batches += 1
        scheduler.step()
        val_metrics = evaluate(model, val_loader, device)
        dt = time.time() - t0
        history.append({"epoch": epoch, "train_loss": round(running / max(1, n_batches), 4),
                        "val_iou": val_metrics["iou"], "val_dice": val_metrics["dice"],
                        "seconds": round(dt, 1)})
        _log(f"epoch {epoch}/{args.epochs} loss={running/max(1,n_batches):.4f} "
             f"val_iou={val_metrics['iou']:.4f} val_dice={val_metrics['dice']:.4f} ({dt:.0f}s)")
        if val_metrics["iou"] > best_val:
            best_val = val_metrics["iou"]
            torch.save({"model_state": model.state_dict(),
                        "base": args.base,
                        "num_classes": 1,
                        "tile_size": args.tile_size,
                        "epoch": epoch,
                        "val_iou": best_val}, ckpt)
            _log(f"  -> saved new best checkpoint (val IoU {best_val:.4f})")

    # ---- final evaluation on the held-out test split ----
    model.load_state_dict(torch.load(ckpt, map_location=device)["model_state"])
    test_metrics = evaluate(model, test_loader, device)
    _log(f"TEST split metrics: {test_metrics}")

    results = {
        "model": "FloodUNet (residual U-Net)",
        "dataset": "Sen1Floods11 (hand-labelled flood subset)",
        "device": str(device),
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.lr,
        "base_width": args.base,
        "parameters": count_parameters(model),
        "train_tiles": len(train_ds),
        "validation_tiles": len(val_ds),
        "test_tiles": len(test_ds),
        "best_validation_iou": round(best_val, 4),
        "test_metrics": test_metrics,
        "history": history,
    }
    write_metrics(WEIGHTS_DIR, results)
    _log(f"metrics written to {WEIGHTS_DIR / 'metrics.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
