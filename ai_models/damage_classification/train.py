"""Train the xBD building-damage classifier (ResNet-18).

Input : ``data/annotations/building_crops/<damage-class>/*.jpg``
Output: ``ai_models/damage_classification/weights/damage_resnet18.pt``
        ``ai_models/damage_classification/weights/metrics.json``

Usage
-----
    python ai_models/damage_classification/train.py --epochs 12 --batch-size 32
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix
from torch.utils.data import DataLoader, Dataset

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from ai_models.damage_classification.model import (  # noqa: E402
    DAMAGE_CLASSES,
    NUM_DAMAGE_CLASSES,
    XBD_SUBTYPE_MERGE,
    build_model,
    count_parameters,
)
from ai_models.training.common import resolve_device, set_seed, write_metrics  # noqa: E402

# The deployed classifier works with three classes; the crops in this folder
# are the *merged* xBD crops (minor-damage + major-damage -> moderate-damage).
CROPS_DIR = PROJECT_ROOT / "data" / "annotations" / "building_crops_3class"
# The unmodified per-subtype crops are kept for reference and auditing.
RAW_CROPS_DIR = PROJECT_ROOT / "data" / "annotations" / "building_crops"
WEIGHTS_DIR = PROJECT_ROOT / "ai_models" / "damage_classification" / "weights"
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def _log(msg: str) -> None:
    print(f"[train_damage_cls] {msg}", flush=True)


class BuildingCropDataset(Dataset):
    """Building crops with the original xBD damage subtype as the target.

    A deterministic 80/10/10 split is created *by source image* so that
    crops of the same xBD chip never end up in different splits.
    """

    def __init__(self, indices: list[tuple[Path, int]], augment: bool = False):
        self.items = indices
        self.augment = augment

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        path, label = self.items[idx]
        img = Image.open(path).convert("RGB")
        if self.augment:
            if random.random() < 0.5:
                img = img.transpose(Image.FLIP_LEFT_RIGHT)
            if random.random() < 0.5:
                img = img.transpose(Image.FLIP_TOP_BOTTOM)
            if random.random() < 0.3:
                img = img.rotate(random.uniform(-8, 8))
        arr = np.asarray(img, dtype=np.uint8)
        x = (arr.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
        x = np.transpose(x, (2, 0, 1))
        return torch.from_numpy(np.ascontiguousarray(x)), torch.tensor(label)


def _collect(crops_dir: Path) -> list[tuple[Path, int]]:
    items: list[tuple[Path, int]] = []
    for label, cls in enumerate(DAMAGE_CLASSES):
        d = crops_dir / cls
        if not d.exists():
            continue
        for p in sorted(d.glob("*.jpg")):
            items.append((p, label))
    return items


def _split_by_source(items: list[tuple[Path, int]], seed: int = 9):
    """Split by the xBD source chip (filename prefix before '_b')."""
    rng = random.Random(seed)
    by_source: dict[str, list[tuple[Path, int]]] = {}
    for p, label in items:
        src = p.stem.rsplit("_b", 1)[0]
        by_source.setdefault(src, []).append((p, label))
    keys = sorted(by_source)
    rng.shuffle(keys)
    n = len(keys)
    n_test = max(1, int(round(n * 0.12)))
    n_val = max(1, int(round(n * 0.12)))
    test_keys = set(keys[:n_test])
    val_keys = set(keys[n_test:n_test + n_val])
    train, val, test = [], [], []
    for k in keys:
        if k in test_keys:
            test += by_source[k]
        elif k in val_keys:
            val += by_source[k]
        else:
            train += by_source[k]
    return train, val, test


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    y_true, y_pred = [], []
    for x, y in loader:
        logits = model(x.to(device))
        y_true.extend(y.numpy().tolist())
        y_pred.extend(logits.argmax(1).cpu().numpy().tolist())
    report = classification_report(y_true, y_pred, labels=list(range(NUM_DAMAGE_CLASSES)),
                                   target_names=DAMAGE_CLASSES, zero_division=0,
                                   output_dict=True)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(NUM_DAMAGE_CLASSES)))
    macro_f1 = float(np.mean([report[c]["f1-score"] for c in DAMAGE_CLASSES]))
    macro_p = float(np.mean([report[c]["precision"] for c in DAMAGE_CLASSES]))
    macro_r = float(np.mean([report[c]["recall"] for c in DAMAGE_CLASSES]))
    return {
        "accuracy": round(float(report["accuracy"]), 4),
        "macro_precision": round(macro_p, 4),
        "macro_recall": round(macro_r, 4),
        "macro_f1": round(macro_f1, 4),
        "per_class": {c: {k: round(float(v), 4) for k, v in report[c].items()
                          if k in ("precision", "recall", "f1-score", "support")}
                      for c in DAMAGE_CLASSES},
        "confusion_matrix": cm.tolist(),
        "confusion_matrix_labels": DAMAGE_CLASSES,
        "n_test_samples": len(y_true),
    }, np.array(y_true), np.array(y_pred)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--no-pretrained", action="store_true",
                    help="Disable ImageNet initialisation (offline environments).")
    args = ap.parse_args()

    set_seed(args.seed)
    device = resolve_device(args.device)

    items = _collect(CROPS_DIR)
    if not items:
        raise SystemExit(
            f"No building crops found in {CROPS_DIR}. "
            "Run scripts/prepare_dataset.py --dataset xbd first - it creates the "
            "merged three-class crop folder.")
    found = sorted({d.name for d in CROPS_DIR.iterdir() if d.is_dir()})
    if found != sorted(DAMAGE_CLASSES):
        raise SystemExit(
            f"Unexpected class folders in {CROPS_DIR}: {found}. "
            f"Expected {sorted(DAMAGE_CLASSES)}.")
    _log(f"building crops: {len(items)}  class distribution: {dict(Counter(i[1] for i in items))}")

    train_items, val_items, test_items = _split_by_source(items)
    _log(f"split by source chip: train={len(train_items)} val={len(val_items)} test={len(test_items)}")

    train_ds = BuildingCropDataset(train_items, augment=True)
    val_ds = BuildingCropDataset(val_items, augment=False)
    test_ds = BuildingCropDataset(test_items, augment=False)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.num_workers, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, num_workers=0)

    model = build_model(pretrained=not args.no_pretrained).to(device)
    _log(f"model parameters: {count_parameters(model):,}")

    # The xBD damage distribution is heavily skewed towards "no damage".
    # Inverse-frequency class weights keep the rare but operationally most
    # important classes (moderate damage / destroyed) learnable.
    train_counts = Counter(lbl for _, lbl in train_items)
    total = sum(train_counts.values())
    weights = torch.tensor(
        [total / (NUM_DAMAGE_CLASSES * max(1, train_counts.get(i, 0)))
         for i in range(NUM_DAMAGE_CLASSES)],
        dtype=torch.float32)
    _log(f"class weights: {[round(float(w), 3) for w in weights]}")
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    ckpt = WEIGHTS_DIR / "damage_resnet18.pt"
    best_val = -1.0
    history = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        t0 = time.time()
        running, n_batches = 0.0, 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
            running += float(loss.detach())
            n_batches += 1
        scheduler.step()
        val_metrics, _, _ = evaluate(model, val_loader, device)
        history.append({"epoch": epoch,
                        "train_loss": round(running / max(1, n_batches), 4),
                        "val_accuracy": val_metrics["accuracy"],
                        "val_macro_f1": val_metrics["macro_f1"],
                        "seconds": round(time.time() - t0, 1)})
        _log(f"epoch {epoch}/{args.epochs} loss={running/max(1,n_batches):.4f} "
             f"val_acc={val_metrics['accuracy']:.4f} val_f1={val_metrics['macro_f1']:.4f} "
             f"({time.time()-t0:.0f}s)")
        if val_metrics["macro_f1"] > best_val:
            best_val = val_metrics["macro_f1"]
            torch.save({"model_state": model.state_dict(),
                        "num_classes": NUM_DAMAGE_CLASSES,
                        "classes": DAMAGE_CLASSES,
                        "epoch": epoch,
                        "val_macro_f1": best_val}, ckpt)
            _log(f"  -> saved new best checkpoint (val macro F1 {best_val:.4f})")

    model.load_state_dict(torch.load(ckpt, map_location=device)["model_state"])
    test_metrics, y_true, y_pred = evaluate(model, test_loader, device)
    _log(f"TEST metrics: accuracy={test_metrics['accuracy']} macro_f1={test_metrics['macro_f1']}")

    results = {
        "model": "ResNet-18 (ImageNet pretrained, fine-tuned)",
        "dataset": "xBD (xView2) building damage crops (3 merged classes)",
        "class_merge": XBD_SUBTYPE_MERGE,
        "crops_dir": str(CROPS_DIR.relative_to(PROJECT_ROOT)),
        "device": str(device),
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.lr,
        "parameters": count_parameters(model),
        "classes": DAMAGE_CLASSES,
        "n_train_samples": len(train_items),
        "n_validation_samples": len(val_items),
        "n_test_samples": len(test_items),
        "best_validation_macro_f1": round(best_val, 4),
        "test_metrics": test_metrics,
        "history": history,
    }
    write_metrics(WEIGHTS_DIR, results)
    _log(f"metrics written to {WEIGHTS_DIR / 'metrics.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
