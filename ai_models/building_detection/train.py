"""Train the YOLOv8 building detector on the xBD dataset.

The detector is intentionally a *single class* detector (``building``): the
damage level of each detected building is produced by the separate ResNet-18
damage classifier, which keeps the two responsibilities cleanly separated and
matches how the xBD annotations are structured.

Usage
-----
    python ai_models/building_detection/train.py --epochs 40 --imgsz 640
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

DATA_DIR = PROJECT_ROOT / "data"
ANNOT_DIR = DATA_DIR / "annotations"
YOLO_DIR = ANNOT_DIR / "xbd_yolo"
WEIGHTS_DIR = PROJECT_ROOT / "ai_models" / "building_detection" / "weights"


def _log(msg: str) -> None:
    print(f"[train_building_det] {msg}", flush=True)


def write_dataset_yaml(path: Path) -> Path:
    yaml_path = ANNOT_DIR / "xbd_dataset.yaml"
    yaml_path.write_text(
        f"path: {YOLO_DIR.as_posix()}\n"
        "train: train/images\n"
        "val: validation/images\n"
        "test: test/images\n"
        "names:\n"
        "  0: building\n",
        encoding="utf-8")
    return yaml_path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--patience", type=int, default=15)
    ap.add_argument("--model", default="yolov8n.pt")
    args = ap.parse_args()

    if not (YOLO_DIR / "train" / "images").exists():
        raise SystemExit(f"YOLO dataset not found at {YOLO_DIR}. "
                         "Run scripts/prepare_dataset.py --dataset xbd first.")

    n_train = len(list((YOLO_DIR / "train" / "images").glob("*.png")))
    n_val = len(list((YOLO_DIR / "validation" / "images").glob("*.png")))
    n_test = len(list((YOLO_DIR / "test" / "images").glob("*.png")))
    _log(f"dataset: train={n_train} val={n_val} test={n_test}")

    yaml_path = write_dataset_yaml(ANNOT_DIR)

    from ultralytics import YOLO

    resolved = _resolve_device(args.device)
    device = 0 if resolved.type == "cuda" else "cpu"
    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)

    # Prefer the locally cached COCO base checkpoint; fall back to the
    # ultralytics name so that the script also works on a fresh machine
    # (ultralytics downloads it automatically in that case).
    base = WEIGHTS_DIR / "base" / "yolov8n.pt"
    model_source = str(base) if base.exists() else args.model
    _log(f"base checkpoint: {model_source}")
    model = YOLO(model_source)
    model.train(
        data=str(yaml_path),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch_size,
        device=device,
        workers=args.workers,
        patience=args.patience,
        project=str(PROJECT_ROOT / "ai_models" / "building_detection" / "runs"),
        name="xbd_building_detector",
        exist_ok=True,
        seed=42,
        verbose=True,
        pretrained=True,
    )

    best = WEIGHTS_DIR / "building_yolov8n.pt"
    best.parent.mkdir(parents=True, exist_ok=True)
    src = (PROJECT_ROOT / "ai_models" / "building_detection" / "runs" /
           "xbd_building_detector" / "weights" / "best.pt")
    if src.exists():
        src.replace(best)
        _log(f"best weights moved to {best}")
    else:
        last = src.parent / "last.pt"
        if last.exists():
            last.replace(best)
            _log(f"last weights moved to {best} (no best.pt present)")

    # ---------------- evaluation on the held-out test split ----------------
    metrics: dict = {}
    if best.exists():
        trained = YOLO(str(best))
        res = trained.val(data=str(yaml_path), split="test", imgsz=args.imgsz,
                          device=device, workers=args.workers, verbose=False,
                          project=str(PROJECT_ROOT / "ai_models" / "building_detection" / "runs"),
                          name="xbd_building_detector_test", exist_ok=True)
        box = getattr(res, "box", None)
        if box is not None:
            metrics = {
                "mAP50": round(float(box.map50), 4),
                "mAP50_95": round(float(box.map), 4),
                "precision": round(float(box.mp), 4),
                "recall": round(float(box.mr), 4),
            }
        else:
            metrics = {"note": "no box metrics returned"}
        _log(f"TEST detection metrics: {metrics}")

    results = {
        "model": "YOLOv8n (nano) building detector",
        "dataset": "xBD (xView2) building polygons",
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "batch_size": args.batch_size,
        "classes": ["building"],
        "train_images": n_train,
        "validation_images": n_val,
        "test_images": n_test,
        "test_metrics": metrics,
    }
    (WEIGHTS_DIR / "metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    _log(f"metrics written to {WEIGHTS_DIR / 'metrics.json'}")
    return 0


def _cuda_available() -> bool:
    try:
        import torch
        return torch.cuda.is_available()
    except Exception:
        return False


def _resolve_device(spec: str):
    """Resolve the Ultralytics device string ('0' for CUDA, 'cpu' otherwise)."""
    from ai_models.training.common import resolve_device

    return resolve_device(spec)


if __name__ == "__main__":
    sys.exit(main())
