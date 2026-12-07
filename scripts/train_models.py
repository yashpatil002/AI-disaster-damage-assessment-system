"""Train every model used by the system and record the measured metrics.

Usage
-----
    python scripts/train_models.py --all
    python scripts/train_models.py --flood --damage
    python scripts/train_models.py --detector --epochs 30

The script is reproducible: every stage uses a fixed random seed and writes
its weights and ``metrics.json`` into the matching folder under
``ai_models/<task>/weights/``.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))


def _log(msg: str) -> None:
    print(f"[train_models] {msg}", flush=True)


def run(cmd: list[str], name: str) -> int:
    _log(f"=== {name} ===")
    _log(" ".join(cmd))
    t0 = time.time()
    proc = subprocess.run(cmd, cwd=str(PROJECT_ROOT))
    _log(f"=== {name} finished with exit code {proc.returncode} "
         f"({time.time() - t0:.0f}s) ===")
    return proc.returncode


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--flood", action="store_true")
    ap.add_argument("--damage", action="store_true")
    ap.add_argument("--detector", action="store_true")
    ap.add_argument("--flood-epochs", type=int, default=20)
    ap.add_argument("--damage-epochs", type=int, default=10)
    ap.add_argument("--detector-epochs", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--resume", action="store_true",
                    help="Continue the flood segmentation training from the "
                         "existing checkpoint instead of starting from scratch.")
    args = ap.parse_args()

    if not any([args.all, args.flood, args.damage, args.detector]):
        args.all = True

    py = sys.executable
    failures = []

    if args.all or args.damage:
        rc = run([py, "ai_models/damage_classification/train.py",
                  "--epochs", str(args.damage_epochs),
                  "--batch-size", "32",
                  "--device", args.device], "damage classification (ResNet-18 / xBD)")
        if rc != 0:
            failures.append("damage_classification")

    if args.all or args.detector:
        rc = run([py, "ai_models/building_detection/train.py",
                  "--epochs", str(args.detector_epochs),
                  "--batch-size", str(args.batch_size),
                  "--device", args.device], "building detection (YOLOv8n / xBD)")
        if rc != 0:
            failures.append("building_detection")

    if args.all or args.flood:
        flood_cmd = [py, "ai_models/flood_segmentation/train.py",
                     "--epochs", str(args.flood_epochs),
                     "--batch-size", str(args.batch_size),
                     "--device", args.device]
        if args.resume:
            flood_cmd.append("--resume")
        rc = run(flood_cmd, "flood segmentation (U-Net / Sen1Floods11)")
        if rc != 0:
            failures.append("flood_segmentation")

    if failures:
        _log("FAILED stages: " + ", ".join(failures))
        return 1
    _log("All requested training stages completed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
