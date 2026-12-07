"""Select the optimal segmentation threshold on the VALIDATION split.

The threshold is a hyper-parameter of the deployed pipeline, so it must be
chosen on the validation split (never on the test split) and then applied
unchanged to the test split.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(r"E:\FYP\flood-damage-assessment")
sys.path.insert(0, str(ROOT))

from ai_models.flood_segmentation.model import build_model

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def metrics(tp, fp, fn, tn):
    eps = 1e-9
    precision = tp / (tp + fp + eps)
    recall = tp / (tp + fn + eps)
    iou = tp / (tp + fp + fn + eps)
    dice = 2 * tp / (2 * tp + fp + fn + eps)
    f1 = 2 * precision * recall / (precision + recall + eps)
    accuracy = (tp + tn) / (tp + fp + fn + tn + eps)
    return iou, dice, precision, recall, f1, accuracy


def collect(split):
    d = ROOT / "data" / split / "flood"
    items = []
    for jpg in sorted(d.glob("*.jpg")):
        m = jpg.with_name(jpg.stem + "_mask.png")
        v = jpg.with_name(jpg.stem + "_valid.png")
        if m.exists() and v.exists():
            items.append((jpg, m, v))
    return items


def main():
    ck = torch.load(ROOT / "ai_models/flood_segmentation/weights/flood_unet.pt", map_location="cpu")
    model = build_model(ck.get("num_classes", 1), ck.get("base", 32))
    model.load_state_dict(ck["model_state"])
    model.eval()

    out = {}
    for split in ("validation", "test"):
        items = collect(split)
        probs, gts, valids = [], [], []
        for jpg, mp, vp in items:
            rgb = np.asarray(Image.open(jpg).convert("RGB"), dtype=np.uint8)
            gt = np.asarray(Image.open(mp)) > 127
            valid = np.asarray(Image.open(vp)) > 127
            x = np.transpose((rgb.astype(np.float32) / 255.0 - MEAN) / STD, (2, 0, 1))
            with torch.no_grad():
                p = torch.sigmoid(model(torch.from_numpy(x).unsqueeze(0)))[0, 0].numpy()
            probs.append(p[valid])
            gts.append(gt[valid])
            valids.append(valid)
        prob = np.concatenate(probs)
        gt = np.concatenate(gts)
        print(f"\n{split}: {len(items)} tiles, {gt.size} labelled pixels, "
              f"flood fraction {gt.mean():.4f}")
        rows = []
        for th in [0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70]:
            pred = prob >= th
            tp = float((pred & gt).sum())
            fp = float((pred & ~gt).sum())
            fn = float((~pred & gt).sum())
            tn = float((~pred & ~gt).sum())
            iou, dice, precision, recall, f1, accuracy = metrics(tp, fp, fn, tn)
            rows.append({"threshold": th, "iou": round(iou, 4), "dice": round(dice, 4),
                         "precision": round(precision, 4), "recall": round(recall, 4),
                         "f1": round(f1, 4), "accuracy": round(accuracy, 4)})
            print(f"  th={th:.2f}  IoU {iou:.4f}  Dice {dice:.4f}  P {precision:.4f}  "
                  f"R {recall:.4f}  F1 {f1:.4f}  Acc {accuracy:.4f}")
        out[split] = rows

    best = max(out["validation"], key=lambda r: r["iou"])
    print(f"\nBest threshold on the VALIDATION split: {best['threshold']} "
          f"(val IoU {best['iou']})")
    test_at_best = next((r for r in out["test"] if r["threshold"] == best["threshold"]), None)
    print(f"  -> test split at that threshold: {test_at_best}")
    out["selected_threshold"] = best["threshold"]
    out["selection_split"] = "validation"
    out["test_metrics_at_selected_threshold"] = test_at_best

    path = ROOT / "ai_models/flood_segmentation/weights/threshold_sweep.json"
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nwritten to {path}")

    # record the selected threshold inside metrics.json so that the API,
    # the PDF report and the documentation all agree on it
    metrics_path = ROOT / "ai_models/flood_segmentation/weights/metrics.json"
    if metrics_path.exists():
        payload = json.loads(metrics_path.read_text(encoding="utf-8"))
        payload["selected_decision_threshold"] = best["threshold"]
        payload["threshold_selection_split"] = "validation"
        payload["test_metrics_at_selected_threshold"] = test_at_best
        payload["threshold_sweep_file"] = "threshold_sweep.json"
        metrics_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"updated {metrics_path}")


if __name__ == "__main__":
    main()
