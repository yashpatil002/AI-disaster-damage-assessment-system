"""Inject the *measured* model metrics into MODEL_DOCUMENTATION.md.

The metrics are read from the ``metrics.json`` files that the training
scripts write next to their checkpoints, so the documentation always reflects
what was actually measured - never a hand-written number.

Usage
-----
    python scripts/update_model_docs.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DOC = PROJECT_ROOT / "MODEL_DOCUMENTATION.md"
PLACEHOLDER = "<!--METRICS-->"


def _load(folder: str) -> dict | None:
    path = PROJECT_ROOT / "ai_models" / folder / "weights" / "metrics.json"
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None


def _table(rows: list[tuple[str, str]], header: tuple[str, str]) -> str:
    out = [f"| {header[0]} | {header[1]} |", "|---|---|"]
    for k, v in rows:
        out.append(f"| {k} | {v} |")
    return "\n".join(out)


def build_section() -> str:
    parts: list[str] = []

    # ---------------- segmentation ----------------
    seg = _load("flood_segmentation")
    parts.append("### 5.1 Floodwater segmentation — Sen1Floods11 + FloodNet test split\n")
    if seg is None:
        parts.append("_No segmentation metrics available (the model has not been trained yet)._\n")
    else:
        tm = seg.get("test_metrics", {})
        parts.append(
            f"Model: **{seg.get('model')}** &middot; "
            f"parameters: {seg.get('parameters'):,} &middot; "
            f"epochs: {seg.get('epochs')} &middot; "
            f"batch size: {seg.get('batch_size')} &middot; "
            f"device: {seg.get('device')}\n")
        parts.append(
            f"Trained on {seg.get('train_tiles')} tiles, validated on "
            f"{seg.get('validation_tiles')}, evaluated on "
            f"**{seg.get('test_tiles')} held-out test tiles** "
            f"(best validation IoU {seg.get('best_validation_iou')}).\n")
        sel = seg.get("selected_decision_threshold")
        at = seg.get("test_metrics_at_selected_threshold") or {}
        if sel is not None:
            parts.append(f"Deployed decision threshold: **{sel}** (selected on the "
                         "*validation* split, see section 2.5).\n")
            parts.append(_table([
                ("IoU", at.get("iou", "n/a")),
                ("Dice", at.get("dice", "n/a")),
                ("Precision", at.get("precision", "n/a")),
                ("Recall", at.get("recall", "n/a")),
                ("F1", at.get("f1", "n/a")),
                ("Accuracy", at.get("accuracy", "n/a")),
            ], ("Metric", f"Value at threshold {sel}")))
            parts.append("")
            parts.append("For reference, the metrics measured at the default threshold 0.50:\n")
            parts.append(_table([
                ("IoU", tm.get("iou", "n/a")),
                ("Dice", tm.get("dice", "n/a")),
                ("Precision", tm.get("precision", "n/a")),
                ("Recall", tm.get("recall", "n/a")),
                ("F1", tm.get("f1", "n/a")),
                ("Accuracy", tm.get("accuracy", "n/a")),
            ], ("Metric", "Value at threshold 0.50")))
        else:
            parts.append(_table([
                ("IoU", tm.get("iou", "n/a")),
                ("Dice", tm.get("dice", "n/a")),
                ("Precision", tm.get("precision", "n/a")),
                ("Recall", tm.get("recall", "n/a")),
                ("F1", tm.get("f1", "n/a")),
                ("Accuracy", tm.get("accuracy", "n/a")),
            ], ("Metric", "Value (held-out test split)")))
        parts.append("")

    # ---------------- detection ----------------
    det = _load("building_detection")
    parts.append("\n### 5.2 Building detection — xBD test split\n")
    if det is None:
        parts.append("_No detection metrics available (the model has not been trained yet)._\n")
    else:
        tm = det.get("test_metrics", {})
        parts.append(
            f"Model: **{det.get('model')}** &middot; epochs: {det.get('epochs')} &middot; "
            f"image size: {det.get('imgsz')} &middot; batch size: {det.get('batch_size')}\n")
        parts.append(
            f"Trained on {det.get('train_images')} chips, validated on "
            f"{det.get('validation_images')}, evaluated on "
            f"**{det.get('test_images')} held-out test chips**.\n")
        parts.append(_table([
            ("mAP@50", tm.get("mAP50", "n/a")),
            ("mAP@50:95", tm.get("mAP50_95", "n/a")),
            ("Precision", tm.get("precision", "n/a")),
            ("Recall", tm.get("recall", "n/a")),
        ], ("Metric", "Value (held-out test split)")))
        parts.append("")

    # ---------------- classification ----------------
    cls = _load("damage_classification")
    parts.append("\n### 5.3 Building damage classification — xBD test split\n")
    if cls is None:
        parts.append("_No damage-classification metrics available (the model has not been trained yet)._\n")
    else:
        tm = cls.get("test_metrics", {})
        parts.append(
            f"Model: **{cls.get('model')}** &middot; parameters: {cls.get('parameters'):,} &middot; "
            f"epochs: {cls.get('epochs')} &middot; batch size: {cls.get('batch_size')} &middot; "
            f"device: {cls.get('device')}\n")
        parts.append(
            f"Trained on {cls.get('n_train_samples')} crops, validated on "
            f"{cls.get('n_validation_samples')}, evaluated on "
            f"**{cls.get('n_test_samples')} held-out test crops** "
            f"(best validation macro F1 {cls.get('best_validation_macro_f1')}).\n")
        parts.append(_table([
            ("Accuracy", tm.get("accuracy", "n/a")),
            ("Macro precision", tm.get("macro_precision", "n/a")),
            ("Macro recall", tm.get("macro_recall", "n/a")),
            ("Macro F1", tm.get("macro_f1", "n/a")),
            ("Test samples", tm.get("n_test_samples", "n/a")),
        ], ("Metric", "Value (held-out test split)")))
        parts.append("")

        per_class = tm.get("per_class", {})
        if per_class:
            parts.append("\n**Per-class performance**\n")
            rows = []
            for cls_name, values in per_class.items():
                rows.append((
                    cls_name,
                    f"{values.get('precision', 'n/a')} / {values.get('recall', 'n/a')} / "
                    f"{values.get('f1-score', 'n/a')} (support {values.get('support', 'n/a')})",
                ))
            parts.append(_table(rows, ("Class", "Precision / Recall / F1 (support)")))
            parts.append("")

        cm = tm.get("confusion_matrix")
        labels = tm.get("confusion_matrix_labels")
        if cm and labels:
            parts.append("\n**Confusion matrix** (rows = true class, columns = predicted class)\n")
            header = "| true \\ predicted | " + " | ".join(labels) + " |"
            sep = "|---|" + "|".join(["---"] * len(labels)) + "|"
            parts.append(header)
            parts.append(sep)
            for label, row in zip(labels, cm):
                parts.append(f"| **{label}** | " + " | ".join(str(v) for v in row) + " |")
            parts.append("")

    # ---------------- training curves ----------------
    parts.append("\n### 5.4 Training history\n")
    for name, folder in (("Flood segmentation", "flood_segmentation"),
                          ("Damage classification", "damage_classification")):
        data = _load(folder)
        if not data or not data.get("history"):
            continue
        hist = data["history"]
        parts.append(f"\n**{name}**\n")
        parts.append("| Epoch | Train loss | Validation |")
        parts.append("|---|---|---|")
        for h in hist:
            if "val_iou" in h:
                val = f"val IoU {h['val_iou']} / Dice {h['val_dice']}"
            else:
                val = f"val acc {h.get('val_accuracy')} / macro F1 {h.get('val_macro_f1')}"
            parts.append(f"| {h['epoch']} | {h['train_loss']} | {val} |")
        parts.append("")

    return "\n".join(parts)


def main() -> int:
    if not DOC.exists():
        print(f"{DOC} not found")
        return 1
    text = DOC.read_text(encoding="utf-8")
    section = build_section()
    if PLACEHOLDER in text:
        text = text.replace(PLACEHOLDER, section)
    else:
        # replace the previously injected section
        start = text.find("### 5.1 Floodwater segmentation")
        end = text.find("\n---\n\n## 6. Severity assessment rules")
        if start == -1 or end == -1:
            print("Could not locate the metrics section - add the <!--METRICS--> marker.")
            return 1
        text = text[:start] + section.rstrip() + text[end:]
    DOC.write_text(text, encoding="utf-8")
    print(f"Updated {DOC} with the measured metrics.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
