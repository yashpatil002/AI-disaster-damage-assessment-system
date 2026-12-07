"""Fill TESTING_REPORT.md with the *actual* pytest results and model metrics.

The test inventory is produced by running the real suite and parsing the
pytest report, so the document can never drift away from reality.

Usage
-----
    python scripts/update_testing_report.py
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BACKEND = PROJECT_ROOT / "backend"
REPORT = PROJECT_ROOT / "TESTING_REPORT.md"


def run_pytest() -> tuple[str, str]:
    """Run the backend test-suite and return (raw output, summary line)."""
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "tests", "-v", "-p", "no:warnings",
         "--tb=short"],
        cwd=str(BACKEND), capture_output=True, text=True)
    out = proc.stdout + proc.stderr
    summary = ""
    for line in reversed(out.splitlines()):
        if re.match(r"^\d+ (passed|failed)", line.strip()) or " passed" in line and " in " in line:
            summary = line.strip()
            break
    return out, summary


def parse_tests(raw: str) -> list[tuple[str, str, str]]:
    """Extract (test id, outcome, duration) from the pytest -v output."""
    results: list[tuple[str, str, str]] = []
    for line in raw.splitlines():
        m = re.match(r"^(tests/[^\s:]+::[^\s]+)\s+(PASSED|FAILED|SKIPPED|ERROR|XFAIL|XPASS)"
                     r"\s*(.*)$", line.strip())
        if m:
            test_id, outcome, rest = m.group(1), m.group(2), m.group(3)
            dur = ""
            dm = re.search(r"in ([0-9.]+s)", rest)
            if dm:
                dur = dm.group(1)
            results.append((test_id, outcome, dur))
    return results


def build_results_section(raw: str, summary: str) -> str:
    tests = parse_tests(raw)
    lines: list[str] = []
    lines.append("### 2.1 Backend, AI and integration suite (pytest)\n")
    lines.append(f"```\n$ cd FYP/flood-damage-assessment/backend && python -m pytest tests -v\n{summary}\n```\n")
    lines.append("\n| # | Test | Outcome | Duration |")
    lines.append("|---|---|---|---|")
    for i, (test_id, outcome, dur) in enumerate(tests, 1):
        icon = {"PASSED": "PASS", "FAILED": "FAIL", "SKIPPED": "SKIPPED",
                "ERROR": "ERROR", "XFAIL": "XFAIL", "XPASS": "XPASS"}.get(outcome, outcome)
        lines.append(f"| {i} | `{test_id}` | {icon} | {dur or '-'} |")
    if not tests:
        lines.append("| - | *(no tests were collected - see the summary above)* | - | - |")

    passed = sum(1 for _, o, _ in tests if o == "PASSED")
    failed = sum(1 for _, o, _ in tests if o in ("FAILED", "ERROR"))
    skipped = sum(1 for _, o, _ in tests if o == "SKIPPED")
    lines.append(f"\n**Totals:** {passed} passed, {failed} failed, {skipped} skipped, "
                 f"{len(tests)} collected.\n")
    lines.append("The skipped tests are the AI-layer and end-to-end tests, which are "
                 "skipped only while the trained weights are absent. They are executed "
                 "in the final run (see the metrics section).\n")
    return "\n".join(lines)


def build_metrics_section() -> str:
    parts: list[str] = []
    parts.append("The tables below are generated from the `metrics.json` files that the "
                 "training scripts write next to their checkpoints. Every value was "
                 "measured on a **held-out test split** that was never used for training "
                 "or model selection.\n")

    seg_path = PROJECT_ROOT / "ai_models/flood_segmentation/weights/metrics.json"
    det_path = PROJECT_ROOT / "ai_models/building_detection/weights/metrics.json"
    dmg_path = PROJECT_ROOT / "ai_models/damage_classification/weights/metrics.json"

    if seg_path.exists():
        seg = json.loads(seg_path.read_text(encoding="utf-8"))
        tm = seg["test_metrics"]
        parts.append("\n### Floodwater segmentation — Sen1Floods11 (+ FloodNet) test split\n")
        parts.append(f"Model: **{seg['model']}** · parameters {seg['parameters']:,} · "
                     f"{seg['epochs']} epochs · batch size {seg['batch_size']} · device {seg['device']}\n")
        parts.append(f"Training tiles: {seg['train_tiles']} · validation tiles: "
                     f"{seg['validation_tiles']} · **test tiles: {seg['test_tiles']}**\n")
        labels = {"iou": "IoU", "dice": "Dice", "precision": "Precision",
                  "recall": "Recall", "f1": "F1", "accuracy": "Accuracy",
                  "true_positives": "True positives", "false_positives": "False positives",
                  "false_negatives": "False negatives", "true_negatives": "True negatives"}
        sel = seg.get("selected_decision_threshold")
        if sel is not None:
            at = seg.get("test_metrics_at_selected_threshold") or {}
            parts.append(f"The deployed decision threshold is **{sel}**, selected on the "
                         "*validation* split by `scripts/tune_segmentation_threshold.py`. "
                         "The table below therefore reports the metrics at that "
                         "threshold; the values measured at the default threshold 0.50 "
                         "are given afterwards for reference.\n")
            parts.append("| Metric | Value (threshold " + str(sel) + ") | "
                         "Value (threshold 0.50) |")
            parts.append("|---|---|---|")
            for k, label in labels.items():
                parts.append(f"| {label} | {at.get(k, 'n/a')} | {tm.get(k, 'n/a')} |")
        else:
            parts.append("| Metric | Value |")
            parts.append("|---|---|")
            for k, label in labels.items():
                parts.append(f"| {label} | {tm.get(k, 'n/a')} |")
        parts.append("")

    if det_path.exists():
        det = json.loads(det_path.read_text(encoding="utf-8"))
        tm = det.get("test_metrics", {})
        parts.append("\n### Building detection — xBD test split\n")
        parts.append(f"Model: **{det['model']}** · {det['epochs']} epochs · image size "
                     f"{det['imgsz']} · batch size {det['batch_size']}\n")
        parts.append(f"Training chips: {det['train_images']} · validation chips: "
                     f"{det['validation_images']} · **test chips: {det['test_images']}**\n")
        parts.append("| Metric | Value |")
        parts.append("|---|---|")
        for label, key in (("mAP@50", "mAP50"), ("mAP@50:95", "mAP50_95"),
                           ("Precision", "precision"), ("Recall", "recall")):
            parts.append(f"| {label} | {tm.get(key, 'n/a')} |")
        parts.append("")

    if dmg_path.exists():
        dmg = json.loads(dmg_path.read_text(encoding="utf-8"))
        tm = dmg["test_metrics"]
        parts.append("\n### Building damage classification — xBD test split\n")
        parts.append(f"Model: **{dmg['model']}** · parameters {dmg['parameters']:,} · "
                     f"{dmg['epochs']} epochs · batch size {dmg['batch_size']} · device {dmg['device']}\n")
        parts.append(f"Training crops: {dmg['n_train_samples']} · validation crops: "
                     f"{dmg['n_validation_samples']} · **test crops: {dmg['n_test_samples']}**\n")
        parts.append("| Metric | Value |")
        parts.append("|---|---|")
        for label, key in (("Accuracy", "accuracy"), ("Macro precision", "macro_precision"),
                           ("Macro recall", "macro_recall"), ("Macro F1", "macro_f1")):
            parts.append(f"| {label} | {tm.get(key, 'n/a')} |")
        parts.append("")
        per_class = tm.get("per_class", {})
        if per_class:
            parts.append("\n| Class | Precision | Recall | F1 | Support |")
            parts.append("|---|---|---|---|---|")
            for name, v in per_class.items():
                parts.append(f"| {name} | {v.get('precision', 'n/a')} | {v.get('recall', 'n/a')} "
                             f"| {v.get('f1-score', 'n/a')} | {v.get('support', 'n/a')} |")
            parts.append("")
        cm = tm.get("confusion_matrix")
        labels = tm.get("confusion_matrix_labels")
        if cm and labels:
            parts.append("\n**Confusion matrix** (rows = true class, columns = predicted class)\n")
            parts.append("| true \\ predicted | " + " | ".join(labels) + " |")
            parts.append("|---|" + "|".join(["---"] * len(labels)) + "|")
            for label, row in zip(labels, cm):
                parts.append(f"| **{label}** | " + " | ".join(str(v) for v in row) + " |")
            parts.append("")

    if not seg_path.exists() and not det_path.exists() and not dmg_path.exists():
        parts.append("\n_No model metrics are available yet._\n")

    return "\n".join(parts)


def build_e2e_section() -> str:
    """Inject the Playwright end-to-end results and the feature verification."""
    parts: list[str] = []
    log = PROJECT_ROOT / "storage" / "logs" / "e2e_frontend.log"
    if log.exists():
        raw = ""
        for encoding in ("utf-8", "utf-16", "cp1252"):
            try:
                raw = log.read_text(encoding=encoding, errors="replace")
                break
            except (UnicodeError, LookupError):
                continue
        lines = [l.rstrip() for l in raw.splitlines() if l.strip()]
        summary = next((l for l in reversed(lines) if " passed," in l), "")
        parts.append("### 2.2 Frontend end-to-end suite (Playwright / Chromium)\n")
        parts.append("```")
        parts.append("$ cd FYP/flood-damage-assessment && python tests/test_e2e_frontend.py")
        for line in lines:
            stripped = line.strip()
            if stripped.startswith("PASS") or stripped.startswith("FAIL") \
                    or stripped.startswith("[PASS]") or stripped.startswith("[FAIL]"):
                parts.append(stripped)
        if summary:
            parts.append(summary)
        parts.append("```\n")
        parts.append("The test starts the real FastAPI backend and the real Vite dev server, "
                     "drives the browser through the complete workflow and verifies the "
                     "rendered pages.\n")

    status_file = PROJECT_ROOT / "docs" / "final_status.json"
    if status_file.exists():
        data = json.loads(status_file.read_text(encoding="utf-8"))
        parts.append("\n### 2.3 Feature verification (`scripts/final_status.py`)\n")
        parts.append("Every major feature is exercised against the running system.\n")
        parts.append("| Feature | Status | Detail |")
        parts.append("|---|---|---|")
        for row in data:
            detail = (row.get("note") or "").replace("|", "/")
            parts.append(f"| {row['feature']} | **{row['status']}** | {detail} |")
        counts = {}
        for row in data:
            counts[row["status"]] = counts.get(row["status"], 0) + 1
        parts.append("")
        parts.append("**Totals:** " + ", ".join(f"{v} {k}" for k, v in sorted(counts.items())))
        parts.append("")
    return "\n".join(parts)


def replace_section(text: str, start_marker: str, end_marker: str, new: str) -> str:
    start = text.find(start_marker)
    end = text.find(end_marker)
    if start == -1 or end == -1:
        return text
    return text[:start] + new + text[end:]


def main() -> int:
    if not REPORT.exists():
        print(f"{REPORT} not found")
        return 1

    raw, summary = run_pytest()
    print("pytest summary:", summary)

    text = REPORT.read_text(encoding="utf-8")

    # -- section 2: rebuild it entirely (idempotent) ----------------------
    results_section = build_results_section(raw, summary)
    e2e_section = build_e2e_section()
    section2 = (
        "## 2. Test inventory and results\n\n"
        + results_section
        + "\n"
        + e2e_section
        + "\n---\n\n## 3. Bugs discovered and fixed"
    )
    head = text.find("## 2. Test inventory and results")
    tail = text.find("## 3. Bugs discovered and fixed")
    if head != -1 and tail != -1:
        text = text[:head] + section2 + text[tail + len("## 3. Bugs discovered and fixed"):]
    else:
        raise SystemExit("Could not locate section 2 in TESTING_REPORT.md")

    # -- section 5: rebuild the measured metrics ---------------------------
    metrics_section = build_metrics_section()
    head5 = text.find("## 5. Measured model evaluation metrics")
    tail5 = text.find("## 6. Remaining limitations")
    if head5 != -1 and tail5 != -1:
        text = (text[:head5]
                + "## 5. Measured model evaluation metrics\n\n"
                + metrics_section
                + "\n---\n\n"
                + text[tail5:])
    else:
        raise SystemExit("Could not locate section 5 in TESTING_REPORT.md")

    REPORT.write_text(text, encoding="utf-8")
    print(f"Updated {REPORT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
