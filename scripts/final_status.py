"""Verify every major feature of the system and print an honest status table.

The script starts the backend, exercises every API endpoint with real data
from the downloaded datasets and checks the artefacts that are produced.  The
resulting table is what is reproduced in the final delivery summary and in
``TESTING_REPORT.md``.

Usage
-----
    python scripts/final_status.py
"""
from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = PROJECT_ROOT / "backend"
PORT = int(os.environ.get("STATUS_PORT", "8011"))
BASE = f"http://127.0.0.1:{PORT}"

FLOOD_W = PROJECT_ROOT / "ai_models/flood_segmentation/weights/flood_unet.pt"
DET_W = PROJECT_ROOT / "ai_models/building_detection/weights/building_yolov8n.pt"
DMG_W = PROJECT_ROOT / "ai_models/damage_classification/weights/damage_resnet18.pt"

RAW_XBD = PROJECT_ROOT / "data/raw/xbd"
RAW_SEN1 = PROJECT_ROOT / "data/raw/sen1floods11/v1.1/data/flood_events/HandLabeled/S2Hand"

rows: list[tuple[str, str, str]] = []


def add(feature: str, status: str, note: str = "") -> None:
    rows.append((feature, status, note))
    print(f"{status:8s} | {feature}" + (f" | {note}" if note else ""), flush=True)


def wait_port(port: int, timeout: float = 90.0) -> bool:
    end = time.time() + timeout
    while time.time() < end:
        with socket.socket() as s:
            s.settimeout(1)
            if s.connect_ex(("127.0.0.1", port)) == 0:
                return True
        time.sleep(0.5)
    return False


def get(path: str):
    req = urllib.request.Request(BASE + path)
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            return resp.status, resp.read()
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read()
    except Exception as exc:
        return 0, str(exc).encode()


def post_json(path: str, payload: dict):
    data = json.dumps(payload).encode()
    req = urllib.request.Request(BASE + path, data=data,
                                 headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=600) as resp:
            return resp.status, json.loads(resp.read() or b"{}")
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read() or b"{}")
    except Exception as exc:
        return 0, {"error": str(exc)}


def post_multipart(path: str, files: dict[str, tuple[str, bytes]]):
    boundary = "----FloodStatusBoundary7f3a"
    body = b""
    for field, (name, payload) in files.items():
        body += (f"--{boundary}\r\n"
                 f'Content-Disposition: form-data; name="{field}"; filename="{name}"\r\n'
                 f"Content-Type: image/png\r\n\r\n").encode()
        body += payload + b"\r\n"
    body += f"--{boundary}--\r\n".encode()
    req = urllib.request.Request(BASE + path, data=body, method="POST",
                                 headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
    try:
        with urllib.request.urlopen(req, timeout=900) as resp:
            return resp.status, json.loads(resp.read() or b"{}")
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read() or b"{}")
    except Exception as exc:
        return 0, {"error": str(exc)}


def real_image() -> Path | None:
    if RAW_XBD.exists():
        files = sorted(p for p in RAW_XBD.rglob("*_post_disaster.png") if ".cache" not in p.parts)
        if files:
            return files[0]
    if RAW_SEN1.exists():
        files = sorted(RAW_SEN1.glob("*_S2Hand.tif"))
        if files:
            return files[0]
    return None


def main() -> int:
    backend = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", str(PORT)],
        cwd=str(BACKEND_DIR), stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
    try:
        if not wait_port(PORT):
            print("backend did not start")
            return 1

        # ---------------- static artefacts ----------------
        add("Project structure complete",
            "PASS" if (PROJECT_ROOT / "README.md").exists()
            and (PROJECT_ROOT / "DATASET_DOCUMENTATION.md").exists()
            and (PROJECT_ROOT / "MODEL_DOCUMENTATION.md").exists()
            and (PROJECT_ROOT / "TESTING_REPORT.md").exists() else "PARTIAL",
            "documentation files present")

        add("Real datasets downloaded",
            "PASS" if RAW_XBD.exists() and RAW_SEN1.exists() else "NOT IMPLEMENTED",
            f"xBD {len(list(RAW_XBD.rglob('*_post_disaster.png'))) if RAW_XBD.exists() else 0} post images, "
            f"Sen1Floods11 {len(list(RAW_SEN1.glob('*_S2Hand.tif'))) if RAW_SEN1.exists() else 0} chips")

        add("Flood segmentation model trained",
            "PASS" if FLOOD_W.exists() else "NOT IMPLEMENTED",
            str(FLOOD_W.relative_to(PROJECT_ROOT)))
        add("Building detection model trained",
            "PASS" if DET_W.exists() else "NOT IMPLEMENTED",
            str(DET_W.relative_to(PROJECT_ROOT)))
        add("Damage classification model trained",
            "PASS" if DMG_W.exists() else "NOT IMPLEMENTED",
            str(DMG_W.relative_to(PROJECT_ROOT)))

        metrics = {}
        for name, folder in (("flood", "flood_segmentation"), ("detection", "building_detection"),
                             ("damage", "damage_classification")):
            m = PROJECT_ROOT / "ai_models" / folder / "weights" / "metrics.json"
            if m.exists():
                data = json.loads(m.read_text(encoding="utf-8"))
                metrics[name] = data.get("test_metrics", {})
        add("Measured evaluation metrics recorded",
            "PASS" if len(metrics) == 3 else "PARTIAL",
            ", ".join(f"{k}: {len(v)} metrics" for k, v in metrics.items()) or "none")

        # ---------------- API ----------------
        status, body = get("/api/health")
        health = json.loads(body) if status == 200 else {}
        add("GET /api/health", "PASS" if status == 200 else "FAIL", f"status {status}")

        status, body = get("/api/assessments")
        add("GET /api/assessments", "PASS" if status == 200 else "FAIL", f"status {status}")

        status, body = get("/api/dashboard/stats")
        stats = json.loads(body) if status == 200 else {}
        add("GET /api/dashboard/stats", "PASS" if status == 200 else "FAIL",
            f"status {status}, has_data={stats.get('has_data')}")

        status, body = get("/api/reports")
        add("GET /api/reports", "PASS" if status == 200 else "FAIL", f"status {status}")

        # invalid upload must be rejected
        status, body = post_multipart("/api/assessments/upload",
                                      {"file": ("evil.exe", b"MZ not an image")})
        add("Invalid upload rejected", "PASS" if status in (415, 422) else "FAIL", f"status {status}")

        image = real_image()
        if image is None:
            add("Full analysis workflow", "NOT IMPLEMENTED", "no real dataset image on disk")
        else:
            payload = image.read_bytes()
            status, upload = post_multipart("/api/assessments/upload",
                                            {"file": (image.name, payload)})
            if status != 201:
                add("POST /api/assessments/upload", "FAIL", f"status {status}: {upload}")
            else:
                aid = upload["assessment_id"]
                add("POST /api/assessments/upload", "PASS", f"assessment {aid}")

                status, result = post_json("/api/assessments/analyze",
                                           {"assessment_id": aid, "synchronous": True,
                                            "latitude": 29.76, "longitude": -95.37,
                                            "location_label": "status check"})
                add("POST /api/assessments/analyze", "PASS" if status in (200, 202) else "FAIL",
                    f"status {status}")

                status, body = get(f"/api/assessments/{aid}")
                detail = json.loads(body) if status == 200 else {}
                completed = detail.get("analysis_status") == "completed"
                add("GET /api/assessments/{id}", "PASS" if status == 200 else "FAIL",
                    f"status {status}, state={detail.get('analysis_status')}")
                add("Floodwater segmentation output",
                    "PASS" if completed and detail.get("flood_coverage_pct") is not None else "FAIL",
                    f"coverage {detail.get('flood_coverage_pct')}%")
                add("Building detection output",
                    "PASS" if completed and detail.get("buildings_detected") is not None else "FAIL",
                    f"{detail.get('buildings_detected')} buildings")
                add("Building damage classification output",
                    "PASS" if completed and len(detail.get("detections", [])) ==
                    detail.get("buildings_detected") else "FAIL",
                    f"{len(detail.get('detections', []))} classified buildings")
                add("Damage severity assessment",
                    "PASS" if completed and detail.get("overall_severity") in
                    ("Low", "Moderate", "High", "Severe") else "FAIL",
                    f"{detail.get('overall_severity')} ({detail.get('severity_score')})")
                add("Model confidence & uncertainty",
                    "PASS" if completed and detail.get("model_confidence") is not None else "FAIL",
                    f"confidence {detail.get('model_confidence')}")
                add("Visual artefacts produced",
                    "PASS" if completed and all(detail.get("artifacts", {}).get(k)
                                                for k in ("original", "segmentation", "detection",
                                                          "annotated", "heatmap")) else "FAIL",
                    ", ".join(detail.get("artifacts", {}).keys()))
                add("Grad-CAM explanations",
                    "PASS" if completed and len(detail.get("explanations", [])) > 0 else "PARTIAL",
                    f"{len(detail.get('explanations', []))} explanations")

                status, report = post_json(f"/api/reports/generate/{aid}", {})
                if status == 201:
                    add("POST /api/reports/generate/{id}", "PASS", report.get("filename", ""))
                    status, payload_bytes = get(f"/api/reports/{report['id']}/download")
                    is_pdf = payload_bytes[:4] == b"%PDF"
                    add("GET /api/reports/{id}/download", "PASS" if status == 200 and is_pdf else "FAIL",
                        f"status {status}, {len(payload_bytes)} bytes, PDF={is_pdf}")
                else:
                    add("POST /api/reports/generate/{id}", "FAIL", f"status {status}: {report}")

                status, _ = get(f"/api/assessments/{aid}")
                req = urllib.request.Request(BASE + f"/api/assessments/{aid}", method="DELETE")
                with urllib.request.urlopen(req, timeout=120) as resp:
                    del_status = resp.status
                status, _ = get(f"/api/assessments/{aid}")
                add("DELETE /api/assessments/{id}",
                    "PASS" if del_status == 200 and status == 404 else "FAIL",
                    f"deleted={del_status}, afterwards={status}")

        # comparison
        if RAW_XBD.exists():
            pre = sorted(p for p in RAW_XBD.rglob("*_pre_disaster.png") if ".cache" not in p.parts)
            post = sorted(p for p in RAW_XBD.rglob("*_post_disaster.png") if ".cache" not in p.parts)
            if pre and post:
                status, cmp_result = post_multipart("/api/assessments/compare", {
                    "pre_image": (pre[0].name, pre[0].read_bytes()),
                    "post_image": (post[0].name, post[0].read_bytes()),
                })
                ok = status == 200 and "changed_pixel_pct" in cmp_result
                add("POST /api/assessments/compare", "PASS" if ok else "FAIL",
                    f"status {status}, changed {cmp_result.get('changed_pixel_pct')}%" if ok else str(cmp_result)[:120])
            else:
                add("POST /api/assessments/compare", "PARTIAL", "no pre/post pair available")
        else:
            add("POST /api/assessments/compare", "PARTIAL", "xBD imagery not available")

        # frontend build
        dist = PROJECT_ROOT / "frontend" / "dist" / "index.html"
        add("Frontend production build", "PASS" if dist.exists() else "NOT IMPLEMENTED",
            "frontend/dist/index.html")

    finally:
        try:
            backend.terminate()
            backend.wait(timeout=15)
        except Exception:
            pass

    print("\n===== FINAL STATUS =====")
    counts = {"PASS": 0, "PARTIAL": 0, "FAIL": 0, "NOT IMPLEMENTED": 0}
    for feature, status, note in rows:
        counts[status] = counts.get(status, 0) + 1
        print(f"| {feature} | {status} | {note} |")
    print("\n" + json.dumps(counts, indent=2))
    out = PROJECT_ROOT / "docs" / "final_status.json"
    out.write_text(json.dumps([{"feature": f, "status": s, "note": n} for f, s, n in rows],
                               indent=2), encoding="utf-8")
    print(f"\nwritten to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
