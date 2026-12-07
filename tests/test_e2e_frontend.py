"""End-to-end browser test of the complete user workflow.

The test starts the real FastAPI backend and the real Vite dev server, then
drives the application with Playwright/Chromium:

    dashboard -> sidebar navigation -> new assessment -> upload -> analyse ->
    results (visuals, charts, detections) -> history -> map -> PDF report

Run it from the project root:

    python tests/test_e2e_frontend.py

Requirements: ``pip install playwright`` and ``python -m playwright install chromium``.
The test is skipped automatically when the trained model weights are missing
(the analysis step would otherwise fail) or when Playwright is unavailable.
"""
from __future__ import annotations

import os
import socket
import subprocess
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = PROJECT_ROOT / "backend"
FRONTEND_DIR = PROJECT_ROOT / "frontend"

BACKEND_PORT = int(os.environ.get("E2E_BACKEND_PORT", "8000"))
FRONTEND_PORT = int(os.environ.get("E2E_FRONTEND_PORT", "5173"))

FLOOD_WEIGHTS = PROJECT_ROOT / "ai_models" / "flood_segmentation" / "weights" / "flood_unet.pt"
DET_WEIGHTS = PROJECT_ROOT / "ai_models" / "building_detection" / "weights" / "building_yolov8n.pt"
DAMAGE_WEIGHTS = PROJECT_ROOT / "ai_models" / "damage_classification" / "weights" / "damage_resnet18.pt"

RAW_XBD = PROJECT_ROOT / "data" / "raw" / "xbd"

PASS, FAIL = "PASS", "FAIL"
results: list[tuple[str, str, str]] = []


LOG_PATH = PROJECT_ROOT / "storage" / "logs" / "e2e_frontend.log"


def record(name: str, status: str, detail: str = "") -> None:
    results.append((name, status, detail))
    line = f"[{status}] {name}" + (f" - {detail}" if detail else "")
    print(line, flush=True)
    try:
        LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        with LOG_PATH.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")
    except OSError:
        pass


def _port_open(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(1.0)
        return s.connect_ex(("127.0.0.1", port)) == 0


def _wait_for_port(port: int, timeout: float = 90.0) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if _port_open(port):
            return True
        time.sleep(0.7)
    return False


def _real_image() -> Path | None:
    if RAW_XBD.exists():
        files = sorted(p for p in RAW_XBD.rglob("*_post_disaster.png") if ".cache" not in p.parts)
        if files:
            return files[0]
    return None


def main() -> int:
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        print("Playwright is not installed - skipping the browser test.")
        print("Install it with:  pip install playwright && python -m playwright install chromium")
        return 0

    weights_ok = FLOOD_WEIGHTS.exists() and DET_WEIGHTS.exists() and DAMAGE_WEIGHTS.exists()
    image = _real_image()

    try:
        LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        LOG_PATH.write_text("", encoding="utf-8")
    except OSError:
        pass

    backend = None
    frontend = None
    try:
        # ---------------- start backend ----------------
        print("Starting the backend ...")
        backend = subprocess.Popen(
            [sys.executable, "-m", "uvicorn", "app.main:app",
             "--host", "127.0.0.1", "--port", str(BACKEND_PORT)],
            cwd=str(BACKEND_DIR),
            stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT,
        )
        if not _wait_for_port(BACKEND_PORT):
            record("backend startup", FAIL, "backend did not start in time")
            return 1
        record("backend startup", PASS, f"http://127.0.0.1:{BACKEND_PORT}")

        # ---------------- start frontend ----------------
        print("Starting the Vite dev server ...")
        frontend = subprocess.Popen(
            ["npm", "run", "dev", "--", "--port", str(FRONTEND_PORT), "--host", "127.0.0.1"],
            cwd=str(FRONTEND_DIR),
            stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT,
            shell=True,
        )
        if not _wait_for_port(FRONTEND_PORT, timeout=120):
            record("frontend startup", FAIL, "Vite dev server did not start in time")
            return 1
        record("frontend startup", PASS, f"http://127.0.0.1:{FRONTEND_PORT}")

        base = f"http://127.0.0.1:{FRONTEND_PORT}"
        api_base = f"http://127.0.0.1:{BACKEND_PORT}"

        with sync_playwright() as pw:
            browser = pw.chromium.launch()
            page = browser.new_page(viewport={"width": 1440, "height": 900})
            console_errors: list[str] = []
            page.on("console", lambda m: console_errors.append(m.text)
                    if m.type == "error" else None)
            page.on("pageerror", lambda e: console_errors.append(str(e)))

            # ---------- 1. dashboard ----------
            page.goto(base, wait_until="networkidle")
            record("dashboard loads", PASS if page.locator("h1").count() > 0 else FAIL,
                   page.locator("h1").first.inner_text() if page.locator("h1").count() else "")

            # ---------- 2. sidebar navigation ----------
            nav_targets = [
                ("New Assessment", "/new-assessment"),
                ("Before / After", "/compare"),
                ("Geographical Map", "/map"),
                ("Assessment History", "/history"),
                ("Reports", "/reports"),
                ("About the Project", "/about"),
            ]
            for label, expected in nav_targets:
                page.get_by_role("link", name=label).first.click()
                page.wait_for_timeout(400)
                ok = expected in page.url
                record(f"sidebar -> {label}", PASS if ok else FAIL, page.url)

            # ---------- 3. upload ----------
            page.goto(f"{base}/new-assessment", wait_until="networkidle")
            if image is None:
                record("upload a real dataset image", FAIL, "no real dataset image on disk")
            else:
                page.set_input_files("input[type=file]", str(image))
                page.wait_for_timeout(1200)
                has_preview = page.locator("img[alt='Selected preview']").count() > 0
                record("image preview appears", PASS if has_preview else FAIL, image.name)

                # supply coordinates so that the assessment also appears on the map
                page.fill("#lat", "29.7604")
                page.fill("#lon", "-95.3698")
                page.fill("#loc", "E2E test location - Harris County, Texas")
                record("geolocation fields accept input", PASS, "lat/lon/location")

                # ---------- 4. run the analysis ----------
                page.get_by_role("button", name="Run AI damage assessment").click()
                page.wait_for_timeout(2500)
                progressed = page.url
                # The analysis may already have finished on a fast machine, in
                # which case the app has redirected straight to the results.
                started = "/analysis/" in progressed or "/results/" in progressed
                record("analysis started", PASS if started else FAIL, progressed)

                if weights_ok:
                    # wait for the analysis to finish (backend background job)
                    deadline = time.time() + 240
                    final_url = progressed
                    while time.time() < deadline:
                        page.wait_for_timeout(1500)
                        final_url = page.url
                        if "/results/" in final_url:
                            break
                    record("results page reached", PASS if "/results/" in final_url else FAIL,
                           final_url)

                    if "/results/" in final_url:
                        page.wait_for_timeout(1200)
                        body = page.inner_text("body").lower()
                        for needle, label in [
                            ("flood coverage", "flood coverage statistic"),
                            ("buildings detected", "building count statistic"),
                            ("model confidence", "model confidence statistic"),
                            ("visual results", "visual results section"),
                            ("building damage breakdown", "damage breakdown chart"),
                            ("preliminary recommendations", "recommendations section"),
                        ]:
                            record(f"results shows {label}",
                                   PASS if needle.lower() in body else FAIL, "")

                        images = page.locator("img").count()
                        record("results renders images", PASS if images >= 5 else FAIL,
                               f"{images} <img> elements")

                        # ---------- 5. history ----------
                        page.goto(f"{base}/history", wait_until="networkidle")
                        page.wait_for_timeout(900)
                        rows = page.locator("tbody tr").count()
                        record("history lists the assessment",
                               PASS if rows >= 1 else FAIL, f"{rows} row(s)")

                        # ---------- 6. map ----------
                        page.goto(f"{base}/map", wait_until="networkidle")
                        page.wait_for_timeout(1500)
                        has_map = page.locator(".leaflet-container").count() > 0
                        markers = page.locator(".leaflet-marker-icon").count()
                        record("map renders", PASS if has_map else FAIL,
                               f"{markers} marker(s)")

                        # ---------- 7. PDF report ----------
                        page.goto(f"{base}/reports", wait_until="networkidle")
                        page.wait_for_timeout(900)
                        gen = page.get_by_role("button", name="Generate PDF").first
                        if gen.count() > 0:
                            with page.expect_download(timeout=90000) as dl_info:
                                gen.click()
                            download = dl_info.value
                            target = PROJECT_ROOT / "storage" / "reports" / "e2e_report.pdf"
                            download.save_as(str(target))
                            head = target.read_bytes()[:5]
                            ok = head == b"%PDF-"
                            record("PDF report generated and downloaded",
                                   PASS if ok else FAIL,
                                   f"{target.stat().st_size} bytes")
                        else:
                            record("PDF report generated and downloaded", FAIL,
                                   "no Generate PDF button found")
                else:
                    record("results page reached", FAIL,
                           "model weights are missing - train them to run the full workflow")

            browser.close()

            real_errors = [e for e in console_errors
                           if "favicon" not in e.lower() and "404" not in e]
            record("no uncaught browser errors",
                   PASS if not real_errors else FAIL,
                   "; ".join(real_errors[:3]))

    finally:
        for proc in (frontend, backend):
            if proc is not None:
                try:
                    proc.terminate()
                    proc.wait(timeout=10)
                except Exception:
                    try:
                        proc.kill()
                    except Exception:
                        pass

    print("\n===== END-TO-END SUMMARY =====")
    passed = sum(1 for _, s, _ in results if s == PASS)
    failed = sum(1 for _, s, _ in results if s == FAIL)
    summary_lines = []
    for name, status, detail in results:
        line = f"{status:4s}  {name}" + (f"  ({detail})" if detail else "")
        print(line)
        summary_lines.append(line)
    print(f"\n{passed} passed, {failed} failed")
    try:
        LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        with LOG_PATH.open("a", encoding="utf-8") as fh:
            fh.write("\n===== END-TO-END SUMMARY =====\n")
            fh.write("\n".join(summary_lines) + "\n")
            fh.write(f"\n{passed} passed, {failed} failed\n")
    except OSError:
        pass
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
