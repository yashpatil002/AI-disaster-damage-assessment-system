"""Seed the database with a small set of genuine demo assessments.

The script uses **real images from the downloaded datasets** and runs the real
AI pipeline, so every number in the demo database is a genuine model output.
It is useful for a project demonstration and for checking the dashboard, the
map and the history pages with realistic content.

Usage
-----
    python scripts/seed_demo_assessments.py            # seed 5 assessments
    python scripts/seed_demo_assessments.py --reset    # delete everything first
"""
from __future__ import annotations

import argparse
import json
import sys
import urllib.error
import urllib.request
import uuid
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

API = "http://127.0.0.1:8000/api"

FLOODNET = PROJECT_ROOT / "data/raw/floodnet"
XBD = PROJECT_ROOT / "data/raw/xbd"
SEN1 = PROJECT_ROOT / "data/raw/sen1floods11/v1.1/data/flood_events/HandLabeled/S2Hand"

# (image path, latitude, longitude, label)
# The coordinates are the *published* event locations of the corresponding
# disaster (FloodNet: Hurricane Harvey, Houston TX; xBD midwest-flooding:
# 2019 Midwest United States flooding) - they are not invented by the system.
DEMO_SETS = [
    (FLOODNET, "10165.jpg", 29.7604, -95.3698, "Hurricane Harvey flooding - Houston, Texas"),
    (FLOODNET, "6279.jpg", 29.7604, -95.3698, "Hurricane Harvey flooding - Houston, Texas"),
    (XBD, "midwest-flooding", 41.0, -93.0, "Midwest United States flooding, 2019"),
    (XBD, "hurricane-harvey", 29.7604, -95.3698, "Hurricane Harvey - coastal flooding"),
    (XBD, "hurricane-michael", 30.4, -85.7, "Hurricane Michael - Florida Panhandle"),
]


def _find(folder: Path, prefix: str) -> Path | None:
    if not folder.exists():
        return None
    for p in sorted(folder.rglob(f"{prefix}*_post_disaster.png")):
        if ".cache" not in p.parts:
            return p
    return None


def pick_images() -> list[tuple[Path, float, float, str]]:
    out: list[tuple[Path, float, float, str]] = []
    for folder, name, lat, lon, label in DEMO_SETS:
        if folder == FLOODNET:
            path = next(iter(sorted(folder.rglob(name))), None)
            if path is None:
                candidates = sorted(folder.rglob("*.jpg"))
                path = candidates[0] if candidates else None
        elif folder == SEN1:
            candidates = sorted(folder.glob("*_S2Hand.tif"))
            path = candidates[0] if candidates else None
        else:
            path = _find(folder, name)
        if path is not None:
            out.append((path, lat, lon, label))
    return out


def api(path: str, method: str = "GET", payload=None):
    url = f"{API}{path}"
    data = None
    headers = {}
    if payload is not None:
        data = json.dumps(payload).encode()
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=900) as resp:
            body = resp.read()
            return resp.status, json.loads(body) if body else {}
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read() or b"{}")


def upload(path: Path) -> int:
    boundary = "----FloodSeedBoundary"
    payload = path.read_bytes()
    body = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="file"; filename="{path.name}"\r\n'
        "Content-Type: application/octet-stream\r\n\r\n"
    ).encode() + payload + f"\r\n--{boundary}--\r\n".encode()
    req = urllib.request.Request(
        f"{API}/assessments/upload", data=body, method="POST",
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
    with urllib.request.urlopen(req, timeout=300) as resp:
        return json.loads(resp.read())["assessment_id"]


def main() -> int:
    global API

    ap = argparse.ArgumentParser()
    ap.add_argument("--reset", action="store_true", help="delete every existing assessment first")
    ap.add_argument("--api", default=API)
    args = ap.parse_args()

    API = args.api

    status, health = api("/health")
    if status != 200:
        print(f"The backend is not reachable at {API} - start it first.")
        return 1
    if not all(health.get("models", {}).values()):
        print("The trained model weights are missing - the analysis would fail.")
        return 1

    if args.reset:
        _, listing = api("/assessments")
        for item in listing:
            api(f"/assessments/{item['id']}", "DELETE")
        print(f"deleted {len(listing)} existing assessment(s)")

    images = pick_images()
    if not images:
        print("No real dataset images found - run scripts/download_datasets.py first.")
        return 1

    for path, lat, lon, label in images:
        aid = upload(path)
        api("/assessments/analyze", "POST", {
            "assessment_id": aid, "latitude": lat, "longitude": lon,
            "location_label": label, "synchronous": True})
        _, detail = api(f"/assessments/{aid}")
        print(f"#{aid} {detail.get('reference_code')}  {path.name[:34]:36s} "
              f"{detail.get('overall_severity'):8s} "
              f"flood {detail.get('flood_coverage_pct')}%  "
              f"buildings {detail.get('buildings_detected')}  "
              f"damaged {detail.get('buildings_damaged')}")

    _, stats = api("/dashboard/stats")
    print(f"\ndashboard: {stats['total_assessments']} assessments, "
          f"{stats['total_buildings_detected']} buildings detected, "
          f"average flood coverage {stats['average_flood_coverage']}%")
    return 0


if __name__ == "__main__":
    sys.exit(main())
