"""End-to-end integration test of the complete application workflow.

The test performs the exact sequence documented in the project specification:

    upload -> analyse -> view results -> history -> PDF report -> download ->
    delete -> verify removal

It uses a genuine image from the downloaded datasets and the genuinely trained
models.  If the weights are not trained yet the test is skipped.
"""
from __future__ import annotations

import io
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ai_models.inference import DamageAnalysisPipeline  # noqa: E402

FLOOD_WEIGHTS = PROJECT_ROOT / "ai_models" / "flood_segmentation" / "weights" / "flood_unet.pt"
DET_WEIGHTS = PROJECT_ROOT / "ai_models" / "building_detection" / "weights" / "building_yolov8n.pt"
DAMAGE_WEIGHTS = PROJECT_ROOT / "ai_models" / "damage_classification" / "weights" / "damage_resnet18.pt"

WEIGHTS_PRESENT = FLOOD_WEIGHTS.exists() and DET_WEIGHTS.exists() and DAMAGE_WEIGHTS.exists()

RAW_XBD = PROJECT_ROOT / "data" / "raw" / "xbd"
RAW_SEN1 = PROJECT_ROOT / "data" / "raw" / "sen1floods11" / "v1.1" / "data" / "flood_events" / "HandLabeled" / "S2Hand"

pytestmark = pytest.mark.skipif(
    not WEIGHTS_PRESENT,
    reason="trained model weights are not available - run scripts/train_models.py first")


def _real_image() -> Path:
    if RAW_XBD.exists():
        files = sorted(RAW_XBD.rglob("*_post_disaster.png"))
        if files:
            return files[0]
    if RAW_SEN1.exists():
        files = sorted(RAW_SEN1.glob("*_S2Hand.tif"))
        if files:
            return files[0]
    pytest.skip("no real dataset image available")


def _upload(client, path: Path):
    with open(path, "rb") as fh:
        res = client.post("/api/assessments/upload",
                          files={"file": (path.name, fh, "image/png")})
    assert res.status_code == 201, res.text
    return res.json()


def test_complete_workflow(client):
    image = _real_image()

    # --- STEP 1-4: upload ------------------------------------------------
    upload = _upload(client, image)
    assessment_id = upload["assessment_id"]
    assert assessment_id > 0

    # --- STEP 5-9: run the AI analysis ----------------------------------
    res = client.post("/api/assessments/analyze", json={
        "assessment_id": assessment_id,
        "latitude": 30.5,
        "longitude": -95.0,
        "location_label": "Integration test location",
        "synchronous": True,
    })
    assert res.status_code in (200, 202), res.text

    # --- STEP 10: view the results --------------------------------------
    detail_res = client.get(f"/api/assessments/{assessment_id}")
    assert detail_res.status_code == 200
    detail = detail_res.json()

    if detail["analysis_status"] == "failed":
        pytest.fail(f"analysis failed: {detail.get('error_message')}")

    assert detail["analysis_status"] == "completed"
    assert detail["overall_severity"] in ("Low", "Moderate", "High", "Severe")
    assert detail["severity_score"] is not None
    assert 0.0 <= detail["flood_coverage_pct"] <= 100.0
    assert detail["buildings_detected"] >= 0
    assert detail["model_confidence"] is not None
    assert detail["recommendations"]
    assert detail["artifacts"]["annotated"]
    assert detail["artifacts"]["segmentation"]

    # detections persisted in the database
    assert isinstance(detail["detections"], list)
    assert len(detail["detections"]) == detail["buildings_detected"]

    # --- STEP 11: the record is in the database -------------------------
    listing = client.get("/api/assessments").json()
    assert any(a["id"] == assessment_id for a in listing)

    stats = client.get("/api/dashboard/stats").json()
    assert stats["total_assessments"] >= 1
    assert stats["completed_assessments"] >= 1
    assert stats["has_data"] is True
    assert any(e["id"] == assessment_id for e in stats["events"])

    # --- STEP 12: PDF report ---------------------------------------------
    report_res = client.post(f"/api/reports/generate/{assessment_id}")
    assert report_res.status_code == 201, report_res.text
    report = report_res.json()
    assert report["file_size_bytes"] > 1000

    download = client.get(f"/api/reports/{report['id']}/download")
    assert download.status_code == 200
    assert download.headers["content-type"] == "application/pdf"
    payload = download.content
    assert payload.startswith(b"%PDF"), "generated file is not a valid PDF"
    assert len(payload) > 1000
    assert b"%%EOF" in payload[-2048:], "PDF is truncated"

    reports = client.get("/api/reports").json()
    assert any(r["id"] == report["id"] for r in reports)

    # --- STEP 13: delete -------------------------------------------------
    deleted = client.delete(f"/api/assessments/{assessment_id}")
    assert deleted.status_code == 200
    assert client.get(f"/api/assessments/{assessment_id}").status_code == 404
    assert not any(a["id"] == assessment_id
                   for a in client.get("/api/assessments").json())
    assert client.get(f"/api/reports/{report['id']}/download").status_code == 404


def test_uploaded_file_is_removed_on_delete(client):
    """Deleting an assessment must remove the stored image from disk."""
    from app.core.config import settings

    image = _real_image()
    upload = _upload(client, image)
    aid = upload["assessment_id"]

    detail = client.get(f"/api/assessments/{aid}").json()
    stored = settings.storage_dir / detail["artifacts"]["original"].replace("/files/", "")
    assert stored.exists()

    client.delete(f"/api/assessments/{aid}")
    assert not stored.exists(), "uploaded image was left behind on disk"
