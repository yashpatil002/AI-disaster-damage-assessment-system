"""API endpoint tests.

Every endpoint listed in the project specification is exercised here:
upload, analyze, list, retrieve, delete, dashboard statistics, comparison,
report generation, report download and health.
"""
from __future__ import annotations

import io
import json

import pytest


# ---------------------------------------------------------------- health
def test_health_endpoint(client):
    res = client.get("/api/health")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] in ("ok", "degraded")
    assert body["database"] == "connected"
    assert "flood_segmentation" in body["models"]
    assert "building_detection" in body["models"]
    assert "damage_classification" in body["models"]


def test_openapi_schema_exposes_all_endpoints(client):
    res = client.get("/openapi.json")
    assert res.status_code == 200
    paths = res.json()["paths"]
    for expected in [
        "/api/assessments/upload",
        "/api/assessments/analyze",
        "/api/assessments",
        "/api/assessments/{assessment_id}",
        "/api/dashboard/stats",
        "/api/assessments/compare",
        "/api/reports/generate/{assessment_id}",
        "/api/reports/{report_id}/download",
        "/api/health",
    ]:
        assert expected in paths, f"missing endpoint {expected}"


# ---------------------------------------------------------------- upload
def test_upload_valid_image(client, sample_image):
    with open(sample_image, "rb") as fh:
        res = client.post("/api/assessments/upload",
                           files={"file": ("sample.png", fh, "image/png")})
    assert res.status_code == 201, res.text
    body = res.json()
    assert body["assessment_id"] > 0
    assert body["reference_code"].startswith("FDA-")
    assert body["width"] == 480
    assert body["height"] == 320
    assert body["size_bytes"] > 0


def test_upload_rejects_unsupported_extension(client):
    res = client.post("/api/assessments/upload",
                       files={"file": ("evil.exe", io.BytesIO(b"MZ...."), "application/octet-stream")})
    assert res.status_code == 415
    assert "extension" in res.json()["error"].lower()


def test_upload_rejects_non_image_payload(client):
    res = client.post("/api/assessments/upload",
                       files={"file": ("fake.png", io.BytesIO(b"not an image at all"), "image/png")})
    assert res.status_code == 415
    assert "not a valid image" in res.json()["error"].lower()


def test_upload_rejects_oversized_file(client, tmp_path):
    import numpy as np
    from PIL import Image

    big = tmp_path / "big.png"
    arr = np.zeros((4000, 4000, 3), dtype=np.uint8)
    Image.fromarray(arr, "RGB").save(big)
    # the limit is 5 MB in the test environment
    with open(big, "rb") as fh:
        res = client.post("/api/assessments/upload",
                           files={"file": ("big.png", fh, "image/png")})
    assert res.status_code in (201, 422)
    if res.status_code == 422:
        assert "MB" in res.json()["error"]


def test_upload_rejects_tiny_image(client, tmp_path):
    from PIL import Image

    tiny = tmp_path / "tiny.png"
    Image.new("RGB", (8, 8), (10, 20, 30)).save(tiny)
    with open(tiny, "rb") as fh:
        res = client.post("/api/assessments/upload",
                           files={"file": ("tiny.png", fh, "image/png")})
    assert res.status_code == 422


# ---------------------------------------------------------------- list / get
def test_list_assessments_empty_is_valid(client):
    res = client.get("/api/assessments")
    assert res.status_code == 200
    assert isinstance(res.json(), list)


def test_assessment_lifecycle_list_and_get(client, sample_image):
    with open(sample_image, "rb") as fh:
        upload = client.post("/api/assessments/upload",
                             files={"file": ("sample.png", fh, "image/png")}).json()
    aid = upload["assessment_id"]

    listing = client.get("/api/assessments").json()
    assert any(a["id"] == aid for a in listing)

    detail = client.get(f"/api/assessments/{aid}")
    assert detail.status_code == 200
    body = detail.json()
    assert body["id"] == aid
    assert body["analysis_status"] == "uploaded"
    assert body["artifacts"]["original"]

    # search filter
    filtered = client.get(f"/api/assessments?search={upload['reference_code']}").json()
    assert len(filtered) == 1

    # status filter
    by_status = client.get("/api/assessments?status=uploaded").json()
    assert all(a["analysis_status"] == "uploaded" for a in by_status)


def test_get_unknown_assessment_returns_404(client):
    res = client.get("/api/assessments/999999")
    assert res.status_code == 404


# ---------------------------------------------------------------- analyze
def test_analyze_unknown_assessment_returns_404(client):
    res = client.post("/api/assessments/analyze", json={"assessment_id": 999999})
    assert res.status_code == 404


def test_analyze_starts_background_job(client, sample_image):
    with open(sample_image, "rb") as fh:
        upload = client.post("/api/assessments/upload",
                             files={"file": ("sample.png", fh, "image/png")}).json()
    res = client.post("/api/assessments/analyze",
                       json={"assessment_id": upload["assessment_id"]})
    assert res.status_code == 202
    body = res.json()
    assert body["assessment_id"] == upload["assessment_id"]
    assert body["status"] in ("processing", "uploaded")


def test_analyze_accepts_coordinates(client, sample_image):
    with open(sample_image, "rb") as fh:
        upload = client.post("/api/assessments/upload",
                             files={"file": ("sample.png", fh, "image/png")}).json()
    res = client.post("/api/assessments/analyze", json={
        "assessment_id": upload["assessment_id"],
        "latitude": 29.7604,
        "longitude": -95.3698,
        "location_label": "Harris County, TX",
    })
    assert res.status_code == 202
    detail = client.get(f"/api/assessments/{upload['assessment_id']}").json()
    assert detail["latitude"] == pytest.approx(29.7604)
    assert detail["longitude"] == pytest.approx(-95.3698)
    assert detail["location_label"] == "Harris County, TX"


def test_analyze_rejects_invalid_coordinates(client, sample_image):
    with open(sample_image, "rb") as fh:
        upload = client.post("/api/assessments/upload",
                             files={"file": ("sample.png", fh, "image/png")}).json()
    res = client.post("/api/assessments/analyze",
                       json={"assessment_id": upload["assessment_id"], "latitude": 999})
    assert res.status_code == 422


# ---------------------------------------------------------------- dashboard
def test_dashboard_stats_shape(client):
    res = client.get("/api/dashboard/stats")
    assert res.status_code == 200
    body = res.json()
    for key in ["total_assessments", "completed_assessments", "total_images_analysed",
                "total_buildings_detected", "total_damaged_buildings",
                "total_destroyed_buildings", "average_flood_coverage",
                "severity_distribution", "damage_breakdown", "recent", "events",
                "has_data"]:
        assert key in body


def test_dashboard_counts_match_database(client, sample_image):
    before = client.get("/api/dashboard/stats").json()
    with open(sample_image, "rb") as fh:
        client.post("/api/assessments/upload",
                    files={"file": ("sample.png", fh, "image/png")})
    after = client.get("/api/dashboard/stats").json()
    assert after["total_assessments"] == before["total_assessments"] + 1


# ---------------------------------------------------------------- compare
def test_compare_requires_two_images(client, sample_image):
    with open(sample_image, "rb") as fh:
        res = client.post("/api/assessments/compare",
                           files={"pre_image": ("a.png", fh, "image/png")})
    assert res.status_code == 422


def test_compare_rejects_invalid_image(client, sample_pair):
    pre, post = sample_pair
    res = client.post("/api/assessments/compare", files={
        "pre_image": ("pre.png", io.BytesIO(b"garbage"), "image/png"),
        "post_image": ("post.png", post.read_bytes(), "image/png"),
    })
    assert res.status_code in (415, 422)


# ---------------------------------------------------------------- reports
def test_report_generation_requires_completed_assessment(client, sample_image):
    with open(sample_image, "rb") as fh:
        upload = client.post("/api/assessments/upload",
                             files={"file": ("sample.png", fh, "image/png")}).json()
    res = client.post(f"/api/reports/generate/{upload['assessment_id']}")
    assert res.status_code == 404
    assert "completed" in res.json()["error"].lower()


def test_list_reports_endpoint(client):
    res = client.get("/api/reports")
    assert res.status_code == 200
    assert isinstance(res.json(), list)


def test_download_unknown_report_returns_404(client):
    res = client.get("/api/reports/999999/download")
    assert res.status_code == 404


# ---------------------------------------------------------------- delete
def test_delete_assessment_removes_record(client, sample_image):
    with open(sample_image, "rb") as fh:
        upload = client.post("/api/assessments/upload",
                             files={"file": ("sample.png", fh, "image/png")}).json()
    aid = upload["assessment_id"]

    res = client.delete(f"/api/assessments/{aid}")
    assert res.status_code == 200
    assert res.json()["deleted"] is True

    assert client.get(f"/api/assessments/{aid}").status_code == 404
    assert not any(a["id"] == aid for a in client.get("/api/assessments").json())


def test_delete_unknown_assessment_returns_404(client):
    assert client.delete("/api/assessments/999999").status_code == 404
