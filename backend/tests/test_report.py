"""Tests for the PDF report generation.

These tests validate the *report rendering* (layout, tables, images, PDF
integrity).  The numbers placed in the fixture are only used to check that
the renderer formats them; they are not a substitute for the real inference
tests in ``test_ai.py``.
"""
from __future__ import annotations

import io
import re
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from app.core.config import settings
from app.database.session import SessionLocal
from app.models.assessment import Assessment
from app.services import assessment_service, report_service


def _make_image(path: Path, colour: tuple[int, int, int]) -> Path:
    arr = np.zeros((120, 160, 3), dtype=np.uint8)
    arr[:, :] = colour
    Image.fromarray(arr, "RGB").save(path)
    return path


@pytest.fixture()
def completed_assessment(tmp_path):
    """An assessment with results stored, used to exercise the PDF renderer."""
    uploads = settings.uploads_dir
    uploads.mkdir(parents=True, exist_ok=True)
    img = _make_image(uploads / "report_fixture.png", (40, 90, 160))
    artefacts = tmp_path / "artefacts"
    artefacts.mkdir(parents=True, exist_ok=True)
    seg = _make_image(artefacts / "segmentation.png", (30, 60, 120))
    det = _make_image(artefacts / "detection.png", (90, 90, 90))
    ann = _make_image(artefacts / "annotated.png", (120, 90, 30))
    heat = _make_image(artefacts / "heatmap.png", (200, 120, 20))

    session = SessionLocal()
    try:
        assessment = assessment_service.create_assessment(
            session,
            original_filename="report_fixture.png",
            stored_filename=img.name,
            image_path=img,
            size_bytes=img.stat().st_size,
            width=160,
            height=120,
        )
        result = {
            "severity": {"level": "High", "score": 47.31},
            "statistics": {"total_buildings": 10, "no_damage": 4, "moderate_damage": 5,
                           "destroyed": 1, "damaged": 6,
                           "building_damage_score": 0.29, "flood_score": 0.66,
                           "classes": ["no-damage", "moderate-damage", "destroyed"]},
            "flood": {"coverage_pct": 33.2, "flood_pixels": 6374, "valid_pixels": 19200,
                      "mean_water_probability": 0.41, "predicted_area_pct": 38.0,
                      "mask_path": str(artefacts / "mask.png"),
                      "overlay_path": str(seg)},
            "buildings": [
                {"x_min": 10, "y_min": 10, "x_max": 40, "y_max": 40,
                 "damage_category": "destroyed", "confidence": 0.81,
                 "detection_confidence": 0.93, "area_pixels": 900, "flooded": True,
                 "flood_exposure": 0.42}
            ],
            "confidence": {"overall": 0.72, "detection_mean": 0.9,
                           "damage_mean": 0.81, "segmentation_mean_water_probability": 0.41},
            "uncertainty_notes": ["Model confidence is moderate for this scene."],
            "recommendations": [
                "Prioritise field verification of buildings classified as moderate-damage.",
                "Inspect affected roads and infrastructure for washout and debris.",
            ],
            "artifacts": {"segmentation": str(seg), "mask": str(artefacts / "mask.png"),
                          "detection": str(det), "annotated": str(ann), "heatmap": str(heat)},
            "inference_seconds": 4.2,
            "model_info": {
                "flood_segmentation": {"name": "FloodUNet", "task": "segmentation",
                                       "framework": "PyTorch",
                                       "evaluation": {"test_metrics": {"iou": 0.61, "dice": 0.76,
                                                                      "f1": 0.62}}},
                "building_detection": {"name": "YOLOv8n", "task": "detection",
                                       "framework": "Ultralytics",
                                       "evaluation": {"test_metrics": {"mAP50": 0.71,
                                                                      "mAP50_95": 0.44}}},
                "damage_classification": {"name": "ResNet-18", "task": "damage",
                                          "framework": "PyTorch",
                                          "evaluation": {"test_metrics": {"accuracy": 0.55,
                                                                         "macro_f1": 0.41}}},
            },
        }
        assessment = assessment_service.store_analysis_results(session, assessment, result)
        # store_analysis_results does not know about the artefact paths -> set them
        assessment.segmentation_path = str(seg)
        assessment.detection_path = str(det)
        assessment.annotated_path = str(ann)
        assessment.heatmap_path = str(heat)
        assessment.mask_path = str(artefacts / "mask.png")
        session.commit()
        session.refresh(assessment)
        yield assessment
        session.delete(assessment)
        session.commit()
    finally:
        session.close()


def test_report_is_a_valid_pdf(completed_assessment):
    path = report_service.build_report(completed_assessment)
    assert path.exists()
    data = path.read_bytes()
    assert data.startswith(b"%PDF")
    assert b"%%EOF" in data[-2048:]
    assert len(data) > 5000


def _pdf_text(path: Path) -> str:
    """Extract the visible text of a PDF using pypdf."""
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    return "\n".join(page.extract_text() or "" for page in reader.pages)


def test_report_contains_the_expected_sections(completed_assessment):
    path = report_service.build_report(completed_assessment)
    text = _pdf_text(path)
    assert text, "no text could be extracted from the PDF"
    for needle in ["Flood Disaster Damage Assessment", "Assessment Summary",
                   "Building Damage Breakdown", "Preliminary Recommendations",
                   "Models and Datasets Used", "Limitations and Disclaimer",
                   "No damage", "Moderate damage", "Destroyed", "FDA-"]:
        assert needle in text, f"missing '{needle}' in the rendered PDF"


def test_report_row_is_created_and_downloadable(completed_assessment, client):
    session = SessionLocal()
    try:
        report = report_service.generate_and_store(session, completed_assessment)
        assert report.id > 0
        assert Path(report.report_path).exists()
        assert report.file_size_bytes > 5000
        report_id = report.id
    finally:
        session.close()

    res = client.get(f"/api/reports/{report_id}/download")
    assert res.status_code == 200
    assert res.headers["content-type"] == "application/pdf"
    assert res.content.startswith(b"%PDF")


def test_report_is_not_generated_for_incomplete_assessment(client, tmp_path):
    session = SessionLocal()
    try:
        uploads = settings.uploads_dir
        uploads.mkdir(parents=True, exist_ok=True)
        img = _make_image(uploads / "incomplete.png", (10, 10, 10))
        assessment = assessment_service.create_assessment(
            session, original_filename="incomplete.png", stored_filename=img.name,
            image_path=img, size_bytes=img.stat().st_size, width=160, height=120)
        aid = assessment.id
    finally:
        session.close()

    res = client.post(f"/api/reports/generate/{aid}")
    assert res.status_code == 404
    assert "completed" in res.json()["error"].lower()
