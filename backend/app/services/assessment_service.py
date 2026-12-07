"""Assessment service - CRUD operations on assessments."""
from __future__ import annotations

import json
import logging
import secrets
import shutil
from datetime import datetime, timezone
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import settings
from app.core.exceptions import NotFoundError
from app.models.assessment import Assessment, AssessmentStatus
from app.models.detection import Detection
from app.models.report import Report

logger = logging.getLogger(__name__)


def new_reference_code() -> str:
    """Human readable assessment reference, e.g. ``FDA-20261112-3F9A2C``."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d")
    return f"FDA-{stamp}-{secrets.token_hex(3).upper()}"


def get_assessment(db: Session, assessment_id: int) -> Assessment:
    a = db.get(Assessment, assessment_id)
    if a is None:
        raise NotFoundError(f"Assessment {assessment_id} was not found.")
    return a


def list_assessments(db: Session, *, severity: str | None = None,
                     status: str | None = None, search: str | None = None,
                     limit: int = 100, offset: int = 0) -> list[Assessment]:
    stmt = select(Assessment).order_by(Assessment.uploaded_at.desc())
    if severity:
        stmt = stmt.where(Assessment.overall_severity == severity)
    if status:
        stmt = stmt.where(Assessment.analysis_status == status)
    if search:
        like = f"%{search}%"
        stmt = stmt.where((Assessment.original_filename.ilike(like))
                           | (Assessment.reference_code.ilike(like))
                           | (Assessment.location_label.ilike(like)))
    stmt = stmt.limit(max(1, min(limit, 500))).offset(max(0, offset))
    return list(db.execute(stmt).scalars().all())


def create_assessment(db: Session, *, original_filename: str, stored_filename: str,
                      image_path: Path, size_bytes: int,
                      width: int | None = None, height: int | None = None) -> Assessment:
    assessment = Assessment(
        reference_code=new_reference_code(),
        original_filename=original_filename,
        stored_filename=stored_filename,
        image_path=str(image_path),
        image_size_bytes=size_bytes,
        image_width=width,
        image_height=height,
        analysis_status=AssessmentStatus.UPLOADED.value,
        progress=0,
    )
    db.add(assessment)
    db.commit()
    db.refresh(assessment)
    logger.info("Created assessment %s (%s)", assessment.id, assessment.reference_code)
    return assessment


def store_analysis_results(db: Session, assessment: Assessment, result: dict) -> Assessment:
    """Persist the outcome of an analysis run (and its detections)."""
    severity = result["severity"]
    stats = result["statistics"]
    flood = result["flood"]
    artifacts = result["artifacts"]

    assessment.overall_severity = severity["level"]
    assessment.severity_score = severity["score"]
    assessment.flood_coverage_pct = flood["coverage_pct"]
    assessment.buildings_detected = stats["total_buildings"]
    assessment.buildings_damaged = stats["damaged"]
    assessment.buildings_destroyed = stats["destroyed"]
    assessment.model_confidence = result["confidence"]["overall"]
    assessment.uncertainty_note = " ".join(result.get("uncertainty_notes", [])) or None
    assessment.recommendations = json.dumps(result.get("recommendations", []))
    assessment.model_info = json.dumps(result.get("model_info", {}))
    assessment.statistics = json.dumps(stats)
    assessment.explanations = json.dumps(result.get("explanations", []))
    assessment.segmentation_path = artifacts.get("segmentation")
    assessment.detection_path = artifacts.get("detection")
    assessment.annotated_path = artifacts.get("annotated")
    assessment.heatmap_path = artifacts.get("heatmap")
    assessment.mask_path = artifacts.get("mask")
    assessment.analysis_status = AssessmentStatus.COMPLETED.value
    assessment.progress = 100
    assessment.processed_at = datetime.now(timezone.utc)
    assessment.error_message = None

    # replace previous detections (re-analysis)
    for det in list(assessment.detections):
        db.delete(det)
    db.flush()

    for det in result.get("buildings", []):
        db.add(Detection(
            assessment_id=assessment.id,
            object_type=det.get("object_type", "building"),
            damage_category=det.get("damage_category", "no-damage"),
            confidence=float(det.get("confidence", 0.0)),
            detection_confidence=float(det.get("detection_confidence", 0.0) or 0.0),
            damage_confidence=det.get("damage_confidence"),
            damage_probabilities=json.dumps(det.get("damage_probabilities")) if det.get("damage_probabilities") else None,
            x_min=float(det["x_min"]), y_min=float(det["y_min"]),
            x_max=float(det["x_max"]), y_max=float(det["y_max"]),
            area_pixels=float(det.get("area_pixels", 0.0)),
            flooded=bool(det.get("flooded", False)),
            flood_exposure=det.get("flood_exposure"),
        ))

    db.commit()
    db.refresh(assessment)
    logger.info("Stored analysis results for assessment %s (severity=%s)",
                assessment.id, assessment.overall_severity)
    return assessment


def mark_failed(db: Session, assessment: Assessment, message: str) -> Assessment:
    assessment.analysis_status = AssessmentStatus.FAILED.value
    assessment.error_message = message[:2000]
    assessment.progress = 100
    db.commit()
    db.refresh(assessment)
    logger.error("Assessment %s failed: %s", assessment.id, message)
    return assessment


def update_progress(db: Session, assessment: Assessment, progress: int) -> None:
    assessment.progress = max(0, min(100, int(progress)))
    assessment.analysis_status = AssessmentStatus.PROCESSING.value
    db.commit()


def delete_assessment(db: Session, assessment: Assessment) -> None:
    """Delete an assessment together with its rows and generated files."""
    # remove reports from disk
    for report in list(assessment.reports):
        path = Path(report.report_path)
        if path.exists():
            try:
                path.unlink()
            except OSError:
                logger.warning("Could not delete report file %s", path)

    # remove generated result artefacts
    for attr in ("segmentation_path", "detection_path", "annotated_path",
                 "heatmap_path", "mask_path"):
        raw = getattr(assessment, attr)
        if raw:
            p = Path(raw)
            if p.exists():
                try:
                    p.unlink()
                except OSError:
                    logger.warning("Could not delete artefact %s", p)

    results_dir = settings.results_dir / str(assessment.id)
    if results_dir.exists():
        shutil.rmtree(results_dir, ignore_errors=True)

    # remove the uploaded image
    img = Path(assessment.image_path)
    if img.exists():
        try:
            img.unlink()
        except OSError:
            logger.warning("Could not delete upload %s", img)

    db.delete(assessment)
    db.commit()
    logger.info("Deleted assessment %s", assessment.id)


def list_reports(db: Session) -> list[Report]:
    return list(db.execute(select(Report).order_by(Report.generated_at.desc())).scalars().all())
