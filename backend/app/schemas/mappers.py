"""Helpers for converting ORM objects into API payloads."""
from __future__ import annotations

import json
from pathlib import Path

from app.core.config import settings
from app.models.assessment import Assessment
from app.schemas.assessment import AssessmentDetail, AssessmentSummary, DetectionOut, ReportOut

PROJECT_ROOT = settings.project_root


def _artifact_url(rel_path: str | None) -> str | None:
    """Map an absolute artefact path to the URL served by the /files mount.

    The static mount is rooted at ``settings.storage_dir`` so the path has to be
    expressed relative to that folder.
    """
    if not rel_path:
        return None
    try:
        rel = Path(rel_path).resolve().relative_to(settings.storage_dir.resolve()).as_posix()
    except (ValueError, OSError):
        # fall back to a path relative to the project root
        try:
            rel = Path(rel_path).resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
        except (ValueError, OSError):
            return None
    return f"/files/{rel}"


def _load_json(value: str | None, default):
    if not value:
        return default
    try:
        return json.loads(value)
    except (json.JSONDecodeError, TypeError):
        return default


def detection_to_dict(det) -> DetectionOut:
    raw_probs = getattr(det, "damage_probabilities", None)
    probabilities = None
    if raw_probs:
        try:
            parsed = json.loads(raw_probs)
            if isinstance(parsed, dict):
                probabilities = {k: float(v) for k, v in parsed.items()}
        except (json.JSONDecodeError, TypeError, ValueError):
            probabilities = None
    return DetectionOut(
        id=det.id,
        object_type=det.object_type,
        damage_category=det.damage_category,
        confidence=det.confidence,
        detection_confidence=getattr(det, "detection_confidence", None),
        damage_confidence=getattr(det, "damage_confidence", None),
        damage_probabilities=probabilities,
        x_min=det.x_min, y_min=det.y_min, x_max=det.x_max, y_max=det.y_max,
        area_pixels=det.area_pixels,
        flooded=bool(det.flooded),
        flood_exposure=getattr(det, "flood_exposure", None),
    )


def summary_from_model(a: Assessment) -> AssessmentSummary:
    return AssessmentSummary(
        id=a.id,
        reference_code=a.reference_code,
        original_filename=a.original_filename,
        uploaded_at=a.uploaded_at,
        overall_severity=a.overall_severity,
        severity_score=a.severity_score,
        flood_coverage_pct=a.flood_coverage_pct,
        buildings_detected=a.buildings_detected,
        buildings_damaged=a.buildings_damaged,
        buildings_destroyed=a.buildings_destroyed,
        analysis_status=a.analysis_status,
        progress=a.progress,
        latitude=a.latitude,
        longitude=a.longitude,
        location_label=a.location_label,
        thumbnail_url=_artifact_url(a.image_path),
    )


def detail_from_model(a: Assessment) -> AssessmentDetail:
    artifacts = {
        "original": _artifact_url(a.image_path),
        "segmentation": _artifact_url(a.segmentation_path),
        "detection": _artifact_url(a.detection_path),
        "annotated": _artifact_url(a.annotated_path),
        "heatmap": _artifact_url(a.heatmap_path),
        "mask": _artifact_url(a.mask_path),
    }
    stats = _load_json(a.statistics, {})
    return AssessmentDetail(
        **summary_from_model(a).model_dump(),
        image_path=a.image_path,
        image_width=a.image_width,
        image_height=a.image_height,
        image_size_bytes=a.image_size_bytes,
        processed_at=a.processed_at,
        error_message=a.error_message,
        model_confidence=a.model_confidence,
        uncertainty_note=a.uncertainty_note,
        recommendations=_load_json(a.recommendations, []),
        model_info=_load_json(a.model_info, {}),
        statistics=stats,
        explanations=[{**ex, "url": _artifact_url(ex.get("path"))}
                      for ex in _load_json(a.explanations, [])],
        detections=[detection_to_dict(d) for d in a.detections],
        reports=[ReportOut(id=r.id, filename=r.filename, generated_at=r.generated_at,
                            file_size_bytes=r.file_size_bytes,
                            download_url=f"/api/reports/{r.id}/download")
                 for r in a.reports],
        artifacts={k: v for k, v in artifacts.items() if v},
    )
