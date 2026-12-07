"""Analysis service - bridges the AI pipeline and the database."""
from __future__ import annotations

import json
import logging
from pathlib import Path

from sqlalchemy.orm import Session

from app.core.config import settings
from app.core.exceptions import (AppError, InferenceError, ModelUnavailableError,
                                UnsupportedImageError, ValidationError)
from app.models.assessment import Assessment, AssessmentStatus
from app.services import assessment_service

logger = logging.getLogger(__name__)

try:  # allow running from the project root
    import sys
    sys.path.insert(0, str(settings.project_root))
    from ai_models.errors import (InferenceError as AIInferenceError,
                                  ModelUnavailableError as AIModelUnavailableError,
                                  UnsupportedImageError as AIUnsupportedImageError)
    from ai_models.inference import get_pipeline
except Exception as _exc:  # pragma: no cover
    logger.error("Could not import the AI pipeline: %s", _exc)
    raise


def _pipeline():
    return get_pipeline(
        flood_weights=settings.flood_segmentation_weights,
        detection_weights=settings.building_detection_weights,
        damage_weights=settings.damage_classification_weights,
        device=settings.device,
        conf_threshold=settings.detection_conf_threshold,
        segmentation_threshold=settings.segmentation_threshold,
    )


def model_status() -> dict:
    try:
        p = _pipeline()
        return p.models_available()
    except Exception:
        return {"flood_segmentation": False, "building_detection": False,
                "damage_classification": False}


def run_analysis(db: Session, assessment: Assessment) -> Assessment:
    """Execute the AI pipeline for an assessment and persist the results."""
    assessment.analysis_status = AssessmentStatus.PROCESSING.value
    assessment.progress = 1
    assessment.error_message = None
    db.commit()

    def _progress(pct: int, stage: str) -> None:
        assessment.progress = max(1, min(99, int(pct)))
        assessment.analysis_status = AssessmentStatus.PROCESSING.value
        db.commit()
        logger.info("Assessment %s: %s (%s%%)", assessment.id, stage, pct)

    out_dir = settings.results_dir / str(assessment.id)
    try:
        result = _pipeline().analyze(assessment.image_path, out_dir, progress=_progress)
    except AIModelUnavailableError as exc:
        db.rollback()
        assessment = db.get(Assessment, assessment.id)
        return assessment_service.mark_failed(db, assessment, str(exc))
    except AIUnsupportedImageError as exc:
        db.rollback()
        assessment = db.get(Assessment, assessment.id)
        return assessment_service.mark_failed(db, assessment, str(exc))
    except AIInferenceError as exc:
        db.rollback()
        assessment = db.get(Assessment, assessment.id)
        return assessment_service.mark_failed(db, assessment, f"Inference failed: {exc}")
    except Exception as exc:  # pragma: no cover
        logger.exception("Unexpected failure during analysis")
        db.rollback()
        assessment = db.get(Assessment, assessment.id)
        return assessment_service.mark_failed(db, assessment, f"Unexpected error: {exc}")

    return assessment_service.store_analysis_results(db, assessment, result)


def run_comparison(pre_path: str | Path, post_path: str | Path, out_dir: str | Path) -> dict:
    """Run the before/after comparison pipeline."""
    try:
        return _pipeline().compare(pre_path, post_path, out_dir)
    except AIModelUnavailableError as exc:
        raise ModelUnavailableError(str(exc)) from exc
    except AIUnsupportedImageError as exc:
        raise UnsupportedImageError(str(exc)) from exc
    except AIInferenceError as exc:
        raise InferenceError(str(exc)) from exc
