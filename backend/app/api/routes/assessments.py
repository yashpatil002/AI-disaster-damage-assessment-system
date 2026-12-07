"""Assessment endpoints: upload, analyze, list, retrieve, delete."""
from __future__ import annotations

import logging
from pathlib import Path

from fastapi import (APIRouter, BackgroundTasks, Depends, File, Form, HTTPException,
                     Query, UploadFile)
from fastapi.responses import JSONResponse
from sqlalchemy.orm import Session

from app.core.config import settings
from app.core.exceptions import (AppError, NotFoundError, UnsupportedImageError,
                                ValidationError)
from app.core.security import secure_filename, validate_extension, validate_size
from app.database.session import get_db
from app.schemas.assessment import (AnalyzeAccepted, AnalyzeRequest,
                                   AssessmentDetail, AssessmentSummary,
                                   UploadResponse)
from app.schemas.mappers import detail_from_model, summary_from_model
from app.services import analysis_service, assessment_service

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/assessments", tags=["assessments"])

ALLOWED_CT = {"image/jpeg", "image/jpg", "image/png", "image/tiff", "image/webp",
               "image/bmp", "image/x-ms-bmp", "application/octet-stream"}


def _run_analysis_job(assessment_id: int, latitude: float | None,
                       longitude: float | None, location_label: str | None) -> None:
    """Background job that opens its own DB session (request session is closed)."""
    from app.database.session import session_scope

    with session_scope() as db:
        assessment = db.get(assessment_service.Assessment, assessment_id)
        if assessment is None:
            logger.error("Assessment %s vanished before analysis", assessment_id)
            return
        if latitude is not None:
            assessment.latitude = latitude
        if longitude is not None:
            assessment.longitude = longitude
        if location_label:
            assessment.location_label = location_label
        db.commit()
        analysis_service.run_analysis(db, assessment)


@router.post("/upload", response_model=UploadResponse, status_code=201,
             summary="Upload an image for assessment")
async def upload_image(
    file: UploadFile = File(..., description="Flood-affected image (jpg/png/tif/webp)"),
    db: Session = Depends(get_db),
) -> UploadResponse:
    original_name = file.filename or "upload"
    validate_extension(original_name)

    content_type = (file.content_type or "").lower()
    if content_type and content_type not in ALLOWED_CT:
        raise UnsupportedImageError(
            f"Unsupported content type '{content_type}'. "
            "Please upload a JPEG, PNG, TIFF or WEBP image.")

    payload = await file.read()
    validate_size(len(payload))

    # verify that the payload really is an image
    try:
        from PIL import Image
        import io
        probe = Image.open(io.BytesIO(payload))
        probe.verify()
        probe = Image.open(io.BytesIO(payload))
        width, height = probe.size
    except Exception as exc:
        raise UnsupportedImageError(
            f"The uploaded file is not a valid image ({exc}).") from exc

    if min(width, height) < 32:
        raise ValidationError("The uploaded image is too small (minimum 32x32 pixels).")

    stored_name = secure_filename(original_name)
    dest_dir = settings.uploads_dir
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / stored_name
    dest.write_bytes(payload)

    assessment = assessment_service.create_assessment(
        db,
        original_filename=original_name,
        stored_filename=stored_name,
        image_path=dest,
        size_bytes=len(payload),
        width=width,
        height=height,
    )
    return UploadResponse(
        assessment_id=assessment.id,
        reference_code=assessment.reference_code,
        filename=stored_name,
        size_bytes=len(payload),
        width=width,
        height=height,
    )


@router.post("/analyze", response_model=AnalyzeAccepted, status_code=202,
             summary="Run the AI damage assessment on an uploaded image")
def analyze_assessment(
    payload: AnalyzeRequest,
    background_tasks: BackgroundTasks,
    db: Session = Depends(get_db),
):
    assessment = assessment_service.get_assessment(db, payload.assessment_id)

    if payload.latitude is not None:
        assessment.latitude = payload.latitude
    if payload.longitude is not None:
        assessment.longitude = payload.longitude
    if payload.location_label:
        assessment.location_label = payload.location_label
    db.commit()

    if payload.synchronous:
        assessment = analysis_service.run_analysis(db, assessment)
        return JSONResponse(
            status_code=200,
            content={
                "assessment_id": assessment.id,
                "reference_code": assessment.reference_code,
                "status": assessment.analysis_status,
                "progress": assessment.progress,
                "message": "Analysis completed." if assessment.analysis_status == "completed"
                           else (assessment.error_message or "Analysis failed."),
            },
        )

    background_tasks.add_task(
        _run_analysis_job, assessment.id, payload.latitude, payload.longitude,
        payload.location_label)
    return AnalyzeAccepted(
        assessment_id=assessment.id,
        reference_code=assessment.reference_code,
        status="processing",
        progress=0,
        message="Analysis started. Poll GET /api/assessments/{id} for progress.",
    )


@router.get("", response_model=list[AssessmentSummary],
            summary="List assessments (filterable)")
def list_assessments(
    severity: str | None = Query(default=None),
    status: str | None = Query(default=None),
    search: str | None = Query(default=None),
    limit: int = Query(default=100, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),
):
    items = assessment_service.list_assessments(
        db, severity=severity, status=status, search=search, limit=limit, offset=offset)
    return [summary_from_model(a) for a in items]


@router.get("/{assessment_id}", response_model=AssessmentDetail,
            summary="Retrieve a single assessment with all results")
def get_assessment(assessment_id: int, db: Session = Depends(get_db)):
    assessment = assessment_service.get_assessment(db, assessment_id)
    return detail_from_model(assessment)


@router.delete("/{assessment_id}", status_code=200,
               summary="Delete an assessment, its detections, reports and files")
def delete_assessment(assessment_id: int, db: Session = Depends(get_db)):
    assessment = assessment_service.get_assessment(db, assessment_id)
    code = assessment.reference_code
    assessment_service.delete_assessment(db, assessment)
    return {"deleted": True, "assessment_id": assessment_id, "reference_code": code}
