"""Report generation and download endpoints."""
from __future__ import annotations

import logging
from pathlib import Path

from fastapi import APIRouter, Depends
from fastapi.responses import FileResponse
from sqlalchemy.orm import Session

from app.core.exceptions import NotFoundError
from app.database.session import get_db
from app.schemas.assessment import ReportOut
from app.services import assessment_service, report_service

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/reports", tags=["reports"])


@router.get("", response_model=list[ReportOut], summary="List all generated reports")
def list_reports(db: Session = Depends(get_db)):
    out = []
    for r in assessment_service.list_reports(db):
        out.append(ReportOut(id=r.id, filename=r.filename, generated_at=r.generated_at,
                             file_size_bytes=r.file_size_bytes,
                             download_url=f"/api/reports/{r.id}/download"))
    return out


@router.post("/generate/{assessment_id}", response_model=ReportOut, status_code=201,
             summary="Generate (or regenerate) the PDF report for an assessment")
def generate_report(assessment_id: int, db: Session = Depends(get_db)):
    assessment = assessment_service.get_assessment(db, assessment_id)
    if assessment.analysis_status != "completed":
        raise NotFoundError(
            "A report can only be generated for a completed assessment. "
            f"Assessment {assessment_id} is '{assessment.analysis_status}'.")
    # remove previously generated reports for this assessment
    for old in list(assessment.reports):
        p = Path(old.report_path)
        if p.exists():
            try:
                p.unlink()
            except OSError:
                pass
        db.delete(old)
    db.commit()
    db.refresh(assessment)

    report = report_service.generate_and_store(db, assessment)
    return ReportOut(id=report.id, filename=report.filename,
                     generated_at=report.generated_at,
                     file_size_bytes=report.file_size_bytes,
                     download_url=f"/api/reports/{report.id}/download")


@router.get("/{report_id}/download", summary="Download a generated PDF report")
def download_report(report_id: int, db: Session = Depends(get_db)):
    report = report_service.get_report(db, report_id)
    path = Path(report.report_path)
    if not path.exists():
        raise NotFoundError(f"The report file {report.filename} is no longer available.")
    return FileResponse(path, media_type="application/pdf", filename=report.filename)
