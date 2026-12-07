"""Dashboard statistics endpoint."""
from __future__ import annotations

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.database.session import get_db
from app.schemas.assessment import DashboardStats
from app.services import dashboard_service

router = APIRouter(prefix="/dashboard", tags=["dashboard"])


@router.get("/stats", response_model=DashboardStats,
            summary="Aggregated dashboard statistics")
def dashboard_stats(db: Session = Depends(get_db)) -> DashboardStats:
    return dashboard_service.build_dashboard_stats(db)
