"""API route package."""
from fastapi import APIRouter

from app.api.routes import assessments, compare, dashboard, health, reports

api_router = APIRouter()
api_router.include_router(health.router)
api_router.include_router(assessments.router)
api_router.include_router(dashboard.router)
api_router.include_router(reports.router)
api_router.include_router(compare.router)

__all__ = ["api_router"]
