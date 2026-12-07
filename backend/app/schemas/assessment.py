"""Pydantic schemas for the assessment API."""
from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator


class DetectionOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int | None = None
    object_type: str = "building"
    damage_category: str
    confidence: float
    detection_confidence: float | None = None
    damage_confidence: float | None = None
    damage_probabilities: dict[str, float] | None = None
    x_min: float
    y_min: float
    x_max: float
    y_max: float
    area_pixels: float = 0.0
    flooded: bool = False
    flood_exposure: float | None = None


class ReportOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    filename: str
    generated_at: datetime
    file_size_bytes: int = 0
    download_url: str


class AssessmentSummary(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    reference_code: str
    original_filename: str
    uploaded_at: datetime
    overall_severity: str | None = None
    severity_score: float | None = None
    flood_coverage_pct: float | None = None
    buildings_detected: int = 0
    buildings_damaged: int = 0
    buildings_destroyed: int = 0
    analysis_status: str
    progress: int = 0
    latitude: float | None = None
    longitude: float | None = None
    location_label: str | None = None
    thumbnail_url: str | None = None


class AssessmentDetail(AssessmentSummary):
    image_path: str
    image_width: int | None = None
    image_height: int | None = None
    image_size_bytes: int = 0
    processed_at: datetime | None = None
    error_message: str | None = None
    model_confidence: float | None = None
    uncertainty_note: str | None = None
    recommendations: list[str] = Field(default_factory=list)
    model_info: dict[str, Any] = Field(default_factory=dict)
    statistics: dict[str, Any] = Field(default_factory=dict)
    explanations: list[dict[str, Any]] = Field(default_factory=list)
    detections: list[DetectionOut] = Field(default_factory=list)
    reports: list[ReportOut] = Field(default_factory=list)
    artifacts: dict[str, str] = Field(default_factory=dict)


class AnalyzeRequest(BaseModel):
    assessment_id: int
    latitude: float | None = Field(default=None, ge=-90, le=90)
    longitude: float | None = Field(default=None, ge=-180, le=180)
    location_label: str | None = Field(default=None, max_length=255)
    synchronous: bool = Field(
        default=False,
        description="When true the request blocks until analysis finishes; "
                    "otherwise the analysis runs as a background job.")

    @field_validator("location_label")
    @classmethod
    def _strip(cls, v: str | None) -> str | None:
        if v is None:
            return None
        v = v.strip()
        return v or None


class UploadResponse(BaseModel):
    assessment_id: int
    reference_code: str
    filename: str
    size_bytes: int
    width: int | None = None
    height: int | None = None
    message: str = "Image uploaded successfully."


class AnalyzeAccepted(BaseModel):
    assessment_id: int
    reference_code: str
    status: str
    progress: int
    message: str


class DashboardStats(BaseModel):
    total_assessments: int = 0
    completed_assessments: int = 0
    failed_assessments: int = 0
    total_images_analysed: int = 0
    total_buildings_detected: int = 0
    total_damaged_buildings: int = 0
    total_destroyed_buildings: int = 0
    average_flood_coverage: float = 0.0
    severity_distribution: dict[str, int] = Field(default_factory=dict)
    damage_breakdown: dict[str, int] = Field(default_factory=dict)
    flood_coverage_samples: list[dict[str, Any]] = Field(default_factory=list)
    trend: list[dict[str, Any]] = Field(default_factory=list)
    recent: list[AssessmentSummary] = Field(default_factory=list)
    events: list[dict[str, Any]] = Field(default_factory=list)
    has_data: bool = False


class HealthResponse(BaseModel):
    status: str
    app: str
    version: str
    database: str
    models: dict[str, bool]
    timestamp: datetime
