"""Assessment ORM model."""
from __future__ import annotations

import enum
from datetime import datetime, timezone

from sqlalchemy import DateTime, Float, ForeignKey, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database.session import Base


class Severity(str, enum.Enum):
    """Overall image-level damage severity."""

    LOW = "Low"
    MODERATE = "Moderate"
    HIGH = "High"
    SEVERE = "Severe"


class AssessmentStatus(str, enum.Enum):
    UPLOADED = "uploaded"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"


class Assessment(Base):
    __tablename__ = "assessments"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    reference_code: Mapped[str] = mapped_column(String(32), unique=True, index=True)

    original_filename: Mapped[str] = mapped_column(String(255))
    stored_filename: Mapped[str] = mapped_column(String(255))
    image_path: Mapped[str] = mapped_column(String(1024))
    image_size_bytes: Mapped[int] = mapped_column(Integer, default=0)
    image_width: Mapped[int | None] = mapped_column(Integer, nullable=True)
    image_height: Mapped[int | None] = mapped_column(Integer, nullable=True)

    uploaded_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(timezone.utc), index=True)
    processed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    overall_severity: Mapped[str | None] = mapped_column(String(32), nullable=True, index=True)
    severity_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    flood_coverage_pct: Mapped[float | None] = mapped_column(Float, nullable=True)
    buildings_detected: Mapped[int] = mapped_column(Integer, default=0)
    buildings_damaged: Mapped[int] = mapped_column(Integer, default=0)
    buildings_destroyed: Mapped[int] = mapped_column(Integer, default=0)

    analysis_status: Mapped[str] = mapped_column(
        String(32), default=AssessmentStatus.UPLOADED.value, index=True)
    progress: Mapped[int] = mapped_column(Integer, default=0)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)

    # optional, user-supplied geolocation (never invented by the system)
    latitude: Mapped[float | None] = mapped_column(Float, nullable=True)
    longitude: Mapped[float | None] = mapped_column(Float, nullable=True)
    location_label: Mapped[str | None] = mapped_column(String(255), nullable=True)

    # paths of generated artefacts (relative to project root)
    segmentation_path: Mapped[str | None] = mapped_column(String(1024), nullable=True)
    detection_path: Mapped[str | None] = mapped_column(String(1024), nullable=True)
    annotated_path: Mapped[str | None] = mapped_column(String(1024), nullable=True)
    heatmap_path: Mapped[str | None] = mapped_column(String(1024), nullable=True)
    mask_path: Mapped[str | None] = mapped_column(String(1024), nullable=True)

    model_confidence: Mapped[float | None] = mapped_column(Float, nullable=True)
    uncertainty_note: Mapped[str | None] = mapped_column(Text, nullable=True)
    recommendations: Mapped[str | None] = mapped_column(Text, nullable=True)  # JSON list
    model_info: Mapped[str | None] = mapped_column(Text, nullable=True)        # JSON object
    statistics: Mapped[str | None] = mapped_column(Text, nullable=True)        # JSON object
    explanations: Mapped[str | None] = mapped_column(Text, nullable=True)      # JSON list

    detections: Mapped[list["Detection"]] = relationship(
        back_populates="assessment", cascade="all, delete-orphan", passive_deletes=True)
    reports: Mapped[list["Report"]] = relationship(
        back_populates="assessment", cascade="all, delete-orphan", passive_deletes=True)
