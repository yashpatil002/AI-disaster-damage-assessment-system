"""Detection ORM model - one row per detected building."""
from __future__ import annotations

import enum

from sqlalchemy import Float, ForeignKey, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database.session import Base


class DamageCategory(str, enum.Enum):
    """Damage categories produced by the deployed classifier.

    The xBD dataset itself distinguishes four damage states
    (``no-damage``, ``minor-damage``, ``major-damage``, ``destroyed``).
    ``minor-damage`` and ``major-damage`` are merged into ``moderate-damage``
    because they are confused with one another far more often than with any
    other class, and because the merge roughly doubles the amount of training
    data available for the combined class.

    The mapping is applied in ``scripts/prepare_dataset.py`` and documented in
    ``DATASET_DOCUMENTATION.md``.
    """

    NO_DAMAGE = "no-damage"
    MODERATE_DAMAGE = "moderate-damage"
    DESTROYED = "destroyed"


#: Display labels for the damage categories.
DAMAGE_LABELS = {
    "no-damage": "No damage",
    "moderate-damage": "Moderate damage",
    "destroyed": "Destroyed",
}

#: The original xBD subtypes and the deployed class they map to.
XBD_SUBTYPE_MERGE = {
    "no-damage": "no-damage",
    "minor-damage": "moderate-damage",
    "major-damage": "moderate-damage",
    "destroyed": "destroyed",
}


class Detection(Base):
    __tablename__ = "detections"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    assessment_id: Mapped[int] = mapped_column(
        ForeignKey("assessments.id", ondelete="CASCADE"), index=True)

    object_type: Mapped[str] = mapped_column(String(64), default="building")
    damage_category: Mapped[str] = mapped_column(String(32), default=DamageCategory.NO_DAMAGE.value)
    confidence: Mapped[float] = mapped_column(Float, default=0.0)
    detection_confidence: Mapped[float | None] = mapped_column(Float, nullable=True)
    damage_confidence: Mapped[float | None] = mapped_column(Float, nullable=True)
    damage_probabilities: Mapped[str | None] = mapped_column(Text, nullable=True)

    # bounding box in original image pixel coordinates
    x_min: Mapped[float] = mapped_column(Float, default=0.0)
    y_min: Mapped[float] = mapped_column(Float, default=0.0)
    x_max: Mapped[float] = mapped_column(Float, default=0.0)
    y_max: Mapped[float] = mapped_column(Float, default=0.0)

    # segmentation reference (relative path to a per-object mask, optional)
    mask_path: Mapped[str | None] = mapped_column(String(1024), nullable=True)
    area_pixels: Mapped[float] = mapped_column(Float, default=0.0)
    flooded: Mapped[bool] = mapped_column(default=False)
    flood_exposure: Mapped[float | None] = mapped_column(Float, nullable=True)

    assessment: Mapped["Assessment"] = relationship(back_populates="detections")  # noqa: F821
