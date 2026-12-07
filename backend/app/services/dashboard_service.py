"""Dashboard statistics - every number is computed from the database."""
from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime, timezone

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.models.assessment import Assessment, AssessmentStatus
from app.models.detection import Detection
from app.schemas.assessment import DashboardStats
from app.schemas.mappers import summary_from_model

# The dashboard chart uses three categories. "Severe" assessments are merged
# into "High" so that the chart and the API expose the same three buckets.
SEVERITY_ORDER = ["Low", "Moderate", "High"]
DAMAGE_ORDER = ["no-damage", "moderate-damage", "destroyed"]


def build_dashboard_stats(db: Session, recent_limit: int = 8) -> DashboardStats:
    rows = list(db.execute(select(Assessment)).scalars().all())
    completed = [a for a in rows if a.analysis_status == AssessmentStatus.COMPLETED.value]
    failed = [a for a in rows if a.analysis_status == AssessmentStatus.FAILED.value]

    total_buildings = sum(a.buildings_detected or 0 for a in completed)
    total_damaged = sum(a.buildings_damaged or 0 for a in completed)
    total_destroyed = sum(a.buildings_destroyed or 0 for a in completed)

    coverages = [a.flood_coverage_pct for a in completed if a.flood_coverage_pct is not None]
    avg_coverage = round(sum(coverages) / len(coverages), 2) if coverages else 0.0

    severity_counts = Counter(a.overall_severity for a in completed if a.overall_severity)
    severity_distribution = {s: severity_counts.get(s, 0) for s in SEVERITY_ORDER}
    severity_distribution["High"] += severity_counts.get("Severe", 0)

    # building level damage breakdown straight from the detections table
    damage_rows = db.execute(
        select(Detection.damage_category, func.count(Detection.id))
        .join(Assessment, Assessment.id == Detection.assessment_id)
        .where(Assessment.analysis_status == AssessmentStatus.COMPLETED.value)
        .group_by(Detection.damage_category)
    ).all()
    damage_counter = {c: int(n) for c, n in damage_rows}
    damage_breakdown = {d: damage_counter.get(d, 0) for d in DAMAGE_ORDER}

    flood_samples = [
        {"reference_code": a.reference_code, "coverage_pct": a.flood_coverage_pct,
         "severity": a.overall_severity, "uploaded_at": a.uploaded_at.isoformat()}
        for a in completed if a.flood_coverage_pct is not None
    ][:50]

    # daily trend
    by_day: dict[str, dict] = defaultdict(lambda: {"assessments": 0, "coverage": 0.0})
    for a in completed:
        day = a.uploaded_at.strftime("%Y-%m-%d")
        by_day[day]["assessments"] += 1
        by_day[day]["coverage"] += (a.flood_coverage_pct or 0.0)
    trend = [{"date": d, "assessments": v["assessments"],
              "average_flood_coverage": round(v["coverage"] / max(1, v["assessments"]), 2)}
             for d, v in sorted(by_day.items())]

    # geospatial events (only assessments where the user supplied coordinates)
    events = [
        {"id": a.id, "reference_code": a.reference_code, "latitude": a.latitude,
         "longitude": a.longitude, "severity": a.overall_severity,
         "location_label": a.location_label, "flood_coverage_pct": a.flood_coverage_pct,
         "buildings_detected": a.buildings_detected,
         "uploaded_at": a.uploaded_at.isoformat()}
        for a in completed
        if a.latitude is not None and a.longitude is not None
    ]

    recent = [summary_from_model(a) for a in
              sorted(rows, key=lambda x: x.uploaded_at, reverse=True)[:recent_limit]]

    return DashboardStats(
        total_assessments=len(rows),
        completed_assessments=len(completed),
        failed_assessments=len(failed),
        total_images_analysed=len(completed),
        total_buildings_detected=total_buildings,
        total_damaged_buildings=total_damaged,
        total_destroyed_buildings=total_destroyed,
        average_flood_coverage=avg_coverage,
        severity_distribution=severity_distribution,
        damage_breakdown=damage_breakdown,
        flood_coverage_samples=flood_samples,
        trend=trend,
        recent=recent,
        events=events,
        has_data=len(rows) > 0,
    )
