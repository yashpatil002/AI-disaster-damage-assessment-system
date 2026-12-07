"""Reliable schema initialisation.

A lightweight, versioned migration mechanism is used: every schema change is
recorded in the ``schema_migrations`` table together with a monotonically
increasing revision number.  On start-up the application applies any pending
migrations.  ``create_all`` is used as the baseline so that the schema is
always created for a fresh database.
"""
from __future__ import annotations

import logging
from datetime import datetime, timezone

from sqlalchemy import text
from sqlalchemy.orm import Session

from app.database.session import Base, engine

logger = logging.getLogger(__name__)

# Revision -> list of SQL statements executed after `create_all`.
MIGRATIONS: dict[int, list[str]] = {
    1: [
        # baseline indexes (created idempotently)
        "CREATE INDEX IF NOT EXISTS ix_assessments_uploaded_at ON assessments (uploaded_at)",
        "CREATE INDEX IF NOT EXISTS ix_assessments_severity ON assessments (overall_severity)",
        "CREATE INDEX IF NOT EXISTS ix_detections_assessment_id ON detections (assessment_id)",
        "CREATE INDEX IF NOT EXISTS ix_reports_assessment_id ON reports (assessment_id)",
    ],
    2: [
        "ALTER TABLE assessments ADD COLUMN latitude REAL",
        "ALTER TABLE assessments ADD COLUMN longitude REAL",
        "ALTER TABLE assessments ADD COLUMN location_label VARCHAR(255)",
    ],
    3: [
        "ALTER TABLE assessments ADD COLUMN statistics TEXT",
        "ALTER TABLE detections ADD COLUMN detection_confidence REAL",
        "ALTER TABLE detections ADD COLUMN damage_confidence REAL",
        "ALTER TABLE detections ADD COLUMN damage_probabilities TEXT",
        "ALTER TABLE detections ADD COLUMN flood_exposure REAL",
    ],
    4: [
        "ALTER TABLE assessments ADD COLUMN explanations TEXT",
    ],
    5: [
        # The damage classifier now reports three classes: the two xBD
        # subtypes "minor-damage" and "major-damage" are reported as
        # "moderate-damage".  Existing rows are remapped accordingly.
        "UPDATE detections SET damage_category = 'moderate-damage' "
        "WHERE damage_category IN ('minor-damage', 'major-damage')",
    ],
}


def _ensure_migration_table(db: Session) -> None:
    db.execute(text(
        "CREATE TABLE IF NOT EXISTS schema_migrations ("
        "revision INTEGER PRIMARY KEY,"
        "applied_at VARCHAR(64) NOT NULL)"
    ))
    db.commit()


def _applied_revisions(db: Session) -> set[int]:
    rows = db.execute(text("SELECT revision FROM schema_migrations")).fetchall()
    return {int(r[0]) for r in rows}


def init_db() -> None:
    """Create tables and apply pending migrations. Safe to call repeatedly."""
    # Import models so that they are registered on Base.metadata
    from app.models import assessment, detection, report  # noqa: F401

    Base.metadata.create_all(bind=engine)

    with Session(engine) as db:
        _ensure_migration_table(db)
        applied = _applied_revisions(db)
        for revision in sorted(MIGRATIONS):
            if revision in applied:
                continue
            for statement in MIGRATIONS[revision]:
                try:
                    db.execute(text(statement))
                except Exception as exc:  # pragma: no cover - idempotency guard
                    logger.warning("Migration %s statement skipped (%s): %s",
                                   revision, statement.split("(")[0], exc)
            db.execute(
                text("INSERT INTO schema_migrations (revision, applied_at) VALUES (:r, :t)"),
                {"r": revision, "t": datetime.now(timezone.utc).isoformat()},
            )
            db.commit()
            logger.info("Applied schema migration revision %s", revision)


def drop_all() -> None:
    """Drop every table (used by the test-suite only)."""
    from app.models import assessment, detection, report  # noqa: F401
    Base.metadata.drop_all(bind=engine)
