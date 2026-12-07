"""Application configuration.

All paths are resolved relative to the project root so the application can be
started from any working directory.  Values may be overridden through
environment variables or a `.env` file at the project root.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]


def _load_dotenv(path: Path) -> None:
    """Minimal .env loader (no external dependency)."""
    if not path.exists():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        os.environ.setdefault(key, value)


_load_dotenv(PROJECT_ROOT / ".env")


def _env(key: str, default: str) -> str:
    return os.environ.get(key, default)


def _env_int(key: str, default: int) -> int:
    try:
        return int(os.environ.get(key, default))
    except (TypeError, ValueError):
        return default


def _env_float(key: str, default: float) -> float:
    try:
        return float(os.environ.get(key, default))
    except (TypeError, ValueError):
        return default


def settings_storage_default(sub: str) -> Path:
    """Resolve a storage sub-folder, honouring the STORAGE_DIR override."""
    base = Path(os.environ.get("STORAGE_DIR", str(PROJECT_ROOT / "storage")))
    return base / sub


@dataclass(frozen=True)
class Settings:
    app_name: str = field(default_factory=lambda: _env("APP_NAME", "AI-Based Flood Disaster Damage Assessment System"))
    app_version: str = field(default_factory=lambda: _env("APP_VERSION", "1.0.0"))
    api_prefix: str = field(default_factory=lambda: _env("API_PREFIX", "/api"))
    debug: bool = field(default_factory=lambda: _env("DEBUG", "false").lower() == "true")

    # --- storage -------------------------------------------------------
    project_root: Path = PROJECT_ROOT
    data_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "data")
    storage_dir: Path = field(default_factory=lambda: Path(
        _env("STORAGE_DIR", str(PROJECT_ROOT / "storage"))))
    uploads_dir: Path = field(default_factory=lambda: Path(
        _env("UPLOADS_DIR", str(settings_storage_default("uploads")))))
    results_dir: Path = field(default_factory=lambda: Path(
        _env("RESULTS_DIR", str(settings_storage_default("results")))))
    reports_dir: Path = field(default_factory=lambda: Path(
        _env("REPORTS_DIR", str(settings_storage_default("reports")))))
    models_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "ai_models")

    # --- database ------------------------------------------------------
    database_url: str = field(default_factory=lambda: _env(
        "DATABASE_URL", f"sqlite:///{(PROJECT_ROOT / 'storage' / 'flood_damage.db').as_posix()}"))

    # --- upload constraints -------------------------------------------
    max_upload_mb: int = field(default_factory=lambda: _env_int("MAX_UPLOAD_MB", 25))
    allowed_mime_types: tuple[str, ...] = (
        "image/jpeg", "image/jpg", "image/png", "image/tiff", "image/webp", "image/bmp")
    allowed_extensions: tuple[str, ...] = (".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp", ".bmp")

    # --- CORS ----------------------------------------------------------
    cors_origins: tuple[str, ...] = field(
        default_factory=lambda: tuple(
            o.strip() for o in _env("CORS_ORIGINS",
                                    "http://localhost:5173,http://127.0.0.1:5173,"
                                    "http://localhost:4173,http://127.0.0.1:4173").split(",") if o.strip()))

    # --- model weights --------------------------------------------------
    flood_segmentation_weights: Path = field(default_factory=lambda: Path(
        _env("FLOOD_SEGMENTATION_WEIGHTS",
             str(PROJECT_ROOT / "ai_models" / "flood_segmentation" / "weights" / "flood_unet.pt"))))
    building_detection_weights: Path = field(default_factory=lambda: Path(
        _env("BUILDING_DETECTION_WEIGHTS",
             str(PROJECT_ROOT / "ai_models" / "building_detection" / "weights" / "building_yolov8n.pt"))))
    damage_classification_weights: Path = field(default_factory=lambda: Path(
        _env("DAMAGE_CLASSIFICATION_WEIGHTS",
             str(PROJECT_ROOT / "ai_models" / "damage_classification" / "weights" / "damage_resnet18.pt"))))

    # --- inference -------------------------------------------------------
    device: str = field(default_factory=lambda: _env("DEVICE", "auto"))  # auto|cpu|cuda
    detection_conf_threshold: float = field(default_factory=lambda: _env_float("DETECTION_CONF_THRESHOLD", 0.25))
    # Selected on the Sen1Floods11/FloodNet *validation* split by
    # scripts/tune_segmentation_threshold.py (best validation IoU at 0.40).
    segmentation_threshold: float = field(default_factory=lambda: _env_float("SEGMENTATION_THRESHOLD", 0.4))

    def ensure_directories(self) -> None:
        for d in (self.data_dir, self.storage_dir, self.uploads_dir,
                  self.results_dir, self.reports_dir, self.models_dir):
            d.mkdir(parents=True, exist_ok=True)


settings = Settings()
settings.ensure_directories()
