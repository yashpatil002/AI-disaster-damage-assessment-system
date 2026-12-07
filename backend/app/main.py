"""FastAPI application entry point for the Flood Damage Assessment System."""
from __future__ import annotations

import logging
import sys
from pathlib import Path

# Make the project root importable so that the `ai_models` package resolves.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from fastapi import FastAPI, Request  # noqa: E402
from fastapi.middleware.cors import CORSMiddleware  # noqa: E402
from fastapi.responses import JSONResponse  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402

from app.api import api_router  # noqa: E402
from app.core.config import settings  # noqa: E402
from app.core.exceptions import AppError  # noqa: E402
from app.core.logging_config import setup_logging  # noqa: E402
from app.database.init_db import init_db  # noqa: E402

setup_logging()
logger = logging.getLogger(__name__)

DESCRIPTION = """
AI-powered flood disaster damage assessment platform.

The API combines three **genuinely trained** computer-vision models:

* **Floodwater segmentation** - residual U-Net trained on the Sen1Floods11
  hand-labelled flood dataset.
* **Building detection** - YOLOv8n trained on the xBD (xView2) building
  polygons.
* **Building damage classification** - ResNet-18 fine-tuned on xBD building
  crops using three deployed classes (`no-damage`, `moderate-damage`,
  `destroyed`); the original `minor-damage` and `major-damage` subtypes are
  merged into `moderate-damage`.

All results returned by the API are produced by actual model inference.
"""

app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description=DESCRIPTION,
    docs_url="/docs",
    redoc_url="/redoc",
    openapi_url="/openapi.json",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=list(settings.cors_origins),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(api_router, prefix=settings.api_prefix)


@app.exception_handler(AppError)
async def app_error_handler(_request: Request, exc: AppError):
    return JSONResponse(status_code=exc.status_code,
                        content={"error": exc.message, "detail": exc.detail})


@app.on_event("startup")
def on_startup() -> None:
    logger.info("Starting %s v%s", settings.app_name, settings.app_version)
    init_db()
    logger.info("Database ready at %s", settings.database_url)


@app.on_event("shutdown")
def on_shutdown() -> None:
    logger.info("Shutting down")


# ---------------------------------------------------------------- static files
# Uploaded images, generated artefacts and reports are served from the
# storage directory (never from the database).
_storage = settings.storage_dir
_storage.mkdir(parents=True, exist_ok=True)
app.mount("/files", StaticFiles(directory=str(_storage)), name="files")


@app.get("/", include_in_schema=False)
def root():
    return {
        "name": settings.app_name,
        "version": settings.app_version,
        "docs": "/docs",
        "health": f"{settings.api_prefix}/health",
    }
