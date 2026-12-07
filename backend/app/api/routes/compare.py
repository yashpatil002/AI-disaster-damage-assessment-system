"""Before/after comparison endpoint.

The comparison is an ephemeral analysis: it is deliberately *not* stored as an
assessment, so it never appears in the assessment history, dashboard or map.
Only the generated artefacts are written to the storage folder so the browser
can display them.
"""
from __future__ import annotations

import io
import logging
import uuid
from pathlib import Path

from fastapi import APIRouter, File, UploadFile

from app.core.config import settings
from app.core.exceptions import ValidationError
from app.core.security import secure_filename, validate_extension, validate_size
from app.services import analysis_service

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/assessments", tags=["comparison"])


async def _store_upload(file: UploadFile, folder: Path) -> Path:
    name = file.filename or "image"
    validate_extension(name)
    payload = await file.read()
    validate_size(len(payload))
    try:
        from PIL import Image
        probe = Image.open(io.BytesIO(payload))
        probe.verify()
    except Exception as exc:
        raise ValidationError(f"'{name}' is not a valid image ({exc}).") from exc
    folder.mkdir(parents=True, exist_ok=True)
    dest = folder / secure_filename(name)
    dest.write_bytes(payload)
    return dest


@router.post("/compare", summary="Compare a pre-disaster and a post-disaster image")
async def compare_images(
    pre_image: UploadFile = File(..., description="Pre-disaster image"),
    post_image: UploadFile = File(..., description="Post-disaster image"),
):
    token = uuid.uuid4().hex[:12]
    folder = settings.results_dir / "comparisons" / token
    pre_path = await _store_upload(pre_image, folder / "pre")
    post_path = await _store_upload(post_image, folder / "post")

    result = analysis_service.run_comparison(pre_path, post_path, folder / "out")

    result["artifacts"]["pre_image"] = str(pre_path)
    result["artifacts"]["post_image"] = str(post_path)

    # The pipeline returns absolute filesystem paths; the browser needs URLs
    # served by the /files mount. Convert every artefact once, here.
    storage_root = settings.storage_dir.resolve()
    for key, value in list(result["artifacts"].items()):
        if not isinstance(value, str) or not value:
            continue
        try:
            rel = Path(value).resolve().relative_to(storage_root)
            result["artifacts"][key] = f"/files/{rel.as_posix()}"
        except (ValueError, OSError):
            pass
    return result
