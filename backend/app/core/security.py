"""Secure filename handling and upload validation helpers."""
from __future__ import annotations

import re
import uuid
from pathlib import Path

from app.core.config import settings
from app.core.exceptions import UnsupportedImageError, ValidationError

_SAFE_CHARS = re.compile(r"[^A-Za-z0-9._-]+")


def secure_filename(original_name: str | None, default_ext: str = ".png") -> str:
    """Return a filesystem-safe, collision-resistant filename.

    The original extension is preserved when it is one of the allowed
    extensions, otherwise ``default_ext`` is used.
    """
    name = Path(original_name or "").name
    stem, ext = os_splitext(name)
    stem = _SAFE_CHARS.sub("_", stem).strip("._") or "image"
    ext = ext.lower()
    if ext not in settings.allowed_extensions:
        ext = default_ext
    return f"{stem[:60]}_{uuid.uuid4().hex[:12]}{ext}"


def os_splitext(name: str) -> tuple[str, str]:
    idx = name.rfind(".")
    if idx <= 0:
        return name, ""
    return name[:idx], name[idx:]


def validate_extension(filename: str) -> None:
    ext = Path(filename).suffix.lower()
    if ext not in settings.allowed_extensions:
        raise UnsupportedImageError(
            f"Unsupported file extension '{ext}'. Allowed: "
            f"{', '.join(settings.allowed_extensions)}")


def validate_size(size_bytes: int) -> None:
    limit = settings.max_upload_mb * 1024 * 1024
    if size_bytes <= 0:
        raise ValidationError("Uploaded file is empty.")
    if size_bytes > limit:
        raise ValidationError(
            f"Uploaded file is {size_bytes / 1_048_576:.1f} MB which exceeds the "
            f"{settings.max_upload_mb} MB limit.")


def guess_mime(filename: str) -> str:
    ext = Path(filename).suffix.lower()
    return {
        ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png",
        ".tif": "image/tiff", ".tiff": "image/tiff", ".webp": "image/webp",
        ".bmp": "image/bmp",
    }.get(ext, "application/octet-stream")
