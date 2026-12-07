"""Shared image preprocessing utilities used by every model.

All models in this project consume 8-bit RGB tensors normalised with the
ImageNet statistics, so that the pretrained ImageNet backbones used by the
damage classifier and the YOLO detector behave as expected.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def imread_rgb(path: str | Path) -> np.ndarray:
    """Read an image as an RGB uint8 array.

    Handles three cases:

    1. Ordinary photographs / PNG / JPEG  -> PIL, with EXIF orientation applied.
    2. Multi-band GeoTIFF (e.g. a 13-band Sentinel-2 L2A chip) -> the red,
       green and blue bands (B4, B3, B2) are extracted and percentile
       stretched over the valid (non no-data) pixels, exactly as the training
       pipeline does.
    3. Anything PIL cannot decode -> OpenCV.
    """
    path = str(path)
    try:
        with Image.open(path) as im:
            mode = im.mode
            if mode in ("I", "I;16", "F"):
                # single-band high-dynamic-range raster: not a colour image
                raise ValueError("single band raster")
            im = ImageOps.exif_transpose(im)
            im = im.convert("RGB")
            return np.asarray(im, dtype=np.uint8)
    except Exception:
        rgb = _read_multiband_geotiff(path)
        if rgb is not None:
            return rgb
        img = cv2.imread(path, cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError(f"Unable to read image: {path}")
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def _read_multiband_geotiff(path: str) -> np.ndarray | None:
    """Render bands 4/3/2 (red/green/blue) of a multi-band GeoTIFF as RGB."""
    try:
        import rasterio
    except ImportError:
        return None
    try:
        with rasterio.open(path) as ds:
            if ds.count < 3:
                return None
            idx = [4, 3, 2] if ds.count >= 4 else [3, 2, 1]
            arr = ds.read(idx).astype(np.float32)
            nodata = ds.nodata
    except Exception:
        return None

    if nodata is not None:
        valid = arr[0] > float(nodata)
    else:
        valid = arr[0] > 0
    if valid.sum() < 64:
        valid = arr[0] > 0
    if valid.sum() == 0:
        return None

    out = np.zeros((arr.shape[1], arr.shape[2], 3), dtype=np.uint8)
    for c in range(3):
        band = arr[c]
        vals = band[valid]
        lo = float(np.percentile(vals, 2))
        hi = float(np.percentile(vals, 98))
        if hi <= lo:
            lo, hi = float(vals.min()), float(vals.max()) + 1e-6
        scaled = (band - lo) / max(1e-6, hi - lo)
        out[..., c] = np.clip(scaled * 255.0, 0, 255).astype(np.uint8)
    out[~valid] = 0
    return out


def resize_keep_aspect(img: np.ndarray, size: int | tuple[int, int]) -> np.ndarray:
    """Resize so the image fits inside ``size`` preserving aspect ratio."""
    if isinstance(size, int):
        size = (size, size)
    h, w = img.shape[:2]
    scale = min(size[0] / h, size[1] / w)
    nh, nw = max(1, int(round(h * scale))), max(1, int(round(w * scale)))
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    return cv2.resize(img, (nw, nh), interpolation=interp)


def letterbox(img: np.ndarray, size: int = 640, pad_value: int = 114):
    """Resize and pad to a square canvas (YOLO style)."""
    h, w = img.shape[:2]
    scale = min(size / h, size / w)
    nh, nw = int(round(h * scale)), int(round(w * scale))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR if scale >= 1 else cv2.INTER_AREA)
    canvas = np.full((size, size, 3), pad_value, dtype=np.uint8)
    top = (size - nh) // 2
    left = (size - nw) // 2
    canvas[top:top + nh, left:left + nw] = resized
    return canvas, scale, (left, top)


def normalize(img: np.ndarray) -> np.ndarray:
    """uint8 HWC RGB -> float32 CHW normalised tensor."""
    arr = img.astype(np.float32) / 255.0
    arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
    return np.transpose(arr, (2, 0, 1))


def denormalize(arr: np.ndarray) -> np.ndarray:
    """float32 CHW normalised -> uint8 HWC RGB."""
    arr = np.transpose(arr, (1, 2, 0))
    arr = arr * IMAGENET_STD + IMAGENET_MEAN
    return np.clip(arr * 255.0, 0, 255).astype(np.uint8)


def load_image_tensor(path: str | Path, size: int | tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """Return (normalised CHW tensor, original RGB uint8 image)."""
    img = imread_rgb(path)
    orig = img.copy()
    img = resize_keep_aspect(img, size)
    return normalize(img), orig


def to_tensor_batch(chw: np.ndarray):
    """Convert an HWC uint8 array into a NCHW float tensor."""
    import torch

    return torch.from_numpy(normalize(chw)).unsqueeze(0)
