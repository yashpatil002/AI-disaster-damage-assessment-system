"""Rendering helpers that turn raw model output into analyst-friendly images."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

# Damage category -> BGR colour (OpenCV ordering)
DAMAGE_COLORS = {
    "no-damage": (86, 180, 74),        # green
    "moderate-damage": (0, 190, 240),  # amber
    "destroyed": (48, 48, 220),        # red
}
WATER_COLOR = (222, 140, 40)           # blue-ish (BGR)
SEVERITY_COLORS = {
    "Low": (86, 180, 74),
    "Moderate": (0, 190, 240),
    "High": (40, 90, 230),
    "Severe": (48, 48, 220),
}


def _ensure_bgr(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if img.shape[2] == 4:
        return cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    return img


def save_image(path: str | Path, img: np.ndarray) -> str:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    img = _ensure_bgr(img)
    if img.shape[2] == 3:
        ok, buf = cv2.imencode(path.suffix or ".png", img)
        if not ok:
            raise ValueError(f"Failed to encode image for {path}")
        path.write_bytes(buf.tobytes())
    return str(path)


def segmentation_overlay(image: np.ndarray, mask: np.ndarray, alpha: float = 0.55
                         ) -> np.ndarray:
    """Blend the floodwater mask over the original image."""
    image = _ensure_bgr(image.copy())
    mask = (mask > 0).astype(np.uint8)
    if mask.sum() == 0:
        return image
    overlay = image.copy()
    overlay[mask > 0] = WATER_COLOR
    out = cv2.addWeighted(overlay, alpha, image, 1 - alpha, 0)
    # crisp outline
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, contours, -1, (255, 255, 255), 2)
    return out


def draw_detections(image: np.ndarray, detections: list[dict], show_labels: bool = True,
                    thickness_scale: float = 1.0) -> np.ndarray:
    """Draw bounding boxes coloured by damage category."""
    out = _ensure_bgr(image.copy())
    h, w = out.shape[:2]
    base = max(1, int(round(min(h, w) / 400)))
    thickness = max(1, int(round(base * 2 * thickness_scale)))
    font_scale = max(0.35, base * 0.45)

    for det in detections:
        x0 = int(det["x_min"]); y0 = int(det["y_min"])
        x1 = int(det["x_max"]); y1 = int(det["y_max"])
        category = det.get("damage_category", "no-damage")
        color = DAMAGE_COLORS.get(category, (200, 200, 200))
        cv2.rectangle(out, (x0, y0), (x1, y1), color, thickness)

        if show_labels:
            conf = float(det.get("confidence", 0.0))
            label = f"{category} {conf * 100:.0f}%"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX,
                                          font_scale, thickness)
            ty = y0 - 4 if y0 - th - 6 > 0 else y0 + th + 6
            tx = x0
            cv2.rectangle(out, (tx, ty - th - 4), (tx + tw + 4, ty + 3), color, -1)
            cv2.putText(out, label, (tx + 2, ty - 2), cv2.FONT_HERSHEY_SIMPLEX,
                        font_scale, (255, 255, 255), max(1, thickness - 1), cv2.LINE_AA)
    return out


def combined_annotated(image: np.ndarray, mask: np.ndarray, detections: list[dict]) -> np.ndarray:
    out = segmentation_overlay(image, mask, alpha=0.45)
    return draw_detections(out, detections)


def damage_heatmap(image: np.ndarray, detections: list[dict], severity: str = "Moderate") -> np.ndarray:
    """Gaussian-blurred damage intensity map rendered with a heat colour map."""
    out = _ensure_bgr(image.copy())
    h, w = out.shape[:2]
    acc = np.zeros((h, w), dtype=np.float32)
    weights = {"no-damage": 0.05, "moderate-damage": 0.45, "destroyed": 1.0}
    max_area = max((d.get("area_pixels", 1.0) for d in detections), default=1.0)
    for det in detections:
        wgt = weights.get(det.get("damage_category", "no-damage"), 0.05)
        size_factor = 0.6 + 0.4 * (det.get("area_pixels", 0.0) / max_area)
        cx = int((det["x_min"] + det["x_max"]) / 2)
        cy = int((det["y_min"] + det["y_max"]) / 2)
        rad = max(12, int(0.45 * max(det["x_max"] - det["x_min"],
                                     det["y_max"] - det["y_min"])))
        cv2.circle(acc, (cx, cy), rad, float(wgt * size_factor), -1)
    acc = cv2.GaussianBlur(acc, (0, 0), sigmaX=max(8, min(h, w) / 12))
    if acc.max() > 0:
        acc = acc / acc.max()
    heat = cv2.applyColorMap((acc * 255).astype(np.uint8), cv2.COLORMAP_JET)
    heat = cv2.bitwise_and(heat, np.full_like(heat, 255))
    alpha = (acc * 0.65)[..., None]
    out = (out * (1 - alpha) + heat * alpha).astype(np.uint8)

    # legend
    legend = [
        ("no damage", DAMAGE_COLORS["no-damage"]),
        ("moderate damage", DAMAGE_COLORS["moderate-damage"]),
        ("destroyed", DAMAGE_COLORS["destroyed"]),
    ]
    base = max(1, int(round(min(h, w) / 400)))
    y = base * 22
    for name, color in legend:
        cv2.rectangle(out, (base * 10, y), (base * 10 + base * 16, y + base * 11), color, -1)
        cv2.putText(out, name, (base * 30, y + base * 9), cv2.FONT_HERSHEY_SIMPLEX,
                    base * 0.42, (255, 255, 255), 1, cv2.LINE_AA)
        y += base * 15
    return out


def change_map(pre: np.ndarray, post: np.ndarray, threshold: int = 28) -> np.ndarray:
    """Absolute-difference change map between two aligned images."""
    pre = _ensure_bgr(pre)
    post = _ensure_bgr(post)
    if pre.shape != post.shape:
        post = cv2.resize(post, (pre.shape[1], pre.shape[0]))
    diff = cv2.absdiff(pre, post)
    gray = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)
    _, binary = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY)
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    return binary
