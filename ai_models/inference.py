"""Unified inference pipeline for flood damage assessment.

The pipeline combines three genuinely trained models:

1. **Floodwater segmentation** - residual U-Net trained on Sen1Floods11
   hand-labelled flood maps (``ai_models/flood_segmentation``).
2. **Building detection** - YOLOv8n trained on xBD building polygons
   (``ai_models/building_detection``).
3. **Building damage classification** - ResNet-18 fine-tuned on xBD building
   crops with the original xBD damage subtypes
   (``ai_models/damage_classification``).

Everything returned by :meth:`DamageAnalysisPipeline.analyze` is derived from
actual model forward passes - no value is random or hard coded.
"""
from __future__ import annotations

import json
import logging
import threading
import time
from pathlib import Path

import cv2
import numpy as np

from ai_models.errors import (InferenceError, ModelUnavailableError,
                              UnsupportedImageError)
from ai_models.preprocessing.image_utils import imread_rgb, normalize
from ai_models.visualization import (DAMAGE_COLORS, change_map, combined_annotated,
                                     damage_heatmap, draw_detections, save_image,
                                     segmentation_overlay)

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_FLOOD_WEIGHTS = PROJECT_ROOT / "ai_models" / "flood_segmentation" / "weights" / "flood_unet.pt"
DEFAULT_DET_WEIGHTS = PROJECT_ROOT / "ai_models" / "building_detection" / "weights" / "building_yolov8n.pt"
DEFAULT_DAMAGE_WEIGHTS = PROJECT_ROOT / "ai_models" / "damage_classification" / "weights" / "damage_resnet18.pt"

# Damage classes used by the deployed classifier.  The xBD dataset itself
# distinguishes four states; "minor-damage" and "major-damage" are merged into
# "moderate-damage" because they are confused with each other far more often
# than with any other class (see MODEL_DOCUMENTATION.md).
DAMAGE_CLASSES = ["no-damage", "moderate-damage", "destroyed"]

# Contribution of each damage class to the building-damage score.  The four
# original xBD subtypes are kept here as well so that an older four-class
# checkpoint still produces a sensible severity score.
DAMAGE_SEVERITY_WEIGHT = {
    "no-damage": 0.00,
    "moderate-damage": 0.45,
    "minor-damage": 0.25,
    "major-damage": 0.60,
    "destroyed": 1.00,
}

# Severity thresholds on the 0-100 severity score.
SEVERITY_BANDS = [
    (12.0, "Low"),
    (32.0, "Moderate"),
    (60.0, "High"),
    (100.1, "Severe"),
]

# Weights of the transparent severity formula (documented in MODEL_DOCUMENTATION.md).
SEVERITY_W_BUILDING = 0.65
SEVERITY_W_FLOOD = 0.35
FLOOD_COVERAGE_SATURATION = 50.0   # % coverage that counts as "full" flood score


def _snake(name: str) -> str:
    """``moderate-damage`` -> ``moderate_damage``."""
    return name.replace("-", "_")


def severity_from_score(score: float) -> str:
    for limit, label in SEVERITY_BANDS:
        if score < limit:
            return label
    return "Severe"


# --------------------------------------------------------------------------
class DamageAnalysisPipeline:
    """Loads the three models once and reuses them for every request."""

    def __init__(self, flood_weights: Path | None = None,
                 detection_weights: Path | None = None,
                 damage_weights: Path | None = None,
                 device: str = "auto",
                 conf_threshold: float = 0.25,
                 segmentation_threshold: float = 0.5):
        self.flood_weights = Path(flood_weights or DEFAULT_FLOOD_WEIGHTS)
        self.detection_weights = Path(detection_weights or DEFAULT_DET_WEIGHTS)
        self.damage_weights = Path(damage_weights or DEFAULT_DAMAGE_WEIGHTS)
        self.device_spec = device
        self.conf_threshold = conf_threshold
        self.segmentation_threshold = segmentation_threshold

        self._lock = threading.Lock()
        self._flood_model = None
        self._detector = None
        self._damage_model = None
        self._damage_classes = DAMAGE_CLASSES
        self._tile_size = 256
        self._device = None
        self._loaded = False

    # ------------------------------------------------------------ loading
    def _resolve_device(self):
        import torch
        if self.device_spec == "auto":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return torch.device(self.device_spec)

    @property
    def device(self):
        if self._device is None:
            self._device = self._resolve_device()
        return self._device

    def load(self) -> None:
        """Load all model weights (idempotent, thread-safe)."""
        with self._lock:
            if self._loaded:
                return
            import torch

            # ---- flood segmentation ----
            if not self.flood_weights.exists():
                raise ModelUnavailableError(
                    f"Flood segmentation weights not found at {self.flood_weights}. "
                    "Run scripts/train_models.py to train the model.")
            from ai_models.flood_segmentation.model import build_model
            ckpt = torch.load(self.flood_weights, map_location="cpu")
            model = build_model(num_classes=ckpt.get("num_classes", 1),
                                base=ckpt.get("base", 32))
            model.load_state_dict(ckpt["model_state"])
            model.eval().to(self.device)
            self._flood_model = model
            self._tile_size = int(ckpt.get("tile_size", 256))

            # ---- building detector ----
            if not self.detection_weights.exists():
                raise ModelUnavailableError(
                    f"Building detection weights not found at {self.detection_weights}. "
                    "Run scripts/train_models.py to train the model.")
            from ultralytics import YOLO
            self._detector = YOLO(str(self.detection_weights))

            # ---- damage classifier ----
            if not self.damage_weights.exists():
                raise ModelUnavailableError(
                    f"Damage classification weights not found at {self.damage_weights}. "
                    "Run scripts/train_models.py to train the model.")
            from ai_models.damage_classification.model import build_model as build_damage
            dckpt = torch.load(self.damage_weights, map_location="cpu")
            dmodel = build_damage(pretrained=False)
            dmodel.load_state_dict(dckpt["model_state"])
            dmodel.eval().to(self.device)
            self._damage_model = dmodel
            self._damage_classes = dckpt.get("classes", DAMAGE_CLASSES)

            self._loaded = True
            logger.info("All models loaded on device %s", self.device)

    def models_available(self) -> dict:
        """Report which model weights are present on disk."""
        return {
            "flood_segmentation": self.flood_weights.exists(),
            "building_detection": self.detection_weights.exists(),
            "damage_classification": self.damage_weights.exists(),
        }

    def model_info(self) -> dict:
        """Metadata about the loaded models (names, classes, metrics)."""
        info = {
            "flood_segmentation": {
                "name": "FloodUNet (residual U-Net)",
                "weights": str(self.flood_weights),
                "framework": "PyTorch",
                "task": "binary floodwater segmentation",
            },
            "building_detection": {
                "name": "YOLOv8n building detector",
                "weights": str(self.detection_weights),
                "framework": "Ultralytics",
                "task": "building detection",
                "classes": ["building"],
            },
            "damage_classification": {
                "name": "ResNet-18 damage classifier",
                "weights": str(self.damage_weights),
                "framework": "PyTorch / torchvision",
                "task": "building damage classification",
                "classes": self._damage_classes,
            },
            "device": str(self.device),
        }
        for key, folder in (("flood_segmentation", "flood_segmentation"),
                            ("building_detection", "building_detection"),
                            ("damage_classification", "damage_classification")):
            mpath = PROJECT_ROOT / "ai_models" / folder / "weights" / "metrics.json"
            if mpath.exists():
                try:
                    info[key]["evaluation"] = json.loads(mpath.read_text(encoding="utf-8"))
                except json.JSONDecodeError:
                    pass
        return info

    # ------------------------------------------------------------ helpers
    @staticmethod
    def _valid_pixel_mask(rgb: np.ndarray) -> np.ndarray:
        """Pixels that contain usable information.

        Only *pure black* pixels are treated as no-data.  This matches the
        convention of the rendered satellite chips (where the no-data region is
        written as 0/0/0) and, for ordinary photographs, excludes only the
        genuinely empty border.  Dark pixels are **not** excluded, because dark
        pixels are exactly what flooded water looks like.
        """
        return rgb.max(axis=2) > 0

    def _segment(self, rgb: np.ndarray):
        import torch
        if self._flood_model is None:
            raise InferenceError("Segmentation model is not loaded.")
        h, w = rgb.shape[:2]
        resized = cv2.resize(rgb, (self._tile_size, self._tile_size),
                             interpolation=cv2.INTER_AREA)
        x = torch.from_numpy(normalize(resized)).unsqueeze(0).to(self.device)
        with torch.no_grad():
            logits = self._flood_model(x)
        prob = torch.sigmoid(logits)[0, 0].cpu().numpy()
        prob = cv2.resize(prob, (w, h), interpolation=cv2.INTER_LINEAR)
        mask = (prob >= self.segmentation_threshold).astype(np.uint8)
        return mask, prob

    def _detect(self, rgb: np.ndarray) -> list[dict]:
        if self._detector is None:
            raise InferenceError("Detection model is not loaded.")
        # Ultralytics interprets numpy input as BGR (the OpenCV convention),
        # while the rest of the pipeline works in RGB - convert explicitly.
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        results = self._detector.predict(bgr, conf=self.conf_threshold, verbose=False,
                                         device=0 if str(self.device) == "cuda" else "cpu")
        if not results:
            return []
        res = results[0]
        boxes = getattr(res, "boxes", None)
        if boxes is None or len(boxes) == 0:
            return []
        out: list[dict] = []
        xyxy = boxes.xyxy.cpu().numpy()
        confs = boxes.conf.cpu().numpy()
        for (x0, y0, x1, y1), c in zip(xyxy, confs):
            x0 = max(0.0, float(x0)); y0 = max(0.0, float(y0))
            x1 = min(float(rgb.shape[1]), float(x1)); y1 = min(float(rgb.shape[0]), float(y1))
            if x1 - x0 < 6 or y1 - y0 < 6:
                continue
            out.append({
                "index": len(out),
                "x_min": x0, "y_min": y0, "x_max": x1, "y_max": y1,
                "detection_confidence": float(c),
                "damage_category": "no-damage",
                "confidence": float(c),
                "area_pixels": (x1 - x0) * (y1 - y0),
                "flooded": False,
            })
        return out

    def _classify_damage(self, rgb: np.ndarray, detections: list[dict]) -> None:
        """Assign an xBD damage category + confidence to every detection."""
        import torch
        if self._damage_model is None or not detections:
            return
        crops = []
        metas = []
        for det in detections:
            x0, y0 = int(det["x_min"]), int(det["y_min"])
            x1, y1 = int(det["x_max"]), int(det["y_max"])
            pad = int(0.08 * max(x1 - x0, y1 - y0))
            H, W = rgb.shape[:2]
            x0p, y0p = max(0, x0 - pad), max(0, y0 - pad)
            x1p, y1p = min(W, x1 + pad), min(H, y1 + pad)
            crop = rgb[y0p:y1p, x0p:x1p]
            if crop.size == 0:
                continue
            crop = cv2.resize(crop, (96, 96), interpolation=cv2.INTER_LINEAR)
            crops.append(normalize(crop))
            metas.append(det)

        if not crops:
            return
        batch = torch.from_numpy(np.stack(crops)).to(self.device)
        with torch.no_grad():
            logits = self._damage_model(batch)
        probs = torch.softmax(logits, dim=1).cpu().numpy()
        for det, p in zip(metas, probs):
            idx = int(np.argmax(p))
            det["damage_category"] = self._damage_classes[idx]
            det["damage_confidence"] = float(p[idx])
            det["damage_probabilities"] = {
                cls: round(float(p[i]), 4) for i, cls in enumerate(self._damage_classes)}
            det["confidence"] = round(float(p[idx]), 4)
            det["detection_confidence"] = det.get("detection_confidence", 0.0)

    # ------------------------------------------------------------ severity
    @staticmethod
    def compute_severity(flood_coverage: float, detections: list[dict],
                         classes: list[str] | None = None) -> tuple[str, float, dict]:
        """Transparent severity rule (see MODEL_DOCUMENTATION.md).

        ``classes`` defaults to the deployed three-class taxonomy; passing the
        four original xBD subtypes keeps an older checkpoint working.
        """
        classes = list(classes or DAMAGE_CLASSES)
        total = len(detections)
        counts = {c: 0 for c in classes}
        for d in detections:
            category = d.get("damage_category", "no-damage")
            if category not in counts:
                # map an unknown subtype onto the closest known class
                category = "moderate-damage" if "damage" in category else "no-damage"
            counts[category] += 1

        if total > 0:
            building_score = sum(
                DAMAGE_SEVERITY_WEIGHT.get(c, 0.0) * counts[c] for c in classes
            ) / total
        else:
            building_score = 0.0
        flood_score = min(1.0, max(0.0, flood_coverage) / FLOOD_COVERAGE_SATURATION)
        score = 100.0 * (SEVERITY_W_BUILDING * building_score + SEVERITY_W_FLOOD * flood_score)
        level = severity_from_score(score)

        breakdown = {
            "total_buildings": total,
            "damaged": total - counts.get("no-damage", 0),
            "building_damage_score": round(building_score, 4),
            "flood_score": round(flood_score, 4),
            "classes": classes,
        }
        for c in classes:
            breakdown[_snake(c)] = counts[c]
        return level, round(score, 2), breakdown

    @staticmethod
    def build_recommendations(level: str, breakdown: dict, flood_coverage: float) -> list[str]:
        recs: list[str] = []
        if level == "Severe":
            recs += [
                "Prioritise immediate emergency-response assessment of the affected area.",
                "Inspect potentially destroyed structures and mark them for structural engineers.",
                "Identify zones requiring evacuation assessment and isolate access routes.",
                "Deploy rescue and relief resources to the highest-impact clusters first.",
            ]
        elif level == "High":
            recs += [
                "Prioritise field verification of buildings classified as moderate-damage or destroyed.",
                "Identify areas requiring evacuation assessment before conditions deteriorate.",
                "Stage rescue, relief and temporary shelter capacity near the affected clusters.",
            ]
        elif level == "Moderate":
            recs += [
                "Inspect affected roads and infrastructure for washout and debris.",
                "Assess water intrusion and structural effects on buildings with moderate damage.",
                "Monitor the affected communities and track changes to water levels.",
            ]
        else:
            recs += [
                "Continue monitoring water levels and re-assess if conditions change.",
                "Inspect potentially affected infrastructure during routine patrol cycles.",
                "Maintain situation awareness and keep the assessment record up to date.",
            ]

        if flood_coverage >= 40:
            recs.append(
                "Floodwater coverage is extensive - verify that access routes to the "
                "affected clusters remain usable before dispatching teams.")
        if breakdown["total_buildings"] == 0:
            recs.append(
                "No buildings were detected in this scene; the assessment reflects "
                "floodwater extent only and should be verified at ground level.")
        if breakdown.get("destroyed", 0) == 0 and breakdown["total_buildings"] > 0:
            recs.append(
                "No buildings were classified as destroyed in this scene.")
        recs.append(
            "These are preliminary decision-support recommendations produced by an "
            "automated model and are not certified emergency instructions.")
        return recs

    # ------------------------------------------------------------ analysis
    def analyze(self, image_path: str | Path, output_dir: str | Path,
                progress=None) -> dict:
        """Run the full analysis pipeline on a single image."""
        image_path = Path(image_path)
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        def _p(pct: int, stage: str):
            if progress:
                progress(pct, stage)

        t_start = time.time()
        _p(5, "Loading image")
        # Validate the image *before* loading the models so that an unusable
        # upload fails fast with a clear message.
        try:
            rgb = imread_rgb(image_path)
        except Exception as exc:
            raise UnsupportedImageError(f"Could not decode image: {exc}") from exc
        if rgb.size == 0 or min(rgb.shape[:2]) < 32:
            raise UnsupportedImageError(
                "Image is too small to analyse (minimum 32x32 pixels).")
        h, w = rgb.shape[:2]

        self.load()

        _p(20, "Segmenting floodwater")
        mask, prob = self._segment(rgb)
        valid = self._valid_pixel_mask(rgb)
        valid_count = int(valid.sum())
        flood_pixels = int(((mask > 0) & valid).sum())
        flood_coverage = round(100.0 * flood_pixels / max(1, valid_count), 2)
        mean_water_prob = float(prob[valid].mean()) if valid_count else 0.0
        predicted_area = float((prob >= self.segmentation_threshold).mean())

        _p(45, "Detecting buildings")
        detections = self._detect(rgb)

        _p(65, "Classifying building damage")
        self._classify_damage(rgb, detections)

        # mark buildings that overlap the floodwater mask (flood exposure only -
        # it is NOT a damage label)
        for det in detections:
            x0, y0 = int(det["x_min"]), int(det["y_min"])
            x1, y1 = int(det["x_max"]), int(det["y_max"])
            patch = mask[y0:y1, x0:x1]
            det["flooded"] = bool(patch.size and (patch > 0).mean() > 0.15)
            det["flood_exposure"] = round(float((patch > 0).mean()) if patch.size else 0.0, 4)

        _p(78, "Computing damage statistics")
        level, score, breakdown = self.compute_severity(
            flood_coverage, detections, classes=self._damage_classes)

        # overall confidence: mean damage-classifier confidence (weighted by
        # detection confidence) combined with the segmentation confidence.
        if detections:
            det_conf = float(np.mean([d.get("detection_confidence", 0.0) for d in detections]))
            dmg_conf = float(np.mean([d.get("damage_confidence", d["confidence"])
                                       for d in detections]))
            overall_conf = round(0.45 * det_conf + 0.55 * dmg_conf, 4)
        else:
            det_conf = 0.0
            dmg_conf = 0.0
            overall_conf = round(float(np.clip(mean_water_prob, 0.0, 1.0)), 4)

        uncertainty_notes: list[str] = []
        if overall_conf < 0.45:
            uncertainty_notes.append(
                "Model confidence is low for this scene; the reported severity should "
                "be verified against ground truth before operational use.")
        if not detections:
            uncertainty_notes.append(
                "No buildings were detected, so the damage breakdown is empty and the "
                "severity is driven by floodwater extent only.")
        if flood_coverage < 0.5 and not detections:
            uncertainty_notes.append(
                "Neither floodwater nor buildings were detected - this image may not "
                "show a flood-affected scene.")
        if predicted_area > 0 and flood_pixels == 0:
            uncertainty_notes.append(
                "The segmentation model predicted water but it fell outside the "
                "valid-pixel region; coverage is reported as 0%.")

        recommendations = self.build_recommendations(level, breakdown, flood_coverage)

        _p(82, "Generating model explanations")
        explanations = self._explain(rgb, detections, output_dir)

        _p(85, "Rendering visualisations")
        seg_path = output_dir / "segmentation.png"
        mask_path = output_dir / "flood_mask.png"
        det_path = output_dir / "detection.png"
        ann_path = output_dir / "annotated.png"
        heat_path = output_dir / "damage_heatmap.png"

        # All rendering helpers use the OpenCV BGR convention.
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        save_image(mask_path, (mask * 255))
        save_image(seg_path, segmentation_overlay(bgr, mask))
        save_image(det_path, draw_detections(bgr, detections))
        save_image(ann_path, combined_annotated(bgr, mask, detections))
        save_image(heat_path, damage_heatmap(bgr, detections, level))

        elapsed = time.time() - t_start
        _p(100, "Complete")

        return {
            "image_size": {"width": w, "height": h},
            "flood": {
                "coverage_pct": flood_coverage,
                "flood_pixels": flood_pixels,
                "valid_pixels": valid_count,
                "mean_water_probability": round(mean_water_prob, 4),
                "predicted_area_pct": round(100.0 * predicted_area, 2),
                "mask_path": str(mask_path),
                "overlay_path": str(seg_path),
            },
            "buildings": detections,
            "statistics": breakdown,
            "severity": {"level": level, "score": score},
            "confidence": {
                "overall": overall_conf,
                "detection_mean": round(det_conf, 4),
                "damage_mean": round(dmg_conf, 4),
                "segmentation_mean_water_probability": round(mean_water_prob, 4),
            },
            "uncertainty_notes": uncertainty_notes,
            "explanations": explanations,
            "recommendations": recommendations,
            "artifacts": {
                "segmentation": str(seg_path),
                "mask": str(mask_path),
                "detection": str(det_path),
                "annotated": str(ann_path),
                "heatmap": str(heat_path),
            },
            "inference_seconds": round(elapsed, 2),
            "model_info": self.model_info(),
        }

    def _explain(self, rgb: np.ndarray, detections: list[dict],
                 output_dir: Path) -> list[dict]:
        """Grad-CAM explanations for the most severely damaged buildings."""
        if self._damage_model is None or not detections:
            return []
        try:
            from ai_models.explainability import save_grad_cam
        except Exception:  # pragma: no cover
            return []

        ranked = sorted(
            detections,
            key=lambda d: (DAMAGE_SEVERITY_WEIGHT.get(d.get("damage_category", "no-damage"), 0.0),
                           float(d.get("damage_confidence", d.get("confidence", 0.0)))),
            reverse=True,
        )
        out: list[dict] = []
        for det in ranked[:3]:
            dest = output_dir / f"gradcam_{det.get('index', 0)}_{det.get('damage_category', 'x')}.png"
            try:
                path = save_grad_cam(self._damage_model, rgb, det, dest)
            except Exception:  # pragma: no cover
                path = None
            if path is None:
                continue
            out.append({
                "detection_index": det.get("index"),
                "path": str(path),
                "damage_category": det.get("damage_category"),
                "confidence": round(float(det.get("confidence", 0.0)), 4),
            })
        return out

    # ------------------------------------------------------------ compare
    def compare(self, pre_path: str | Path, post_path: str | Path,
                output_dir: str | Path, progress=None) -> dict:
        """Before/after comparison of two aligned images.

        The user is responsible for supplying images of the *same* location and
        time period; the pipeline aligns them by resizing the post-disaster
        image to the pre-disaster image geometry and reports the measured
        pixel change.
        """
        self.load()
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        try:
            pre = imread_rgb(pre_path)
            post = imread_rgb(post_path)
        except Exception as exc:
            raise UnsupportedImageError(f"Could not decode image: {exc}") from exc

        if progress:
            progress(20, "Aligning images")
        h, w = pre.shape[:2]
        post_r = cv2.resize(post, (w, h), interpolation=cv2.INTER_LINEAR)

        if progress:
            progress(45, "Computing change map")
        pre_bgr = cv2.cvtColor(pre, cv2.COLOR_RGB2BGR)
        post_bgr = cv2.cvtColor(post_r, cv2.COLOR_RGB2BGR)
        chg = change_map(pre_bgr, post_bgr, threshold=28)

        if progress:
            progress(65, "Analysing post-disaster scene")
        post_result = self.analyze(post_path, output_dir / "post", progress=None)

        if progress:
            progress(85, "Detecting buildings in pre-disaster scene")
        pre_mask, pre_prob = self._segment(pre)
        pre_dets = self._detect(pre)

        # Pre-disaster flood coverage and damage summary, used for the
        # before/after deltas shown in the comparison analysis.
        pre_valid = self._valid_pixel_mask(pre)
        pre_valid_count = int(pre_valid.sum())
        pre_flood_pixels = int(((pre_mask > 0) & pre_valid).sum())
        pre_coverage = round(100.0 * pre_flood_pixels / max(1, pre_valid_count), 2)
        self._classify_damage(pre, pre_dets)
        pre_level, pre_score, pre_breakdown = self.compute_severity(
            pre_coverage, pre_dets, classes=self._damage_classes)

        # 'newly flooded' area = water present in the post scene but not in
        # the pre scene (both masks are produced by the same trained model).
        post_mask, _ = self._segment(post_r)
        newly_flooded = ((post_mask > 0) & (pre_mask == 0)).astype(np.uint8)
        new_area = float(newly_flooded.mean()) * 100.0

        chg_path = output_dir / "change_map.png"
        save_image(chg_path, cv2.cvtColor(chg, cv2.COLOR_GRAY2BGR))
        new_flood_path = output_dir / "newly_flooded.png"
        save_image(new_flood_path, newly_flooded * 255)

        overlay = cv2.cvtColor(chg, cv2.COLOR_GRAY2BGR)
        overlay[chg > 0] = (60, 60, 235)
        save_image(output_dir / "change_overlay.png",
                   cv2.addWeighted(overlay, 0.5, post_bgr, 0.5, 0))

        if progress:
            progress(100, "Complete")

        return {
            "pre_image_size": {"width": w, "height": h},
            "post": post_result,
            "pre": {
                "flood": {"coverage_pct": pre_coverage},
                "statistics": pre_breakdown,
                "severity": {"level": pre_level, "score": pre_score},
                "buildings": pre_dets,
            },
            "pre_buildings": len(pre_dets),
            "post_buildings": len(post_result["buildings"]),
            "building_count_change": len(post_result["buildings"]) - len(pre_dets),
            "pre_flood_coverage_pct": pre_coverage,
            "changed_pixel_pct": round(float((chg > 0).mean()) * 100.0, 2),
            "newly_flooded_area_pct": round(new_area, 2),
            "artifacts": {
                "change_map": str(chg_path),
                "change_overlay": str(output_dir / "change_overlay.png"),
                "newly_flooded": str(new_flood_path),
                "post_annotated": post_result["artifacts"]["annotated"],
                "post_segmentation": post_result["artifacts"]["segmentation"],
            },
            "note": ("Pre- and post-disaster images must depict the same location and "
                     "period for the change statistics to be meaningful. The system "
                     "aligns them by resizing; no registration was performed."),
        }

    @staticmethod
    def _mask_stats(mask: np.ndarray) -> dict:
        return {"coverage_pct": round(float((mask > 0).mean()) * 100.0, 2)}


# --------------------------------------------------------------------------
_PIPELINE: DamageAnalysisPipeline | None = None
_PIPELINE_LOCK = threading.Lock()


def get_pipeline(**kwargs) -> DamageAnalysisPipeline:
    """Return the process-wide singleton pipeline."""
    global _PIPELINE
    with _PIPELINE_LOCK:
        if _PIPELINE is None:
            _PIPELINE = DamageAnalysisPipeline(**kwargs)
        return _PIPELINE
