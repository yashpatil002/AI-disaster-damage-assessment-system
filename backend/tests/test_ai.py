"""Tests for the AI model layer.

These tests exercise the *real* trained models when their weights are present
and are skipped otherwise.  No prediction is ever asserted from a hard coded
value - every assertion is made against values produced by an actual forward
pass.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ai_models.errors import ModelUnavailableError, UnsupportedImageError  # noqa: E402
from ai_models.inference import DamageAnalysisPipeline, severity_from_score  # noqa: E402

FLOOD_WEIGHTS = PROJECT_ROOT / "ai_models" / "flood_segmentation" / "weights" / "flood_unet.pt"
DET_WEIGHTS = PROJECT_ROOT / "ai_models" / "building_detection" / "weights" / "building_yolov8n.pt"
DAMAGE_WEIGHTS = PROJECT_ROOT / "ai_models" / "damage_classification" / "weights" / "damage_resnet18.pt"

WEIGHTS_PRESENT = FLOOD_WEIGHTS.exists() and DET_WEIGHTS.exists() and DAMAGE_WEIGHTS.exists()

needs_weights = pytest.mark.skipif(
    not WEIGHTS_PRESENT,
    reason="trained model weights are not available - run scripts/train_models.py first")

RAW_SEN1 = PROJECT_ROOT / "data" / "raw" / "sen1floods11" / "v1.1" / "data" / "flood_events" / "HandLabeled" / "S2Hand"
RAW_XBD = PROJECT_ROOT / "data" / "raw" / "xbd"


def _real_image() -> Path:
    """A genuine dataset image (not a synthetic stand-in)."""
    if RAW_SEN1.exists():
        files = sorted(RAW_SEN1.glob("*_S2Hand.tif"))
        if files:
            return files[0]
    if RAW_XBD.exists():
        files = sorted(RAW_XBD.rglob("*_post_disaster.png"))
        if files:
            return files[0]
    pytest.skip("no real dataset image available on disk")


# ------------------------------------------------------------------ rules
def test_severity_bands_are_monotonic():
    assert severity_from_score(0) == "Low"
    assert severity_from_score(11.9) == "Low"
    assert severity_from_score(12.0) == "Moderate"
    assert severity_from_score(31.9) == "Moderate"
    assert severity_from_score(32.0) == "High"
    assert severity_from_score(59.9) == "High"
    assert severity_from_score(60.0) == "Severe"
    assert severity_from_score(100.0) == "Severe"


def test_severity_uses_damage_distribution_not_flood_proximity():
    """A building surrounded by water must NOT be labelled destroyed."""
    detections = [
        {"damage_category": "no-damage", "area_pixels": 100},
        {"damage_category": "no-damage", "area_pixels": 100},
    ]
    level, score, breakdown = DamageAnalysisPipeline.compute_severity(80.0, detections)
    assert breakdown["destroyed"] == 0
    assert breakdown["damaged"] == 0
    # The flood term saturates at 50 % coverage, so 80 % coverage gives the
    # maximum flood score of 1.0 -> 100 * 0.35 * 1.0 = 35.0
    assert score == pytest.approx(35.0, abs=0.01)
    assert level == "High"


def test_severity_reacts_to_damage_labels():
    detections = [{"damage_category": "destroyed", "area_pixels": 100}] * 4
    level, score, breakdown = DamageAnalysisPipeline.compute_severity(0.0, detections)
    assert breakdown["destroyed"] == 4
    assert breakdown["damaged"] == 4
    assert score == pytest.approx(65.0, abs=0.01)
    assert level == "Severe"


def test_recommendations_are_severity_aware():
    stats = {"total_buildings": 1, "destroyed": 0}
    low = DamageAnalysisPipeline.build_recommendations("Low", stats, 1.0)
    high = DamageAnalysisPipeline.build_recommendations("High", stats, 1.0)
    assert any("monitor" in r.lower() for r in low)
    assert any("evacuation" in r.lower() or "dispatch" in r.lower() or "prioritis" in r.lower()
               for r in high)
    assert any("preliminary decision-support" in r.lower() for r in high)
    assert any("no buildings were classified as destroyed" in r.lower() for r in high)


# ------------------------------------------------------------------ loading
def test_pipeline_reports_missing_weights(tmp_path):
    pipeline = DamageAnalysisPipeline(
        flood_weights=tmp_path / "missing.pt",
        detection_weights=tmp_path / "missing.pt",
        damage_weights=tmp_path / "missing.pt",
    )
    status = pipeline.models_available()
    assert status == {"flood_segmentation": False, "building_detection": False,
                      "damage_classification": False}
    with pytest.raises(ModelUnavailableError):
        pipeline.load()


@needs_weights
def test_pipeline_loads_all_three_models():
    pipeline = DamageAnalysisPipeline()
    pipeline.load()
    assert pipeline.models_available() == {"flood_segmentation": True,
                                           "building_detection": True,
                                           "damage_classification": True}
    from ai_models.damage_classification.model import DAMAGE_CLASSES

    info = pipeline.model_info()
    assert info["flood_segmentation"]["name"]
    assert info["damage_classification"]["classes"] == DAMAGE_CLASSES
    assert DAMAGE_CLASSES == ["no-damage", "moderate-damage", "destroyed"]


@needs_weights
def test_model_info_contains_measured_evaluation_metrics():
    pipeline = DamageAnalysisPipeline()
    info = pipeline.model_info()
    seg_eval = info["flood_segmentation"].get("evaluation")
    assert seg_eval is not None, "segmentation metrics.json missing"
    assert "iou" in seg_eval["test_metrics"]
    assert "dice" in seg_eval["test_metrics"]
    assert 0.0 <= seg_eval["test_metrics"]["iou"] <= 1.0


# ------------------------------------------------------------------ inference
@needs_weights
def test_full_analysis_on_real_dataset_image(tmp_path):
    image = _real_image()
    pipeline = DamageAnalysisPipeline()
    result = pipeline.analyze(image, tmp_path / "out")

    # flood segmentation
    assert 0.0 <= result["flood"]["coverage_pct"] <= 100.0
    assert result["flood"]["valid_pixels"] > 0
    assert result["flood"]["flood_pixels"] <= result["flood"]["valid_pixels"]
    assert Path(result["artifacts"]["mask"]).exists()
    assert Path(result["artifacts"]["segmentation"]).exists()

    # detection + classification
    assert isinstance(result["buildings"], list)
    for det in result["buildings"]:
        assert det["damage_category"] in ("no-damage", "moderate-damage", "destroyed")
        assert 0.0 <= det["confidence"] <= 1.0
        assert det["x_max"] > det["x_min"]
        assert det["y_max"] > det["y_min"]

    # statistics are consistent with the detections
    stats = result["statistics"]
    assert stats["total_buildings"] == len(result["buildings"])
    assert stats["damaged"] == stats["moderate_damage"] + stats["destroyed"]
    assert stats["no_damage"] + stats["damaged"] == stats["total_buildings"]
    assert stats["classes"] == ["no-damage", "moderate-damage", "destroyed"]

    # severity + confidence
    assert result["severity"]["level"] in ("Low", "Moderate", "High", "Severe")
    assert 0.0 <= result["confidence"]["overall"] <= 1.0
    assert result["inference_seconds"] > 0

    # artefacts
    for key in ("segmentation", "mask", "detection", "annotated", "heatmap"):
        assert Path(result["artifacts"][key]).exists()
        assert Path(result["artifacts"][key]).stat().st_size > 0

    # recommendations
    assert len(result["recommendations"]) > 0


@needs_weights
def test_predictions_are_not_hardcoded(tmp_path):
    """Two different real images must not produce identical outputs."""
    if not RAW_XBD.exists():
        pytest.skip("xBD imagery not available")
    files = sorted(RAW_XBD.rglob("*_post_disaster.png"))[:2]
    if len(files) < 2:
        pytest.skip("not enough real images")

    pipeline = DamageAnalysisPipeline()
    r1 = pipeline.analyze(files[0], tmp_path / "a")
    r2 = pipeline.analyze(files[1], tmp_path / "b")

    signature = lambda r: (  # noqa: E731
        round(r["flood"]["coverage_pct"], 3),
        r["statistics"]["total_buildings"],
        tuple(sorted(d["damage_category"] for d in r["buildings"])),
    )
    assert signature(r1) != signature(r2), "identical outputs for different images"


def test_severity_uses_the_moderate_damage_weight():
    """The merged class contributes the documented 0.45 weight."""
    detections = [{"damage_category": "moderate-damage", "area_pixels": 100}]
    level, score, breakdown = DamageAnalysisPipeline.compute_severity(0.0, detections)
    assert breakdown["moderate_damage"] == 1
    assert breakdown["damaged"] == 1
    assert score == pytest.approx(100 * 0.65 * 0.45, abs=0.01)
    assert level == "Moderate"


def test_unknown_damage_subtypes_are_mapped_onto_the_deployed_classes():
    """An old four-class checkpoint still produces a valid breakdown."""
    detections = [
        {"damage_category": "minor-damage"},
        {"damage_category": "major-damage"},
    ]
    level, score, breakdown = DamageAnalysisPipeline.compute_severity(
        0.0, detections, classes=["no-damage", "minor-damage", "major-damage", "destroyed"])
    assert breakdown["minor_damage"] == 1
    assert breakdown["major_damage"] == 1
    assert level in ("Low", "Moderate", "High", "Severe")


@needs_weights
def test_repeated_inference_is_deterministic(tmp_path):
    image = _real_image()
    pipeline = DamageAnalysisPipeline()
    r1 = pipeline.analyze(image, tmp_path / "a")
    r2 = pipeline.analyze(image, tmp_path / "b")
    assert r1["flood"]["coverage_pct"] == r2["flood"]["coverage_pct"]
    assert r1["statistics"]["total_buildings"] == r2["statistics"]["total_buildings"]
    assert r1["severity"]["level"] == r2["severity"]["level"]


def test_unsupported_image_raises(tmp_path):
    from PIL import Image

    pipeline = DamageAnalysisPipeline()
    tiny = tmp_path / "tiny.png"
    Image.new("RGB", (10, 10)).save(tiny)
    with pytest.raises(UnsupportedImageError):
        pipeline.analyze(tiny, tmp_path / "out")


def test_missing_image_file_raises(tmp_path):
    pipeline = DamageAnalysisPipeline()
    with pytest.raises(UnsupportedImageError):
        pipeline.analyze(tmp_path / "does_not_exist.png", tmp_path / "out")


@needs_weights
def test_before_after_comparison_on_real_pair(tmp_path):
    if not RAW_XBD.exists():
        pytest.skip("xBD imagery not available")
    pre = sorted(RAW_XBD.rglob("*_pre_disaster.png"))
    post = sorted(RAW_XBD.rglob("*_post_disaster.png"))
    if not pre or not post:
        pytest.skip("no pre/post pair available")

    pipeline = DamageAnalysisPipeline()
    result = pipeline.compare(pre[0], post[0], tmp_path / "cmp")
    assert 0.0 <= result["changed_pixel_pct"] <= 100.0
    assert 0.0 <= result["newly_flooded_area_pct"] <= 100.0
    assert result["post"]["severity"]["level"] in ("Low", "Moderate", "High", "Severe")
    for key in ("change_map", "change_overlay", "newly_flooded", "post_annotated"):
        assert Path(result["artifacts"][key]).exists()
