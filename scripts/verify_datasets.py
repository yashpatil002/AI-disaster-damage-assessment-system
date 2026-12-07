"""Verify the datasets that are actually present on disk and write a manifest.

This script does *not* download anything - it inspects ``data/raw`` and records
the real file counts, so that the documentation always reflects what was
genuinely downloaded rather than what was intended.
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW = PROJECT_ROOT / "data" / "raw"
MANIFEST = RAW / "download_manifest.json"


def _dir_size(path: Path) -> int:
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def verify_sen1floods11() -> dict:
    root = RAW / "sen1floods11" / "v1.1"
    s2 = root / "data/flood_events/HandLabeled/S2Hand"
    lh = root / "data/flood_events/HandLabeled/LabelHand"
    splits = root / "splits/flood_handlabeled"

    s2_files = sorted(s2.glob("*_S2Hand.tif")) if s2.exists() else []
    lh_files = sorted(lh.glob("*_LabelHand.tif")) if lh.exists() else []
    s2_ids = {p.name.replace("_S2Hand.tif", "") for p in s2_files}
    lh_ids = {p.name.replace("_LabelHand.tif", "") for p in lh_files}
    paired = sorted(s2_ids & lh_ids)

    split_counts = {}
    for f in sorted(splits.glob("*.txt")) if splits.exists() else []:
        split_counts[f.stem] = len([x for x in f.read_text(encoding="utf-8").split() if x])

    return {
        "dataset": "Sen1Floods11",
        "origin": "https://github.com/cloudtostreet/Sen1Floods11",
        "mirror": "https://huggingface.co/datasets/KozaMateusz/sen1floods11",
        "sentinel2_chips": len(s2_files),
        "hand_labelled_masks": len(lh_files),
        "paired_chips": len(paired),
        "unpaired_chips": len(s2_ids ^ lh_ids),
        "official_split_sizes": split_counts,
        "metadata_geojson": (root / "Sen1Floods11_Metadata.geojson").exists(),
        "size_bytes": _dir_size(root) if root.exists() else 0,
        "local_path": str(root),
    }


def verify_xbd() -> dict:
    root = RAW / "xbd"
    if not root.exists():
        return {"dataset": "xBD (xView2)", "present": False}

    post = [p for p in root.rglob("*_post_disaster.png") if ".cache" not in p.parts]
    pre = [p for p in root.rglob("*_pre_disaster.png") if ".cache" not in p.parts]
    labels = [p for p in root.rglob("*.json") if ".cache" not in p.parts]

    events = Counter()
    for p in post:
        events[p.name.replace("_post_disaster.png", "").rsplit("_", 1)[0]] += 1

    # damage subtype distribution across the label files
    subtypes = Counter()
    labelled_buildings = 0
    for lp in labels:
        try:
            meta = json.loads(lp.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            continue
        for feat in meta.get("features", {}).get("xy", []):
            props = feat.get("properties", {})
            if props.get("feature_type") == "building":
                labelled_buildings += 1
                subtypes[props.get("subtype", "unknown")] += 1

    return {
        "dataset": "xBD (xView2 Building Damage Assessment)",
        "origin": "https://xview2.org/",
        "mirror": "https://huggingface.co/datasets/aryananand/xBD",
        "post_disaster_images": len(post),
        "pre_disaster_images": len(pre),
        "label_files": len(labels),
        "events": dict(events),
        "labelled_buildings": labelled_buildings,
        "damage_subtype_counts": dict(subtypes),
        "size_bytes": _dir_size(root),
        "local_path": str(root),
    }


def verify_floodnet() -> dict:
    root = RAW / "floodnet"
    if not root.exists():
        return {"dataset": "FloodNet", "present": False}
    images = [p for p in root.rglob("*.jpg")]
    masks = [p for p in root.rglob("*_lab.png")]
    csv = list(root.rglob("class_mapping.csv"))
    return {
        "dataset": "FloodNet",
        "origin": "https://github.com/BinaLab/FloodNet-Challenge-EARTHVISION2021",
        "mirror": "https://huggingface.co/datasets/torchgeo/floodnet",
        "images": len(images),
        "semantic_masks": len(masks),
        "image_mask_pairs": len({p.stem for p in images}
                                & {p.stem.replace("_lab", "") for p in masks}),
        "class_mapping_csv": bool(csv),
        "size_bytes": _dir_size(root),
        "local_path": str(root),
    }


def verify_prepared() -> dict:
    data = PROJECT_ROOT / "data"
    out: dict = {}
    for split in ("train", "validation", "test"):
        d = data / split / "flood"
        if d.exists():
            out[f"flood_tiles_{split}"] = len(list(d.glob("*.jpg")))
    crops = data / "annotations" / "building_crops"
    if crops.exists():
        out["building_crops"] = {
            d.name: len(list(d.glob("*.jpg"))) for d in sorted(crops.iterdir()) if d.is_dir()}
    yolo = data / "annotations" / "xbd_yolo"
    if yolo.exists():
        out["yolo_dataset"] = {
            split: len(list((yolo / split / "images").glob("*.png")))
            for split in ("train", "validation", "test")
            if (yolo / split / "images").exists()}
    return out


def main() -> int:
    manifest = {
        "generated_by": "scripts/verify_datasets.py",
        "sen1floods11": verify_sen1floods11(),
        "xbd": verify_xbd(),
        "floodnet": verify_floodnet(),
        "prepared": verify_prepared(),
    }
    if MANIFEST.exists():
        try:
            previous = json.loads(MANIFEST.read_text(encoding="utf-8"))
            for key in ("download_commands",):
                if key in previous:
                    manifest[key] = previous[key]
        except json.JSONDecodeError:
            pass

    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
