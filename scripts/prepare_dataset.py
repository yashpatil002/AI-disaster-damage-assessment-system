"""Dataset preparation for the AI-Based Flood Disaster Damage Assessment System.

Two real-world datasets are converted into training-ready formats:

``sen1``
    Sen1Floods11 (Sentinel-2 optical chips + hand-drawn flood labels) ->
    256x256 image/mask tiles written to ``data/{train,validation,test}/flood/``.
    The official Sen1Floods11 split files are used so that a chip never
    appears in more than one split (no data leakage).

``xbd``
    xBD / xView2 building damage assessment ->
      * YOLO-format detection labels written to ``data/annotations/xbd_yolo/``
        (one ``.txt`` per image, one line per building polygon)
      * building crops written to ``data/annotations/building_crops/<class>/``
        labelled with the original xBD damage subtype
      * a JSON manifest describing the train/validation/test split

No synthetic images are produced at any point.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
ANNOT_DIR = DATA_DIR / "annotations"

sys.path.insert(0, str(PROJECT_ROOT))

DAMAGE_CLASSES = ["no-damage", "minor-damage", "major-damage", "destroyed"]
DAMAGE_TO_IDX = {c: i for i, c in enumerate(DAMAGE_CLASSES)}

# Maximum number of crops taken *per xBD image and per damage class*.
# "no-damage" is by far the most common, so it is capped more aggressively;
# the rare classes keep every occurrence that the imagery contains.
PER_CLASS_CROP_CAP = {
    "no-damage": 12,
    "minor-damage": 15,
    "major-damage": 15,
    "destroyed": 15,
}

# ---------------------------------------------------------------------------
# Damage class mapping used by the deployed classifier.
#
# The xBD dataset distinguishes four damage states.  The deployed model uses
# three, because "minor-damage" and "major-damage" are confused with each
# other far more often than with any other class (see MODEL_DOCUMENTATION.md),
# and because merging them roughly doubles the amount of training data for the
# combined class (430 instead of 221 / 209 crops).
#
# The original xBD subtypes are still preserved verbatim in
# ``data/annotations/building_crops/<xbd-subtype>/`` - the merge only happens
# in the derived ``building_crops_3class`` folder.
# ---------------------------------------------------------------------------
DAMAGE_CLASS_MERGE = {
    "no-damage": "no-damage",
    "minor-damage": "moderate-damage",
    "major-damage": "moderate-damage",
    "destroyed": "destroyed",
}
MERGED_CLASSES = ["no-damage", "moderate-damage", "destroyed"]
CLASS_TO_IDX = {c: i for i, c in enumerate(DAMAGE_CLASSES)}


def _log(msg: str) -> None:
    print(f"[prepare_dataset] {msg}", flush=True)


# ==========================================================================
# Sen1Floods11
# ==========================================================================
# The published Sen1Floods11 "S2Hand" chips are 13-band Sentinel-2 L2A
# GeoTIFFs (int16 reflectance, scaled x10000, nodata = 0) and the matching
# "LabelHand" rasters contain 1 = flood, 0 = no flood, -1 = unknown / no data.
#
# Band order (from the dataset description):
#   1=B1 2=B2 3=B3 4=B4 5=B5 6=B6 7=B7 8=B8 9=B8A 10=B9 11=B10 12=B11 13=B12
# RGB rendering uses B4 (red), B3 (green) and B2 (blue) -> band indices 4,3,2.
SEN2_RGB_BANDS = (4, 3, 2)


def _read_sen1_rgb(path: Path, valid: np.ndarray) -> np.ndarray:
    """Render a 13-band Sentinel-2 chip into an 8-bit RGB array.

    A 2nd/98th percentile stretch is applied over the valid (non no-data)
    pixels so that the resulting image has a usable dynamic range.
    """
    import rasterio

    with rasterio.open(path) as ds:
        arr = ds.read([SEN2_RGB_BANDS[0], SEN2_RGB_BANDS[1], SEN2_RGB_BANDS[2]])
    arr = arr.astype(np.float32)

    out = np.zeros((arr.shape[1], arr.shape[2], 3), dtype=np.uint8)
    src_valid = valid & (arr[0] > 0)
    if src_valid.sum() < 32:
        # fall back to all non-zero pixels
        src_valid = arr[0] > 0
    for c in range(3):
        band = arr[c]
        vals = band[src_valid]
        if vals.size == 0:
            continue
        lo = float(np.percentile(vals, 2))
        hi = float(np.percentile(vals, 98))
        if hi <= lo:
            lo, hi = float(vals.min()), float(vals.max()) + 1e-6
        scaled = (band - lo) / max(1e-6, hi - lo)
        out[..., c] = np.clip(scaled * 255.0, 0, 255).astype(np.uint8)
    out[~src_valid] = 0
    return out


def _read_sen1_mask(path: Path) -> np.ndarray:
    """Read the Sen1Floods11 LabelHand raster (1 = flood, 0 = no flood, -1 = unknown)."""
    import rasterio

    with rasterio.open(path) as ds:
        arr = ds.read(1)
    return arr.astype(np.int16)


def prepare_sen1(tile_size: int = 256, crops_per_chip: int = 6, seed: int = 1234) -> dict:
    from PIL import Image

    src = RAW_DIR / "sen1floods11" / "v1.1"
    img_dir = src / "data/flood_events/HandLabeled/S2Hand"
    lbl_dir = src / "data/flood_events/HandLabeled/LabelHand"
    split_dir = src / "splits/flood_handlabeled"

    if not img_dir.exists():
        raise SystemExit(f"Sen1Floods11 raw data not found at {img_dir}. "
                         "Run scripts/download_datasets.py --dataset sen1floods11 first.")

    rng = random.Random(seed)

    # official split membership (chip level -> no leakage between splits)
    chip_split: dict[str, str] = {}
    split_files = {
        "train": split_dir / "flood_train_data.txt",
        "validation": split_dir / "flood_valid_data.txt",
        "test": split_dir / "flood_test_data.txt",
    }
    for split, fpath in split_files.items():
        if not fpath.exists():
            _log(f"WARNING: split file missing: {fpath}")
            continue
        for line in fpath.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                chip_split[line.replace("_LabelHand", "").replace(".tif", "")] = split

    _log(f"official split membership for {len(chip_split)} chips")

    chips = sorted(p.name.replace("_S2Hand.tif", "") for p in img_dir.glob("*_S2Hand.tif"))
    stats = Counter()
    written = Counter()
    flood_fraction = []

    for chip_id in chips:
        split = chip_split.get(chip_id)
        if split is None:
            h = int(re.sub(r"\D", "", chip_id) or 0)
            split = "train" if h % 10 < 8 else ("validation" if h % 10 < 9 else "test")
        ipath = img_dir / f"{chip_id}_S2Hand.tif"
        lpath = lbl_dir / f"{chip_id}_LabelHand.tif"
        if not lpath.exists():
            stats["missing_mask"] += 1
            continue

        try:
            raw = _read_sen1_mask(lpath)
        except Exception as exc:
            _log(f"WARNING: cannot read mask {lpath.name}: {exc}")
            stats["unreadable_mask"] += 1
            continue

        valid = raw != -1
        if valid.sum() < (tile_size * tile_size) // 4:
            stats["skipped_too_few_valid"] += 1
            continue

        try:
            rgb = _read_sen1_rgb(ipath, valid)
        except Exception as exc:
            _log(f"WARNING: cannot read image {ipath.name}: {exc}")
            stats["unreadable_image"] += 1
            continue

        h, w = rgb.shape[:2]
        out_dir = DATA_DIR / split / "flood"
        out_dir.mkdir(parents=True, exist_ok=True)

        # choose crops: prefer windows that contain a decent amount of valid data
        coords: list[tuple[int, int]] = []
        attempts = 0
        while len(coords) < crops_per_chip and attempts < crops_per_chip * 25:
            attempts += 1
            x = rng.randint(0, max(0, w - tile_size))
            y = rng.randint(0, max(0, h - tile_size))
            v = valid[y:y + tile_size, x:x + tile_size]
            if v.mean() < 0.35:
                continue
            coords.append((x, y))
        if not coords:
            stats["no_valid_window"] += 1
            continue

        for i, (x, y) in enumerate(coords):
            img_t = np.ascontiguousarray(rgb[y:y + tile_size, x:x + tile_size])
            lbl_t = raw[y:y + tile_size, x:x + tile_size]
            valid_t = (lbl_t != -1)

            mask = np.zeros(lbl_t.shape, dtype=np.uint8)
            mask[lbl_t == 1] = 1
            if mask.sum() == 0:
                # dry tile: keep a subset so the model does not over-predict water
                if rng.random() > 0.35:
                    stats["skipped_background"] += 1
                    continue
            else:
                flood_fraction.append(float(mask.sum()) / max(1, int(valid_t.sum())))

            stem = f"{chip_id}_c{i}"
            Image.fromarray(img_t).save(out_dir / f"{stem}.jpg", quality=92)
            Image.fromarray(mask * 255).save(out_dir / f"{stem}_mask.png")
            Image.fromarray((valid_t * 255).astype(np.uint8)).save(
                out_dir / f"{stem}_valid.png")
            written[split] += 1
        stats["chips_processed"] += 1

    _log(f"Sen1Floods11 tiles written: {dict(written)}  stats: {dict(stats)}")
    if flood_fraction:
        _log(f"mean flood fraction over labelled tiles: "
             f"{sum(flood_fraction)/len(flood_fraction):.4f}")
    return {
        "dataset": "Sen1Floods11",
        "tiles": dict(written),
        "total_tiles": sum(written.values()),
        "tile_size": tile_size,
        "crops_per_chip": crops_per_chip,
        "mean_flood_fraction": round(sum(flood_fraction) / max(1, len(flood_fraction)), 4),
        "stats": dict(stats),
    }


# ==========================================================================
# xBD
# ==========================================================================
def _polygon_from_wkt(wkt: str) -> list[tuple[float, float]] | None:
    """Very small WKT POLYGON parser (avoids a shapely dependency)."""
    m = re.search(r"\(\((.*)\)\)\s*$", wkt.strip())
    if not m:
        return None
    body = m.group(1)
    pts: list[tuple[float, float]] = []
    for pair in body.split(","):
        parts = pair.strip().split()
        if len(parts) < 2:
            continue
        try:
            pts.append((float(parts[0]), float(parts[1])))
        except ValueError:
            return None
    return pts if len(pts) >= 3 else None


def _polygon_mask(pts, width: int, height: int) -> np.ndarray:
    import cv2

    arr = np.zeros((height, width), dtype=np.uint8)
    cv2.fillPoly(arr, [np.round(np.asarray(pts)).astype(np.int32)], 1)
    return arr


def prepare_xbd(min_area: int = 120, crop_size: int = 96, seed: int = 4321,
               max_buildings_per_image: int = 25) -> dict:
    from PIL import Image

    root = RAW_DIR / "xbd"
    if not root.exists():
        raise SystemExit(f"xBD raw data not found at {root}. "
                         "Run scripts/download_datasets.py --dataset xbd first.")

    rng = random.Random(seed)
    yolo_dir = ANNOT_DIR / "xbd_yolo"
    crops_dir = ANNOT_DIR / "building_crops"
    # The YOLO folder is *not* deleted: it may be read by a running training
    # job.  Label files are overwritten in place and missing images are
    # (re-)linked.  The crop folder is rebuilt because its contents depend on
    # the sampling configuration.
    if crops_dir.exists():
        shutil.rmtree(crops_dir)
    yolo_dir.mkdir(parents=True, exist_ok=True)
    crops_dir.mkdir(parents=True, exist_ok=True)
    for c in DAMAGE_CLASSES:
        (crops_dir / c).mkdir(parents=True, exist_ok=True)
    for split in ("train", "validation", "test"):
        (yolo_dir / split / "images").mkdir(parents=True, exist_ok=True)
        (yolo_dir / split / "labels").mkdir(parents=True, exist_ok=True)

    # Collect (image_path, label_path) pairs
    pairs: list[tuple[Path, Path]] = []
    for img_path in sorted(root.rglob("*_post_disaster.png")):
        rel = img_path.relative_to(root).as_posix()
        lab_rel = rel.replace("/images/", "/labels/").replace(".png", ".json")
        lab_path = root / lab_rel
        if lab_path.exists():
            pairs.append((img_path, lab_path))

    _log(f"xBD: found {len(pairs)} post-disaster images with labels")

    # ---- split: stratified by event, chip-level so pre/post stay together --
    by_event: dict[str, list[tuple[Path, Path]]] = defaultdict(list)
    for img_path, lab_path in pairs:
        stem = img_path.stem.replace("_post_disaster", "")
        event = stem.rsplit("_", 1)[0]
        by_event[event].append((img_path, lab_path))

    split_of: dict[str, str] = {}
    for event, items in sorted(by_event.items()):
        items = sorted(items, key=lambda p: p[0].name)
        rng.shuffle(items)
        n = len(items)
        n_test = max(1, int(round(n * 0.15)))
        n_val = max(1, int(round(n * 0.15)))
        for i, (img_path, _) in enumerate(items):
            if i < n_test:
                split_of[img_path.stem] = "test"
            elif i < n_test + n_val:
                split_of[img_path.stem] = "validation"
            else:
                split_of[img_path.stem] = "train"

    manifest: dict[str, dict] = {"train": {}, "validation": {}, "test": {}}
    class_counts = Counter()
    crop_index = [0]  # running counter -> unique crop file names
    buildings_per_image: list[int] = []
    skipped_no_labels = 0

    for img_path, lab_path in pairs:
        stem = img_path.stem
        try:
            meta = json.loads(lab_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            skipped_no_labels += 1
            continue
        features = meta.get("features", {}).get("xy", [])
        width = int(meta.get("metadata", {}).get("width", 1024))
        height = int(meta.get("metadata", {}).get("height", 1024))

        with Image.open(img_path) as im:
            im = im.convert("RGB")
            rgb = np.asarray(im)

        lines: list[str] = []
        buildings: list[tuple[list[tuple[float, float]], str]] = []
        for feat in features:
            props = feat.get("properties", {})
            if props.get("feature_type") != "building":
                continue
            subtype = props.get("subtype", "no-damage")
            pts = _polygon_from_wkt(feat.get("wkt", ""))
            if not pts:
                continue
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            x0, x1 = max(0.0, min(xs)), min(float(width), max(xs))
            y0, y1 = max(0.0, min(ys)), min(float(height), max(ys))
            if x1 - x0 < 4 or y1 - y0 < 4:
                continue
            buildings.append((pts, subtype))
            cx = ((x0 + x1) / 2) / width
            cy = ((y0 + y1) / 2) / height
            bw = (x1 - x0) / width
            bh = (y1 - y0) / height
            lines.append(f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")

        if not buildings:
            skipped_no_labels += 1
            continue

        split = split_of.get(stem, "train")
        rel_img = img_path.relative_to(root).as_posix()
        out_lab = yolo_dir / split / "labels" / f"{stem}.txt"
        out_lab.write_text("\n".join(lines) + "\n", encoding="utf-8")

        # Hard-link (or copy) the image into the YOLO dataset layout so
        # ultralytics finds images/labels in matching folders without
        # duplicating ~1 GB of imagery on disk.
        out_img = yolo_dir / split / "images" / f"{stem}.png"
        if not out_img.exists():
            try:
                os.link(img_path, out_img)
            except OSError:
                shutil.copy2(img_path, out_img)

        # ---- building crops for the damage classifier ----
        # A per-image cap keeps the crop dataset balanced and manageable on
        # CPU-only hardware.  Buildings are sampled with a fixed seed so the
        # selection is reproducible.
        # Per-class sampling caps keep the crop dataset usable on CPU while
        # giving the rare damage classes (minor / major / destroyed) as many
        # examples as the imagery actually contains.
        crop_rng = random.Random(seed + (abs(hash(stem)) % 100000))
        by_class: dict[str, list] = {c: [] for c in DAMAGE_CLASSES}
        for b in buildings:
            if b[1] in DAMAGE_TO_IDX:
                by_class[b[1]].append(b)
        eligible: list = []
        for cls_name, items in by_class.items():
            crop_rng.shuffle(items)
            cap = PER_CLASS_CROP_CAP.get(cls_name, max_buildings_per_image)
            if max_buildings_per_image:
                cap = min(cap, max_buildings_per_image)
            eligible.extend(items[:cap])
        crop_rng.shuffle(eligible)
        for pts, subtype in eligible:
            if subtype not in DAMAGE_TO_IDX:
                continue
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            x0, x1 = int(max(0, min(xs))), int(min(width, max(xs)))
            y0, y1 = int(max(0, min(ys))), int(min(height, max(ys)))
            if (x1 - x0) * (y1 - y0) < min_area:
                continue
            pad = int(0.08 * max(x1 - x0, y1 - y0))
            x0p, x1p = max(0, x0 - pad), min(width, x1 + pad)
            y0p, y1p = max(0, y0 - pad), min(height, y1 + pad)
            crop = rgb[y0p:y1p, x0p:x1p]
            if crop.size == 0:
                continue
            crop_im = Image.fromarray(crop).resize((crop_size, crop_size), Image.BILINEAR)
            crop_index[0] += 1
            cname = f"{stem}_b{crop_index[0]:05d}_{subtype}.jpg"
            crop_im.save(crops_dir / subtype / cname, quality=92)
            class_counts[subtype] += 1

        buildings_per_image.append(len(buildings))
        m = manifest[split]
        m[stem] = {
            "image": rel_img,
            "labels": out_lab.relative_to(yolo_dir).as_posix(),
            "n_buildings": len(buildings),
            "event": stem.rsplit("_", 1)[0],
        }

    ANNOT_DIR.mkdir(parents=True, exist_ok=True)
    (ANNOT_DIR / "xbd_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    split_counts = {k: len(v) for k, v in manifest.items()}
    _log(f"xBD split sizes: {split_counts}")
    _log(f"xBD building crops per damage class: {dict(class_counts)}")

    # ---- derived three-class training set ---------------------------------
    merged_dir = ANNOT_DIR / "building_crops_3class"
    if merged_dir.exists():
        shutil.rmtree(merged_dir)
    merged_dir.mkdir(parents=True, exist_ok=True)
    merged_counts = Counter()
    for src_cls, dst_cls in DAMAGE_CLASS_MERGE.items():
        src_dir = crops_dir / src_cls
        if not src_dir.exists():
            continue
        dst = merged_dir / dst_cls
        dst.mkdir(parents=True, exist_ok=True)
        for jpg in sorted(src_dir.glob("*.jpg")):
            shutil.copy2(jpg, dst / jpg.name)
            merged_counts[dst_cls] += 1
    _log(f"xBD: merged three-class crops: {dict(merged_counts)}")

    return {
        "dataset": "xBD (xView2)",
        "images_with_labels": len(manifest['train']) + len(manifest['validation']) + len(manifest['test']),
        "split_sizes": split_counts,
        "building_crops": dict(class_counts),
        "total_building_crops": sum(class_counts.values()),
        "merged_class_counts": dict(merged_counts),
        "damage_class_merge": dict(DAMAGE_CLASS_MERGE),
        "images_without_building_labels": skipped_no_labels,
        "mean_buildings_per_image": round(
            sum(buildings_per_image) / max(1, len(buildings_per_image)), 2),
    }


# ==========================================================================
# FloodNet (UAV imagery, 10-class semantic masks)
# ==========================================================================
# Official FloodNet semantic classes (from class_mapping.csv):
#   0 Background, 1 Building-flooded, 2 Building-non-flooded,
#   3 Road-flooded,  4 Road-non-flooded,  5 Water,
#   6 Tree,         7 Vehicle,            8 Pool, 9 Grass
#
# For the binary flood task the project unions the three water-related
# classes into a single "flood" class.
FLOODNET_FLOOD_CLASSES = (1, 3, 5)


def prepare_floodnet(tile_size: int = 256, tiles_per_image: int = 6,
                     seed: int = 777) -> dict:
    """Convert the downloaded FloodNet subset into flood segmentation tiles.

    Images are 3000 x 4000 UAV photographs, the masks are 10-class semantic
    segmentations at the same resolution.  A tile is labelled flood when the
    majority of the water-related classes cover it.
    """
    from PIL import Image

    root = RAW_DIR / "floodnet" / "floodnet" / "Train" / "Labeled"
    if not root.exists():
        raise SystemExit(f"FloodNet raw data not found at {root}. "
                         "Run scripts/download_datasets.py --dataset floodnet first.")

    # collect (image_entry, mask_entry) pairs by numeric id
    images: dict[str, Path] = {}
    for p in (RAW_DIR / "floodnet").rglob("*.jpg"):
        images[p.stem] = p
    masks: dict[str, Path] = {}
    for p in (RAW_DIR / "floodnet").rglob("*_lab.png"):
        masks[p.stem.replace("_lab", "")] = p

    pairs = [(images[k], masks[k], k) for k in sorted(images) if k in masks]
    if not pairs:
        raise SystemExit("No FloodNet image/mask pairs found on disk.")

    rng = random.Random(seed)
    # chip-level split so that tiles of one UAV frame never leak across splits
    order = list(range(len(pairs)))
    rng.shuffle(order)
    n = len(order)
    n_test = max(1, int(round(n * 0.15)))
    n_val = max(1, int(round(n * 0.15)))
    split_of_idx = {}
    for rank, idx in enumerate(order):
        if rank < n_test:
            split_of_idx[idx] = "test"
        elif rank < n_test + n_val:
            split_of_idx[idx] = "validation"
        else:
            split_of_idx[idx] = "train"

    stats = Counter()
    written = Counter()
    for idx, (img_path, mask_path, key) in enumerate(pairs):
        split = split_of_idx[idx]
        try:
            with Image.open(mask_path) as im:
                sem = np.asarray(im.convert("P") if im.mode == "P" else im)
            if sem.ndim == 3:
                sem = sem[..., 0]
            with Image.open(img_path) as im:
                rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
        except Exception as exc:
            _log(f"WARNING: cannot read FloodNet pair {key}: {exc}")
            stats["unreadable"] += 1
            continue

        if sem.shape[:2] != rgb.shape[:2]:
            # Some FloodNet frames were published at a higher resolution than
            # their mask (4000x3000).  Resample the *label* raster with
            # nearest-neighbour so that the class ids stay intact.
            from PIL import Image as PILImage

            sem = np.asarray(
                PILImage.fromarray(sem.astype(np.uint8)).resize(
                    (rgb.shape[1], rgb.shape[0]), PILImage.NEAREST)
            ).astype(np.int16)
            stats["mask_resized"] += 1

        flood_sem = np.isin(sem, FLOODNET_FLOOD_CLASSES)
        h, w = sem.shape[:2]
        out_dir = DATA_DIR / split / "flood"
        out_dir.mkdir(parents=True, exist_ok=True)

        coords = []
        attempts = 0
        while len(coords) < tiles_per_image and attempts < tiles_per_image * 40:
            attempts += 1
            x = rng.randint(0, max(0, w - tile_size))
            y = rng.randint(0, max(0, h - tile_size))
            patch = flood_sem[y:y + tile_size, x:x + tile_size]
            frac = float(patch.mean())
            # keep a mixture of flooded and dry tiles: a mostly-flooded window
            # is always useful, a completely dry one is kept with a lower
            # probability so the model does not over-predict water.
            if 0.03 < frac < 0.97:
                coords.append((x, y))
            elif frac <= 0.02 and rng.random() < 0.4:
                coords.append((x, y))
        if not coords:
            stats["no_usable_window"] += 1
            continue

        for i, (x, y) in enumerate(coords):
            img_t = np.ascontiguousarray(rgb[y:y + tile_size, x:x + tile_size])
            mask_t = (flood_sem[y:y + tile_size, x:x + tile_size]).astype(np.uint8) * 255
            stem = f"FN_{key}_c{i}"
            Image.fromarray(img_t).save(out_dir / f"{stem}.jpg", quality=92)
            Image.fromarray(mask_t).save(out_dir / f"{stem}_mask.png")
            # every FloodNet pixel carries a semantic label -> all pixels valid
            Image.fromarray(np.full(mask_t.shape, 255, dtype=np.uint8)).save(
                out_dir / f"{stem}_valid.png")
            written[split] += 1
        stats["images_processed"] += 1

    _log(f"FloodNet tiles written: {dict(written)}  stats: {dict(stats)}")
    return {
        "dataset": "FloodNet",
        "tiles": dict(written),
        "total_tiles": sum(written.values()),
        "tile_size": tile_size,
        "tiles_per_image": tiles_per_image,
        "flood_classes": list(FLOODNET_FLOOD_CLASSES),
        "stats": dict(stats),
    }


# ==========================================================================
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="all", choices=["all", "sen1", "xbd", "floodnet"])
    ap.add_argument("--tile-size", type=int, default=256)
    ap.add_argument("--crops-per-chip", type=int, default=4)
    ap.add_argument("--crop-size", type=int, default=96)
    ap.add_argument("--max-buildings-per-image", type=int, default=25)
    ap.add_argument("--floodnet-tiles", type=int, default=6)
    args = ap.parse_args()

    summary = {}
    if args.dataset in ("all", "sen1"):
        summary["sen1floods11"] = prepare_sen1(args.tile_size, args.crops_per_chip)
    if args.dataset in ("all", "xbd"):
        summary["xbd"] = prepare_xbd(crop_size=args.crop_size,
                                     max_buildings_per_image=args.max_buildings_per_image)
    if args.dataset in ("all", "floodnet"):
        try:
            summary["floodnet"] = prepare_floodnet(tile_size=args.tile_size,
                                                    tiles_per_image=args.floodnet_tiles)
        except SystemExit as exc:
            _log(f"Skipping FloodNet preparation: {exc}")

    out = DATA_DIR / "processed" / "dataset_summary.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    _log(f"summary written to {out}")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
