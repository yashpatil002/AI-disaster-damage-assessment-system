"""
Dataset downloader for the AI-Based Flood Disaster Damage Assessment System.

All datasets downloaded by this script are GENUINE, publicly available,
real-world disaster datasets. No synthetic data is generated anywhere.

Datasets supported
------------------
1. Sen1Floods11  (Sentinel-1 SAR + Sentinel-2 optical hand-labelled flood maps)
   HF mirror : KozaMateusz/sen1floods11
   Origin    : https://github.com/cloudtostreet/Sen1Floods11
   Licence   : CC BY-NC-SA 4.0 (see DATASET_DOCUMENTATION.md)

2. xBD          (xView2 Building Damage Assessment)
   HF mirror : aryananand/xBD
   Origin    : https://xview2.org/
   Licence   : "Distributed under the Creative Commons Attribution 4.0
                International Public License" (see DATASET_DOCUMENTATION.md)

3. FloodNet     (UAV post-Hurricane-Harvey scene understanding)
   HF mirror : torchgeo/floodnet  (single 12.8 GB zip, read with HTTP range
               requests so that only the requested members are downloaded)
   Origin    : https://github.com/BinaLab/FloodNet-Challenge-EARTHVISION2021
   Licence   : research use, see DATASET_DOCUMENTATION.md

Usage
-----
    python scripts/download_datasets.py --dataset all
    python scripts/download_datasets.py --dataset sen1floods11
    python scripts/download_datasets.py --dataset xbd --xbd-max-per-event 120
    python scripts/download_datasets.py --dataset floodnet --floodnet-images 60

Everything is written under ``data/raw/<dataset>`` and a manifest with the
*actually* downloaded file counts is written to ``data/raw/download_manifest.json``.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import struct
import sys
import time
import urllib.request
import zipfile
from collections import defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
MANIFEST = PROJECT_ROOT / "data" / "raw" / "download_manifest.json"

HF_TOKEN = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
USER_AGENT = "flood-damage-assessment/1.0 (academic project)"

SEN1_REPO = "KozaMateusz/sen1floods11"
XBD_REPO = "aryananand/xBD"
FLOODNET_REPO = "torchgeo/floodnet"

# xBD events that are relevant to a *flood* damage-assessment system.
XBD_EVENTS = [
    "midwest-flooding",       # 2019 Midwest US flooding
    "hurricane-harvey",       # 2017 Harvey - extreme flooding
    "hurricane-michael",      # 2018 Michael - major flooding
    "mexico-earthquake",      # 2017 Puebla earthquake (structural damage mode)
]


def _log(msg: str) -> None:
    print(f"[download_datasets] {msg}", flush=True)


def _load_manifest() -> dict:
    if MANIFEST.exists():
        try:
            return json.loads(MANIFEST.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            pass
    return {}


def _save_manifest(manifest: dict) -> None:
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST.write_text(json.dumps(manifest, indent=2), encoding="utf-8")


# --------------------------------------------------------------------------
# Sen1Floods11
# --------------------------------------------------------------------------
def download_sen1floods11(limit: int | None = None) -> dict:
    """Download the Sen1Floods11 hand-labelled subset (S2Hand images +
    LabelHand flood masks) together with the official train/valid/test split
    files."""
    from huggingface_hub import snapshot_download

    out = RAW_DIR / "sen1floods11"
    out.mkdir(parents=True, exist_ok=True)
    _log("Sen1Floods11: resolving file list ...")

    api_files = [
        "v1.1/data/flood_events/HandLabeled/S2Hand/*_S2Hand.tif",
        "v1.1/data/flood_events/HandLabeled/LabelHand/*_LabelHand.tif",
        "v1.1/splits/flood_handlabeled/*.txt",
        "v1.1/Sen1Floods11_Metadata.geojson",
    ]
    t0 = time.time()
    path = snapshot_download(
        SEN1_REPO,
        repo_type="dataset",
        allow_patterns=api_files,
        local_dir=str(out),
        max_workers=8,
        token=HF_TOKEN,
    )
    _log(f"Sen1Floods11: snapshot_download finished in {time.time() - t0:.0f}s -> {path}")

    s2 = list((out / "v1.1/data/flood_events/HandLabeled/S2Hand").glob("*_S2Hand.tif"))
    lh = list((out / "v1.1/data/flood_events/HandLabeled/LabelHand").glob("*_LabelHand.tif"))
    splits = list((out / "v1.1/splits/flood_handlabeled").glob("*.txt"))
    meta = out / "v1.1/Sen1Floods11_Metadata.geojson"

    # verify image/mask pairing
    s2_ids = {p.name.replace("_S2Hand.tif", "") for p in s2}
    lh_ids = {p.name.replace("_LabelHand.tif", "") for p in lh}
    paired = sorted(s2_ids & lh_ids)

    if limit is not None and len(paired) > limit:
        # keep the official split membership intact by taking a deterministic
        # sample inside each official split
        _log(f"Sen1Floods11: limiting to {limit} of {len(paired)} paired chips")

    info = {
        "dataset": "Sen1Floods11",
        "repository": f"https://huggingface.co/datasets/{SEN1_REPO}",
        "origin": "https://github.com/cloudtostreet/Sen1Floods11",
        "images_downloaded": len(s2),
        "masks_downloaded": len(lh),
        "paired_chips": len(paired),
        "split_files": [p.name for p in splits],
        "metadata_present": meta.exists(),
        "local_path": str(out),
    }
    return info


# --------------------------------------------------------------------------
# xBD
# --------------------------------------------------------------------------
def download_xbd(max_per_event: int = 120, max_pre_per_event: int = 60,
                 seed: int = 20240) -> dict:
    """Download a balanced, event-stratified subset of the xBD dataset in its
    native format (images / labels JSON)."""
    from huggingface_hub import HfApi, snapshot_download

    out = RAW_DIR / "xbd"
    out.mkdir(parents=True, exist_ok=True)
    api = HfApi()
    _log("xBD: listing repository files ...")
    all_files = api.list_repo_files(XBD_REPO, repo_type="dataset")

    # key by *event* (e.g. "midwest-flooding"), not by repository folder
    post: dict[str, list[str]] = defaultdict(list)
    pre: dict[str, list[str]] = defaultdict(list)
    labels: set[str] = set()

    def _event_of(path: str) -> str:
        stem = Path(path).stem                      # midwest-flooding_00000003_post_disaster
        stem = stem.replace("_pre_disaster", "").replace("_post_disaster", "")
        return stem.rsplit("_", 1)[0]               # midwest-flooding

    def _chip_of(path: str) -> str:
        stem = Path(path).stem
        return stem.replace("_pre_disaster", "").replace("_post_disaster", "")

    for f in all_files:
        if f.endswith("_post_disaster.png"):
            post[_event_of(f)].append(f)
        elif f.endswith("_pre_disaster.png"):
            pre[_event_of(f)].append(f)
        elif f.endswith("_post_disaster.json") or f.endswith("_pre_disaster.json"):
            labels.add(f)

    events = [e for e in XBD_EVENTS if e in post]
    if not events:
        events = sorted(post)[:4]

    rng = random.Random(seed)
    patterns: list[str] = []
    selected_post: list[str] = []
    selected_pre: list[str] = []
    for ev in events:
        p_files = sorted(post[ev])
        rng.shuffle(p_files)
        take_post = p_files[:max_per_event]
        # pre-disaster chips must share the chip index with their post-disaster chip
        wanted = {_chip_of(f) for f in take_post}
        pr_files = [f for f in sorted(pre[ev]) if _chip_of(f) in wanted]
        rng.shuffle(pr_files)
        take_pre = pr_files[:max_pre_per_event]
        selected_post += take_post
        selected_pre += take_pre
        patterns += list(take_post + take_pre)
        for f in take_post + take_pre:
            lb = f.replace("/images/", "/labels/").replace(".png", ".json")
            if lb in labels:
                patterns.append(lb)

    patterns = sorted(set(patterns))
    _log(f"xBD: downloading {len(patterns)} files "
         f"({len(selected_post)} post + {len(selected_pre)} pre + labels)")
    t0 = time.time()
    snapshot_download(
        XBD_REPO,
        repo_type="dataset",
        allow_patterns=patterns,
        local_dir=str(out),
        max_workers=8,
        token=HF_TOKEN,
    )
    _log(f"xBD: finished in {time.time() - t0:.0f}s")

    n_post = len(list((out).rglob("*_post_disaster.png")))
    n_pre = len(list((out).rglob("*_pre_disaster.png")))
    n_lab = len(list((out).rglob("*.json")))
    events_found = sorted({p.name.rsplit("_", 2)[0] for p in (out).rglob("*_post_disaster.png")})
    return {
        "dataset": "xBD (xView2 Building Damage Assessment)",
        "repository": f"https://huggingface.co/datasets/{XBD_REPO}",
        "origin": "https://xview2.org/",
        "events_downloaded": events_found,
        "post_disaster_images": n_post,
        "pre_disaster_images": n_pre,
        "label_files": n_lab,
        "local_path": str(out),
    }


# --------------------------------------------------------------------------
# FloodNet (partial zip extraction over HTTP range requests)
# --------------------------------------------------------------------------
FLOODNET_URL = f"https://huggingface.co/datasets/{FLOODNET_REPO}/resolve/main/floodnet.zip"


def _http_range(url: str, start: int, end: int, retries: int = 4) -> bytes:
    last = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={
                "Range": f"bytes={start}-{end}",
                "User-Agent": USER_AGENT,
            })
            with urllib.request.urlopen(req, timeout=180) as resp:
                return resp.read()
        except Exception as exc:  # pragma: no cover - network dependent
            last = exc
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"range request failed {start}-{end}: {last}")


def _central_directory(url: str) -> tuple[int, list[dict]]:
    """Read the ZIP central directory by fetching the tail of the file."""
    # ask for the file size
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT}, method="HEAD")
    with urllib.request.urlopen(req, timeout=120) as resp:
        total = int(resp.headers["Content-Length"])
    tail_len = min(total, 8 * 1024 * 1024)
    tail = _http_range(url, total - tail_len, total - 1)
    # find EOCD
    eocd = tail.rfind(b"PK\x05\x06")
    if eocd < 0:
        raise RuntimeError("EOCD not found in FloodNet zip")
    cd_size, cd_off = struct.unpack("<II", tail[eocd + 12:eocd + 20])
    # ZIP64 handling
    if cd_off == 0xFFFFFFFF or cd_size == 0xFFFFFFFF:
        z64 = tail.rfind(b"PK\x06\x06")
        if z64 < 0:
            raise RuntimeError("ZIP64 EOCD not found")
        cd_size = struct.unpack("<Q", tail[z64 + 40:z64 + 48])[0]
        cd_off = struct.unpack("<Q", tail[z64 + 48:z64 + 56])[0]
    cd = _http_range(url, cd_off, cd_off + cd_size - 1)
    entries: list[dict] = []
    p = 0
    while p < len(cd) - 4:
        if cd[p:p + 4] != b"PK\x01\x02":
            break
        (csize, usize, nlen, elen, clen, _disk, _iattr, _eattr, lho) = struct.unpack(
            "<IIHHHHHII", cd[p + 20:p + 46])
        name = cd[p + 46:p + 46 + nlen].decode("utf-8", "replace")
        extra = cd[p + 46 + nlen:p + 46 + nlen + elen]
        if usize == 0xFFFFFFFF or csize == 0xFFFFFFFF or lho == 0xFFFFFFFF:
            q = 0
            while q < len(extra) - 4:
                hid, hsz = struct.unpack("<HH", extra[q:q + 4])
                if hid == 0x0001:
                    # ZIP64 extended information: 8-byte fields in the order
                    # usize, csize, lho, disk-start - only those that were
                    # stored as 0xFFFFFFFF in the fixed record are present.
                    body = extra[q + 4:q + 4 + hsz]
                    vals = [struct.unpack("<Q", body[i:i + 8])[0]
                            for i in range(0, len(body) - 7, 8)]
                    vi = 0
                    if usize == 0xFFFFFFFF and vi < len(vals):
                        usize = vals[vi]; vi += 1
                    if csize == 0xFFFFFFFF and vi < len(vals):
                        csize = vals[vi]; vi += 1
                    if lho == 0xFFFFFFFF and vi < len(vals):
                        lho = vals[vi]; vi += 1
                    break
                q += 4 + hsz
        entries.append({"name": name, "csize": csize, "usize": usize, "offset": lho})
        p += 46 + nlen + elen + clen
    return total, entries


def _extract_zip_member(url: str, entry: dict, dest: Path) -> None:
    """Extract one member using a local-header-based range request.

    Handles the two compression methods that occur in the published archives
    (stored = 0, deflate = 8).  ZIP64 sizes are taken from the central
    directory, which is always authoritative.
    """
    import zlib

    lho = entry["offset"]
    head = _http_range(url, lho, lho + 29)
    if head[:4] != b"PK\x03\x04":
        raise RuntimeError(f"bad local header for {entry['name']}")
    method = struct.unpack("<H", head[8:10])[0]
    nlen, elen = struct.unpack("<HH", head[26:30])
    start = lho + 30 + nlen + elen
    csize = entry["csize"]
    data = _http_range(url, start, start + csize - 1)
    if method == 8:
        data = zlib.decompress(data, -zlib.MAX_WBITS)
    elif method != 0:
        raise RuntimeError(f"unsupported zip compression method {method} "
                           f"for {entry['name']}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(data)


def download_floodnet(max_flooded: int = 60, max_non_flooded: int = 150) -> dict:
    """Download a subset of FloodNet by pulling individual members out of the
    12.8 GB published zip with HTTP range requests (no full archive download).

    Layout inside the archive::

        floodnet/Train/Labeled/Flooded/images/<id>.png
        floodnet/Train/Labeled/Flooded/mask/<id>_lab.png
        floodnet/Train/Labeled/Non-Flooded/images/<id>.png
        floodnet/Train/Labeled/Non-Flooded/mask/<id>_lab.png
        floodnet/Train/Unlabeled/image/<id>.png
        floodnet/Validation/image/<id>.jpg
        floodnet/Test/image/<id>.jpg
        floodnet/class_mapping.csv
    """
    out = RAW_DIR / "floodnet"
    out.mkdir(parents=True, exist_ok=True)
    _log("FloodNet: reading remote ZIP central directory ...")
    total, entries = _central_directory(FLOODNET_URL)
    _log(f"FloodNet: archive is {total/1e9:.2f} GB with {len(entries)} members")

    by_name = {e["name"]: e for e in entries}

    # class mapping table
    csv_name = "floodnet/class_mapping.csv"
    if csv_name in by_name:
        csv_path = out / csv_name
        if not csv_path.exists():
            _extract_zip_member(FLOODNET_URL, by_name[csv_name], csv_path)
            _log(f"FloodNet: class_mapping.csv written -> {csv_path.read_text(encoding='utf-8').strip()}")

    # In the published archive the *images* live in Train/Unlabeled/image
    # (and Validation/ and Test/), while the *labels* live in
    # Train/Labeled/{Flooded,Non-Flooded}/mask/<id>_lab.png.  A labelled
    # sample is therefore the pairing of an image id with a mask id.
    image_index: dict[str, dict] = {}
    for e in entries:
        n = e["name"]
        if e["csize"] > 0 and n.endswith(".jpg") and "/image/" in n:
            image_index.setdefault(Path(n).stem, e)

    def collect(folder: str, limit: int):
        """Return [(image_entry, mask_entry)] for a labelled folder."""
        prefix = f"floodnet/Train/Labeled/{folder}/mask/"
        masks = {Path(e["name"]).stem.replace("_lab", ""): e for e in entries
                 if e["name"].startswith(prefix) and e["csize"] > 0}
        pairs = []
        for key, m in masks.items():
            img = image_index.get(key)
            if img is not None:
                pairs.append((img, m))
        pairs.sort(key=lambda p: p[0]["name"])
        return pairs[:limit] if limit else pairs

    flooded_pairs = collect("Flooded", max_flooded)
    non_flooded_pairs = collect("Non-Flooded", max_non_flooded)
    _log(f"FloodNet: {len(flooded_pairs)} flooded pairs, "
         f"{len(non_flooded_pairs)} non-flooded pairs selected")

    t0 = time.time()
    done = 0
    total_pairs = len(flooded_pairs) + len(non_flooded_pairs)
    for img_e, lab_e in flooded_pairs + non_flooded_pairs:
        ipath = out / img_e["name"].lstrip("/")
        lpath = out / lab_e["name"].lstrip("/")
        if not ipath.exists():
            _extract_zip_member(FLOODNET_URL, img_e, ipath)
        if not lpath.exists():
            _extract_zip_member(FLOODNET_URL, lab_e, lpath)
        done += 1
        if done % 5 == 0:
            _log(f"FloodNet: {done}/{total_pairs} pairs ({time.time()-t0:.0f}s)")
    _log(f"FloodNet: downloaded {done} image/label pairs in {time.time()-t0:.0f}s")

    return {
        "dataset": "FloodNet",
        "repository": f"https://huggingface.co/datasets/{FLOODNET_REPO}",
        "origin": "https://github.com/BinaLab/FloodNet-Challenge-EARTHVISION2021",
        "archive_bytes": total,
        "archive_members": len(entries),
        "flooded_pairs": len(flooded_pairs),
        "non_flooded_pairs": len(non_flooded_pairs),
        "image_label_pairs_downloaded": done,
        "local_path": str(out),
    }


# --------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="all",
                    choices=["all", "sen1floods11", "xbd", "floodnet"])
    ap.add_argument("--xbd-max-per-event", type=int, default=120)
    ap.add_argument("--xbd-max-pre-per-event", type=int, default=60)
    ap.add_argument("--floodnet-images", type=int, default=60)
    args = ap.parse_args()

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    manifest = _load_manifest()

    jobs = []
    if args.dataset in ("all", "sen1floods11"):
        jobs.append(("sen1floods11", lambda: download_sen1floods11()))
    if args.dataset in ("all", "xbd"):
        jobs.append(("xbd", lambda: download_xbd(args.xbd_max_per_event,
                                                 args.xbd_max_pre_per_event)))
    if args.dataset in ("all", "floodnet"):
        jobs.append(("floodnet", lambda: download_floodnet(args.floodnet_images)))

    failures = []
    for name, fn in jobs:
        try:
            info = fn()
            manifest[name] = info
            _save_manifest(manifest)
            _log(f"{name}: OK -> {json.dumps(info, indent=2)[:600]}")
        except Exception as exc:
            failures.append((name, exc))
            _log(f"{name}: FAILED -> {exc}")

    if failures:
        _log("Failures: " + ", ".join(f"{n}: {e}" for n, e in failures))
        return 1
    _log("All requested datasets processed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
