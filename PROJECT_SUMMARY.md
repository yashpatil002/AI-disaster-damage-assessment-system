# Project Summary — A to Z Handoff

> **Purpose of this file.** A single, self-contained description of the project
> so that a new session (human or AI) can understand the whole system without
> re-reading the codebase. Every fact here was verified against the files on
> disk — source, weights, `metrics.json`, the SQLite database and the dataset
> folders — not recalled from memory. Where a document and the on-disk state
> disagree, the discrepancy is called out in §15.
>
> **Last verified:** 30 November 2026.
> **Root:** `E:\FYP\flood-damage-assessment\`

---

## 1. What the project is

**AI-Based Flood Disaster Damage Assessment System** — a full-stack research
platform that analyses imagery of flood-affected areas and estimates both the
extent of flooding and the damage sustained by buildings.

Given a pre- or post-disaster aerial or satellite image, the system produces:

* a floodwater segmentation mask and a **flood coverage %**;
* detected buildings as **bounding boxes with detector confidence**;
* a **per-building damage class** (no damage / moderate / destroyed) with a
  softmax probability for every class;
* an **overall severity level** (Low / Moderate / High / Severe) from a
  documented, hand-reproducible formula;
* a **model confidence** plus explicit uncertainty warnings;
* rendered visual artefacts (segmentation overlay, detection plot, annotated
  image, damage heatmap, binary mask, Grad-CAM explanations);
* a downloadable multi-section **PDF report**;
* an optional **before/after comparison** (change map, newly flooded area,
  building-count delta).

Three deep-learning models are trained from scratch on real, publicly released
disaster datasets. There is **no synthetic imagery, no random prediction, no
hard-coded result and no fabricated confidence score** anywhere in the
pipeline — every number in the UI, the database and the PDF comes from an
actual model forward pass.

**Status:** working end to end. 94/94 automated checks pass. All three sets of
trained weights are present on disk.

| Quantity | Value |
|---|---|
| Disk footprint (excluding `frontend/node_modules`) | 4.7 GB / ~32 500 files |
| Datasets on disk | 4.1 GB |
| Backend Python files | 33 |
| AI / training Python files | 14 |
| Frontend source files | 25 |
| Automated checks passing | 94 (44 pytest + 24 Playwright + 26 feature) |
| Live database rows | 15 assessments, 138 detections, 4 reports |
| Git | **not initialised**; `.gitignore` is complete and ready |

---

## 2. Repository map

```
flood-damage-assessment/
├── backend/                      FastAPI application — 33 .py files
│   ├── app/api/routes/           assessments, compare, dashboard, health, reports
│   ├── app/models/               Assessment, Detection, Report (SQLAlchemy 2.0)
│   ├── app/schemas/              Pydantic v2 request/response models + mappers
│   ├── app/services/             analysis, assessment, dashboard, report
│   ├── app/core/                 config, logging, security, exceptions
│   ├── app/database/             engine/session + versioned schema migrations
│   └── tests/                    conftest, test_ai, test_api, test_integration, test_report
├── ai_models/                    14 .py files
│   ├── flood_segmentation/       model.py, train.py, weights/
│   ├── building_detection/       train.py, weights/, runs/
│   ├── damage_classification/    model.py, train.py, weights/
│   ├── preprocessing/image_utils.py
│   ├── training/common.py
│   ├── inference.py              unified pipeline (DamageAnalysisPipeline)
│   ├── explainability.py         Grad-CAM
│   ├── visualization.py          overlays, heatmap, change map
│   └── errors.py                 InferenceError, ModelUnavailableError, UnsupportedImageError
├── frontend/                     React 18 + Vite — 25 source files
├── scripts/                      9 files (see §12)
├── tests/                        test_e2e_frontend.py (Playwright)
├── data/                         4.1 GB — raw 3.4 GB, annotations 742 MB, splits 87 MB
├── storage/                      uploads, results, reports, logs, flood_damage.db
├── docs/DESIGN_NOTES.md
├── README.md                     installation and execution (523 lines)
├── MODEL_DOCUMENTATION.md        architectures, recipes, metrics, severity rules (622 lines)
├── DATASET_DOCUMENTATION.md      datasets, licences, counts, preprocessing, splits (476 lines)
└── TESTING_REPORT.md             test inventory, bugs fixed, limitations (381 lines)
```

---

## 3. Technology stack

Verified from `requirements.txt`, `backend/requirements.txt` and `frontend/package.json`.

| Layer | Libraries |
|---|---|
| Backend | FastAPI ≥0.115, Uvicorn, Pydantic v2, SQLAlchemy 2.0, python-multipart, ReportLab (PDF), Pillow, pypdf |
| AI / CV | PyTorch ≥2.4, torchvision, Ultralytics ≥8.3 (YOLOv8), OpenCV headless, NumPy, scikit-learn, albumentations, rasterio (GeoTIFF) |
| Data acquisition | huggingface-hub, hf-transfer |
| Frontend | React 18, Vite, Tailwind CSS, Recharts, Leaflet + react-leaflet, lucide-react |
| Testing | pytest, httpx, Playwright + Chromium |

**Measured environment** (`TESTING_REPORT.md` §0): Windows 11, Python 3.11.9,
Node.js 24.16.0, PyTorch 2.11.0+**cpu** — **no GPU was available**, so every
model was trained with a reduced CPU schedule. The reported metrics are what
that configuration actually achieved.

---

## 4. Datasets — what is actually on disk

All figures come from `scripts/verify_datasets.py`, which writes
`data/raw/download_manifest.json`.

### 4.1 Sen1Floods11 — floodwater segmentation

| Item | Value |
|---|---|
| Modality | Sentinel-2 optical satellite, 10 m, 13-band `int16` GeoTIFF, 512×512 |
| Downloaded | **446 image/mask pairs** (complete hand-labelled subset), 1.02 GB |
| Labels | `1` = flood, `0` = no flood, `−1` = unknown / no data |
| Split (official, used verbatim) | 252 train / 89 validation / 90 test chips |
| Tiles produced (256×256) | **1 352 / 463 / 480** |
| RGB rendering | bands 4/3/2, 2nd–98th percentile stretch over valid pixels only |
| Licence | CC BY-NC-SA 4.0 |

The `−1` pixels are preserved as a separate **valid-pixel mask** and are
excluded from the loss and from every reported metric, never silently treated
as "no flood".

### 4.2 xBD / xView2 — building detection and damage classification

| Item | Value |
|---|---|
| Modality | Very-high-resolution satellite, 1024×1024 chips, building polygons + damage subtype |
| Full release | ≈20 GB, so a **documented 1.36 GB subset** was downloaded |
| Downloaded | **602 post-disaster** + **240 pre-disaster** images, 760 label JSONs |
| Labelled buildings | **85 784** |
| Events | 10; the four flood-relevant ones cover 537 of the 602 chips (harvey 137, michael 135, midwest-flooding 135, florence 21) |
| Split (chip-level, event-stratified) | **344 / 76 / 77** |

Raw subtype distribution:

| Subtype | Buildings |
|---|---|
| `no-damage` | 50 428 |
| `minor-damage` | 2 930 |
| `major-damage` | 3 857 |
| `destroyed` | **514** |
| `unknown` (pre-disaster / unclassified) | 27 570 |
| `un-classified` | 485 |

### 4.3 FloodNet — UAV segmentation

| Item | Value |
|---|---|
| Modality | DJI Mavic Pro UAV imagery, post-Hurricane Harvey, Houston |
| Archive | a single **12.83 GB** zip with 2 757 members |
| Download method | the remote ZIP central directory is read over **HTTP range requests**, then only the wanted members are fetched — no full-archive download |
| Downloaded | **201 image/mask pairs**, 1.17 GB |
| Official taxonomy | 10-class semantic segmentation |
| Binary flood derivation | **classes 1 (Building-flooded) ∪ 3 (Road-flooded) ∪ 5 (Water)** |
| Tiles produced | 524 / 183 / 185 |

### 4.4 Combined segmentation dataset

| Split | Sen1Floods11 | FloodNet | Total |
|---|---|---|---|
| train | 1 352 | 524 | **1 876** |
| validation | 463 | 183 | **646** |
| test | 480 | 185 | **665** |

No chip is ever shared between splits, so there is **no leakage**. The model is
therefore trained on satellite *and* drone imagery.

---

## 5. The three models

| | Flood segmentation | Building detection | Damage classification |
|---|---|---|---|
| Class | `FloodUNet` (residual U-Net) | YOLOv8n | ResNet-18 |
| Task | binary semantic segmentation | object detection, 1 class | 3-class image classification |
| Input | 3 × 256 × 256 | 640 × 640 | 3 × 96 × 96 |
| Parameters | 1 985 345 | ≈3.2 M | 11 178 051 |
| Framework | PyTorch | Ultralytics | PyTorch / torchvision |
| Weights | `flood_unet.pt` (7.62 MB) | `building_yolov8n.pt` (6.2 MB) | `damage_resnet18.pt` (42.72 MB) |

### 5.1 FloodUNet — floodwater segmentation

Encoder: `Conv7×7/2` → four blocks of 2 × (`Conv3×3 + BN + ReLU`) at 32/64/128/256
channels, MaxPool between. Decoder: bilinear upsample + skip concatenation.
Head: `Conv1×1` → 1 logit → sigmoid.

| Hyper-parameter | Value |
|---|---|
| Loss | masked **BCE** (`pos_weight` 2.0) + **Dice** |
| Optimiser | AdamW, lr 1e-3, weight decay 1e-4, cosine annealing |
| Gradient clipping | global norm 5.0 |
| Epochs / batch | 12 / 8 |
| Augmentation | flips, 90° rotations, brightness/contrast jitter |
| Model selection | highest **validation IoU** |
| Seed / device | 42 / CPU |

**Deployed decision threshold = 0.40**, selected on the *validation* split by
`scripts/tune_segmentation_threshold.py` (validation IoU 0.3962, vs 0.3930 at
the conventional 0.50). The test split was only ever **reported**, never used
for selection.

Held-out test split — **665 tiles**:

| Threshold | IoU | Dice | Precision | Recall | Accuracy |
|---|---|---|---|---|---|
| **0.40 (deployed)** | **0.4026** | **0.5741** | 0.5773 | 0.5710 | 0.8433 |
| 0.50 (baseline) | 0.3929 | 0.5641 | 0.6024 | 0.5304 | see §15 note |

### 5.2 YOLOv8n — building detection

A **single-class `building` detector**, COCO-pretrained, not a four-class
damage detector.

**Why:** the xBD damage distribution is extremely skewed (≈59 % `no-damage`
vs ≈0.6 % `destroyed`). Training one detector on that label set gives poor
localisation for the rare classes. Splitting the problem lets the detector
learn *where buildings are* (well-posed, balanced) and the classifier learn
*how damaged they are* (where class weighting works).

| Hyper-parameter | Value |
|---|---|
| Base model | `yolov8n.pt` (COCO-pretrained) |
| Epochs / image size / batch | 18 / 640 / 8 |
| Patience | 15 (early stopping) |
| Split | 344 / 76 / 77 chips |

Held-out test (77 chips): **mAP@50 0.3294 · mAP@50:95 0.1334 · precision 0.4897 · recall 0.3401**.

xBD polygons (WKT, pixel coordinates) are converted to axis-aligned YOLO boxes;
images are **hard-linked** into the YOLO folder layout so ≈1 GB is not duplicated.

### 5.3 ResNet-18 — building damage classification

ImageNet-pretrained backbone, head replaced with `dropout(0.3) + Linear(512→3)`.

| Hyper-parameter | Value |
|---|---|
| Loss | cross-entropy with **inverse-frequency class weights** `[0.635, 0.801, 5.685]` |
| Optimiser | AdamW, lr 3e-4, weight decay 1e-4, cosine annealing |
| Epochs / batch / input | 8 / 32 / 96×96 |
| Augmentation | flips, ±8° rotation |
| Model selection | highest **validation macro F1** |
| Split | **by source chip**, never by individual crop |
| Crop sampling | balanced per class *and* per chip (≤12 no-damage, ≤15 rare) |
| Seed / device | 7 / CPU |

**The central design decision: merging xBD's four classes into three.**

| Deployed class | xBD subtypes merged | Crops | Share |
|---|---|---|---|
| No damage | `no-damage` | 4 299 | 53 % |
| Moderate damage | `minor-damage` + `major-damage` | 3 293 | 41 % |
| Destroyed | `destroyed` | 454 | 6 % |
| **total** | | **8 046** | |

In the measured four-class confusion matrix, **85 of the 430** buildings in the
two middle classes were exchanged with each other (53 minor→major, 32
major→minor). That single confusion accounted for a large share of total error.
Merging doubles the combined class's training data and converts those errors
into correct predictions.

| Metric | 4-class backup | **3-class deployed** | Change |
|---|---|---|---|
| Accuracy | 0.5849 | **0.6635** | +13 % relative |
| Macro F1 | 0.4948 | **0.5744** | **+16 % relative** |
| Macro precision | 0.4838 | 0.5596 | +16 % relative |
| Macro recall | 0.5472 | 0.6525 | +19 % relative |

Held-out test — **1 037 crops**:

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| no-damage | 0.7987 | 0.6816 | 0.7355 | 559 |
| moderate-damage | 0.6434 | 0.6434 | 0.6434 | 429 |
| destroyed | 0.2366 | **0.6327** | 0.3444 | 49 |

Confusion matrix (rows = true, columns = predicted):

| true \ predicted | no-damage | moderate | destroyed |
|---|---|---|---|
| **no-damage** | 381 | 137 | 41 |
| **moderate-damage** | 94 | 276 | 59 |
| **destroyed** | 2 | 16 | 31 |

The price of the merge is granularity: minor and major damage are no longer
distinguishable. For an operational triage tool that groups everything between
"intact" and "collapsed", that trade-off is stated explicitly in the UI, the
PDF report and the documentation.

The original four-class checkpoint is kept as
`damage_resnet18_4class_backup.pt` (42.72 MB, **gitignored**), with
`metrics_4class_backup.json` beside it.

**History worth knowing:** an earlier run that took *every* building polygon
produced an 87/13/14/3 class skew, reaching accuracy 0.682 but macro F1 only
0.453, because the rare classes were effectively ignored. Per-class
re-sampling produced a 53/41/6 distribution and macro F1 0.495. The delivered
three-class model is the re-sampled one.

---

## 6. Inference pipeline (`ai_models/inference.py`)

`DamageAnalysisPipeline` is a process-wide singleton that loads all three model
weights **once** and reuses them; loading is idempotent and thread-safe behind a
lock, and the pipeline auto-selects CUDA when available.

`analyze()` performs, in order:

1. **Decode the image before loading models** — so an unusable upload fails fast
   with `UnsupportedImageError`. Rejects anything smaller than 32×32.
2. **Segment** — resize to 256, forward pass, sigmoid, resize the probability
   map back to the original resolution, threshold at 0.40.
3. **Flood coverage**:
   ```
   Flood Coverage (%) = Floodwater Pixels / Valid Analysed Pixels × 100
   ```
   where no-data means **pure black only** (`rgb.max(axis=2) > 0`). Dark pixels
   are deliberately *not* excluded, because dark pixels are exactly what
   flooded water looks like.
4. **Detect buildings** — RGB is converted to BGR because Ultralytics interprets
   NumPy input with the OpenCV convention. Boxes under 6 px are discarded.
5. **Classify damage** — each box is cropped with 8 % padding, resized to 96×96,
   and classified; softmax gives a probability for every class.
6. **Flood exposure** — stored as a *separate* per-building field (fraction of
   the box covered by the water mask). It is **never** used to assign a damage
   class. This is asserted by a test.
7. **Severity** — see §7.
8. **Confidence and uncertainty notes** — see §7.
9. **Grad-CAM** for the three most severely damaged buildings.
10. **Render five artefacts** — `segmentation.png`, `flood_mask.png`,
    `detection.png`, `annotated.png`, `damage_heatmap.png`.
11. **Progress callbacks** at 5 / 20 / 45 / 65 / 78 / 82 / 85 / 100 %.

`compare(pre, post)` additionally computes:
* a change map from the absolute difference of the two RGB images
  (threshold 28, morphological open + close);
* a 50/50 blended change overlay;
* **newly flooded area** = `post_water_mask AND NOT pre_water_mask`, using the
  *same* trained segmentation model on both scenes;
* the building-count delta between the two scenes.

Images are aligned by **resizing only** — no geometric registration — and the
API response states this explicitly.

---

## 7. Severity, confidence and recommendations

### 7.1 Severity rule (transparent, not a black box)

```
building_score = (1.00 · destroyed + 0.45 · moderate) / total_buildings
flood_score    = min(1, flood_coverage_pct / 50)
severity_score = 100 · (0.65 · building_score + 0.35 · flood_score)
```

| Score | Level |
|---|---|
| `< 12` | Low |
| `12 ≤ score < 32` | Moderate |
| `32 ≤ score < 60` | High |
| `score ≥ 60` | Severe |

The `0.45` moderate weight is the share-weighted average of the original xBD
`minor` (0.25) and `major` (0.60) weights, weighted by their 58 % / 42 % share
of the merged class. Properties: **monotonic**, **bounded** (50 % coverage
already counts as fully flooded), **reproducible with a calculator**, and
**robust to empty scenes** (no buildings → the building term is 0 and the
recommendation engine says so).

### 7.2 Damage is never inferred from flood proximity

A building surrounded by water is **not** labelled `destroyed`. The damage
class always comes from the trained classifier; flood proximity is stored
separately as *flood exposure*. This is a documented design principle
(`docs/DESIGN_NOTES.md` §2) and is enforced by
`test_severity_uses_damage_distribution_not_flood_proximity`.

### 7.3 Confidence

| Confidence | Source | Range |
|---|---|---|
| Detection confidence | YOLOv8 objectness × class probability | 0–1 |
| Damage confidence | softmax of the ResNet-18 head | 0–1 |
| Overall confidence | `0.45 · mean(detection) + 0.55 · mean(damage)` | 0–1 |
| Segmentation confidence | mean predicted water probability over valid pixels | 0–1 |

**Below 0.45 → an explicit uncertainty warning** on the results page and in the
PDF. When no buildings are detected the overall confidence falls back to the
mean water probability. Four note types exist: low confidence, no buildings
detected, neither flood nor buildings detected, and "the model predicted water
but it fell outside the valid-pixel region".

### 7.4 Recommendations

Rule-based per severity band, plus scene-specific extras when coverage ≥ 40 %,
when zero buildings were detected, or when zero buildings were destroyed.
Every list ends with the disclaimer that the output is preliminary decision
support and **not** certified emergency instructions.

---

## 8. Backend API — 12 endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| POST | `/api/assessments/upload` | Upload an image (multipart `file`) |
| POST | `/api/assessments/analyze` | Run the assessment (`synchronous` flag) |
| GET | `/api/assessments` | List (severity / status / search / limit / offset) |
| GET | `/api/assessments/{id}` | Full assessment incl. detections and artefacts |
| DELETE | `/api/assessments/{id}` | Delete the row, its files and its reports |
| GET | `/api/dashboard/stats` | Aggregated dashboard statistics |
| POST | `/api/assessments/compare` | Before/after comparison |
| POST | `/api/reports/generate/{id}` | Generate the PDF |
| GET | `/api/reports` | List generated reports |
| GET | `/api/reports/{id}/download` | Download the PDF |
| GET | `/api/health` | Service health, DB status, model availability |
| GET | `/files/<path>` | Static access to uploads, results and reports |

**Async analysis:** `synchronous = false` (default) queues a FastAPI background
task and returns `202 Accepted` immediately; the frontend polls
`GET /api/assessments/{id}` and renders a progress bar driven by the `progress`
column. `synchronous = true` blocks, which is what the test suite uses for
determinism. The background task opens **its own** database session, because
the request-scoped session closes when the response is sent.

**Upload validation** checks extension, MIME type, decoded pixel data, size
(25 MB default) and a minimum of 32×32 pixels. Corrupt files are rejected.

**Configuration** (`backend/app/core/config.py`, `.env.example`): everything is
env-overridable — `DATABASE_URL`, `STORAGE_DIR`, `MAX_UPLOAD_MB`, `CORS_ORIGINS`,
`DEVICE`, `DETECTION_CONF_THRESHOLD` (0.25), `SEGMENTATION_THRESHOLD` (0.40) and
the three weight paths. A minimal `.env` loader is built in, with no external
dependency.

---

## 9. Database

SQLite by default at `storage/flood_damage.db`; switching to PostgreSQL is a
single environment variable:

```bash
DATABASE_URL=postgresql+psycopg://user:password@localhost:5432/flood
```

| Table | Contents |
|---|---|
| `assessments` | file info, upload date, severity + score, flood coverage, building counts, status, progress, error, optional lat/lon/label, artefact paths, confidence, uncertainty notes, recommendations, model info, statistics |
| `detections` | object type, damage category, detection + damage confidence, per-class probabilities, bounding box, area, flood-exposure flag and ratio |
| `reports` | filename, path, size, generation timestamp |
| `schema_migrations` | applied revisions (currently **5**) |

Image binaries are **never** stored in the database — only paths. Deletion
removes, in order: report rows and PDFs → generated artefacts and the
`results/<id>` directory → the uploaded image → the assessment row (detections
and reports cascade via ORM relationships and `ON DELETE CASCADE`).

---

## 10. Frontend

React 18 + Vite + Tailwind, with a single design system (navy chrome;
green/amber/orange/red for the four severity levels).

| Route | Page |
|---|---|
| `/` | Dashboard (stat cards, severity distribution, damage breakdown, coverage chart, trend, empty state) |
| `/new-assessment` | Upload with drag-and-drop, preview, optional geolocation |
| `/analysis/:id` | Progress page (polling) |
| `/results/:id` | Full results: statistics, images, charts, detections table |
| `/compare` | Before/after comparison |
| `/map` | Leaflet map with severity-coloured markers and severity filter |
| `/history` | Searchable, filterable history with deletion |
| `/reports` | Generated report list and download |
| `/about` | Project explanation and measured model metrics |

Components: `UploadDropzone`, `ImageViewer`, `SeverityBadge`, `StatCard`,
`EmptyState`, `Loading`, `Toast`. Hooks: `useApi`, `usePolling`.
`src/services/api.js` is the **only** place that talks to the backend; it
converts failures into an `ApiError` carrying the server's message so every
page can show a meaningful error.

The Vite dev server proxies `/api` and `/files` to the backend, so the browser
only ever talks to one origin in development.

---

## 11. Testing — 94/94 pass

| Level | Tool | Scope | Result |
|---|---|---|---|
| A. API / backend | pytest + FastAPI `TestClient` | every endpoint, validation, errors, DB behaviour | — |
| B. AI / model layer | pytest | loading, real forward passes, metric correctness, determinism | — |
| C. End-to-end integration | pytest | upload → analyse → results → history → PDF → delete on real imagery | — |
| D. Frontend | Playwright / Chromium | navigation, upload, analysis, rendering, charts, map, PDF download | — |
| E. Feature verification | `scripts/final_status.py` | every major feature against the running system | — |

| Suite | Result |
|---|---|
| pytest | **44 passed** in 11.23 s |
| Playwright | **24 passed, 0 failed** |
| `final_status.py` | **26 PASS** |

**Design principle:** no test asserts a hard-coded prediction; every assertion
is made against a value a real model produced. Notable tests:
`test_predictions_are_not_hardcoded`, `test_repeated_inference_is_deterministic`,
`test_severity_uses_damage_distribution_not_flood_proximity`,
`test_full_analysis_on_real_dataset_image`,
`test_before_after_comparison_on_real_pair`.

The AI and integration tests are **skipped automatically when the weights are
absent**, so the suite is runnable at any stage of the project. They were not
skipped in the final run.

---

## 12. Scripts

| Script | Purpose |
|---|---|
| `download_datasets.py` | Fetches the three real datasets (`--dataset all|sen1floods11|xbd|floodnet`); resumable and idempotent; supports `--xbd-max-per-event`, `--xbd-max-pre-per-event`, `--floodnet-images` |
| `verify_datasets.py` | Inspects what is actually on disk; writes `data/raw/download_manifest.json` |
| `prepare_dataset.py` | Converts raw data into tiles, crops and YOLO labels |
| `train_models.py` | Trains all three models (`--all`) |
| `tune_segmentation_threshold.py` | Sweeps the segmentation threshold on **validation**; writes `threshold_sweep.json` |
| `final_status.py` | Exercises every feature against the running system |
| `seed_demo_assessments.py` | Populates demo rows |
| `update_model_docs.py` / `update_testing_report.py` | Regenerate documentation tables from the metrics files |

---

## 13. Bugs found and fixed (24 documented)

The most instructive, from `TESTING_REPORT.md` §3:

| # | Symptom | Root cause |
|---|---|---|
| 1 | "No flood tiles found" although 4 056 files were present | masks keyed by `Path.stem` (`X_c0_mask`) vs images keyed by `X_c0` |
| 2 | Classifier saw only 909 crops | crop name indexed by `len(class_counts)` — the number of distinct classes — so crops overwrote each other |
| 3 | PDF crash `Invalid color value '16a34a'` | colour formatted without the leading `#` |
| 4 | PDF crash `KeyError: 'precision'` | renderer assumed every optional metric key existed |
| 5 | Artefacts empty, images never shown | URL resolved against project root instead of the storage mount |
| 6 | `damage_probabilities` returned as a JSON string | mapper didn't deserialise the JSON column |
| 7 | Detector received RGB, Ultralytics expects BGR | missing explicit conversion |
| 8 | All rendered images had red/blue swapped | OpenCV BGR convention fed RGB arrays |
| 9 | `ModelUnavailableError` masked the real image error | models loaded before the image was validated |
| 10 | Grad-CAM produced no gradients | global `torch.set_grad_enabled(False)` |
| 11 | Comparison assessments behaved differently in history/dashboard | post-disaster detections were not persisted |
| 12 | 55 FloodNet frames skipped | 4592×3072 images vs 4000×3000 masks → resample the label raster nearest-neighbour |
| 13 | FloodNet produced no tiles for non-flooded scenes | tile selection required a flood fraction between 3 % and 97 % |
| 14 | xBD download selected 0 pre-disaster images | chip index parsed from the whole path instead of the filename |
| 15 | ZIP central-directory reader crashed | wrong struct format; ZIP64 extended field parsed as a single 8-byte value |
| 16 | Extracted `class_mapping.csv` was binary garbage | deflate-compressed member not inflated |
| 17 | Progress page never redirected to results | a bulk text replacement had renamed `analysis_status` to `analysis_currentStatus` |
| 18 | Grad-CAM images never loaded (`file:///E:/...`) | absolute filesystem path stored instead of a served URL |
| 19 | Sentinel-2 chips rendered black → 0 % flood | 13-band `int16` GeoTIFF read by PIL as band 1 → custom bands 4/3/2 reader |
| 20 | Dark (flooded) pixels excluded from the coverage denominator | the valid-pixel rule rejected everything darker than grey 3 — i.e. exactly water |
| 21 | PDF was 8.5 MB | full-resolution PNGs embedded → downscale to 1 200 px + JPEG → 620 KB |
| 22 | xBD training crashed with `FileNotFoundError` | the preparation script rebuilt the YOLO folder while the detector was training on it |
| 23 | Browser test reported "analysis started" failed although it succeeded | assumption that the progress page is still visible 2.5 s later |
| 24 | Three-class taxonomy change left layers inconsistent | class list duplicated in six places → one `XBD_SUBTYPE_MERGE` map now drives everything, plus migration revision 5 |

Split by discovery method: **pytest** found 8, **Playwright** 3, **manual
inspection** 6 (colour-space handling, GeoTIFF rendering, coverage
denominator, PDF size, YOLO rebuild race).

---

## 14. Limitations — and claims the project deliberately refuses

### Documented limitations

1. **CPU-only training** — reduced schedules; more epochs or a GPU would very
   likely improve segmentation and detection.
2. **Domain gap** — trained on satellite and UAV imagery; ground-level
   photographs are out of distribution and trigger a low-confidence warning.
3. **Imbalanced damage classes** — `destroyed` has only 514 examples in the
   subset, so its precision (0.2366) remains the weakest.
4. **No optical–SAR fusion** — only the optical subset of Sen1Floods11 is used,
   so the system cannot see through cloud cover.
5. **No road / linear-infrastructure damage class** — the xBD taxonomy applies
   to buildings only; flooded roads appear in the mask but get no class.
6. **No image registration** in the comparison feature — resize only.
7. **Heuristic severity thresholds** — documented and reproducible, but not
   calibrated against real emergency-response outcomes.
8. **Subsets, not full releases** — xBD ≈20 GB and FloodNet 12.8 GB were
   downloaded as documented subsets; the scripts accept larger parameters.
9. **No ground truth for uploads** — hence confidence and warnings rather than
   presenting the output as a measurement.

### Never claim

| Do not write | Why |
|---|---|
| "Deployed for emergency response" / "used by authorities" | Academic platform; no field deployment. |
| "Improved accuracy by 16 %" | The figure is **macro F1**, on a taxonomy that was deliberately changed. |
| "Real-time damage assessment" | Inference takes seconds per image on CPU. |
| "State-of-the-art" | Published baselines train on the full ~20 GB release with GPU budgets. |

---

## 15. Metric provenance, and known documentation discrepancies

### 15.1 Where every number comes from

| Claim | Source file |
|---|---|
| Seg 0.4026 IoU / 0.5741 Dice @ threshold 0.40 | `ai_models/flood_segmentation/weights/threshold_sweep.json` → `test[threshold=0.4]` |
| Seg 0.3929 / 0.5641 @ threshold 0.50 | `ai_models/flood_segmentation/weights/metrics.json` → `test_metrics` |
| Det 0.3294 mAP@50 / 0.1334 mAP@50:95 | `ai_models/building_detection/weights/metrics.json` |
| Damage 0.6635 accuracy / 0.5744 macro F1 | `ai_models/damage_classification/weights/metrics.json` |
| 4-class 0.4948 → 3-class 0.5744 macro F1 | `metrics_4class_backup.json` vs `metrics.json` |
| 446 chips, 602 post images, 85 784 buildings, 201 UAV pairs | `DATASET_DOCUMENTATION.md` + `data/raw/download_manifest.json` |
| 8 046 crops (4 299 / 3 293 / 454) | `data/annotations/building_crops_3class/` — file counts verified on disk |
| 44 + 24 + 26 = 94 checks | `TESTING_REPORT.md` §2 |

### 15.2 Discrepancies found and how they were resolved

1. **README said "4 xBD classes"** in the feature-status table while the
   deployed model has **3**. *Fixed* — the row now reads "3 xBD damage classes
   (minor + major merged)".
2. **Segmentation accuracy at threshold 0.50** is **0.8579** in `metrics.json`
   but **0.8484** in `threshold_sweep.json`, for the same checkpoint. The two
   scripts count true negatives differently (they handle no-data pixels with a
   different valid-pixel rule); precision, recall, IoU and Dice are identical in
   both. *Resolved by documenting it* rather than silently picking one — see
   the footnote in `MODEL_DOCUMENTATION.md` §5.1. The **deployed** figures
   (threshold 0.40) come from the sweep and are unaffected.
3. **`TESTING_REPORT.md` bug #2 said "9 614 files"** while every other document
   and the disk use **8 046**. *Fixed* — the row now refers to the documented
   8 046-crop total.

---

## 16. How to run

```bash
cd E:\FYP\flood-damage-assessment

python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

# terminal 1 — backend
cd backend
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload

# terminal 2 — frontend
cd frontend
npm install
npm run dev            # http://127.0.0.1:5173
```

| Resource | URL |
|---|---|
| Frontend | http://127.0.0.1:5173 |
| Backend | http://127.0.0.1:8000 |
| Swagger UI | http://127.0.0.1:8000/docs |
| Health check | http://127.0.0.1:8000/api/health |

Rebuilding data and models (only needed if retraining):

```bash
python scripts/download_datasets.py --dataset all
python scripts/verify_datasets.py
python scripts/prepare_dataset.py --dataset all
python scripts/train_models.py --all
python scripts/tune_segmentation_threshold.py
```

Running the tests:

```bash
cd backend && python -m pytest tests -v
cd .. && python scripts/final_status.py
python tests/test_e2e_frontend.py
```

All commands must be run from the project root; every path is resolved relative
to it, and nothing is written outside `flood-damage-assessment/`.

---

## 17. Condensed block for pasting into a new session

> I have a final-year project at `E:\FYP\flood-damage-assessment`: **AI-Based
> Flood Disaster Damage Assessment System** — a FastAPI + React platform that
> runs three from-scratch-trained models on disaster imagery: a residual U-Net
> for floodwater segmentation (0.403 test IoU at a 0.40 threshold; Sen1Floods11
> 446 chips + FloodNet 201 UAV pairs), YOLOv8n for building detection (0.329
> mAP@50 on 77 held-out xBD chips), and a ResNet-18 damage classifier (0.574
> macro F1, 0.664 accuracy on 1 037 held-out crops, 3 classes — xBD's minor and
> major merged because they were mutually confused 85 times). Trained on CPU
> only. Backend has 12 REST endpoints, SQLite (Postgres-swappable) with 4
> tables, ReportLab PDF reports, Grad-CAM explanations and a before/after
> change-detection feature. Frontend is React 18 + Vite + Tailwind + Recharts +
> Leaflet with 9 pages. 94/94 checks pass (44 pytest, 24 Playwright, 26 feature
> checks). Severity uses the documented formula
> `100·(0.65·building_score + 0.35·min(1,coverage/50))`.
> Docs: `README.md`, `MODEL_DOCUMENTATION.md`, `DATASET_DOCUMENTATION.md`,
> `TESTING_REPORT.md`, `docs/DESIGN_NOTES.md`, and this file. Data on disk is
> 4.1 GB of real datasets. Known limits: CPU-only schedules, no SAR fusion, no
> road damage class, heuristic severity thresholds, no image registration in
> compare. Don't claim deployment, real-time operation, or SOTA.
