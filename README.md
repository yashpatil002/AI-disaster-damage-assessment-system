# AI-Based Flood Disaster Damage Assessment System

A production-quality, full-stack research platform that analyses imagery of
flood-affected areas and estimates the extent of flooding and the damage
sustained by buildings.

The system is **genuinely AI-powered**. It combines three models that were
trained from scratch on real, publicly released disaster datasets:

| Task | Model | Training data | Framework |
|---|---|---|---|
| Floodwater segmentation | Residual **U-Net** (`FloodUNet`) | **Sen1Floods11** hand-labelled flood maps (446 real Sentinel-2 chips) + **FloodNet** UAV imagery (201 real image/mask pairs) | PyTorch |
| Building detection | **YOLOv8n** | **xBD / xView2** building polygons (602 real post-disaster chips) | Ultralytics |
| Building damage classification | **ResNet-18** | **xBD / xView2** building crops, xBD minor + major merged into *Moderate damage* (8 046 real crops) | PyTorch / torchvision |

There are **no synthetic images, no random predictions, no hard-coded results
and no fake confidence scores** anywhere in the pipeline. Every number shown
in the UI, the database and the PDF report comes from an actual model forward
pass.

---

## Table of contents

1. [Feature overview](#feature-overview)
2. [Project structure](#project-structure)
3. [Installation](#installation)
4. [Downloading the real datasets](#downloading-the-real-datasets)
5. [Preparing the datasets](#preparing-the-datasets)
6. [Training the models](#training-the-models)
7. [Running the application](#running-the-application)
8. [API reference](#api-reference)
9. [Database](#database)
10. [Severity methodology](#severity-methodology)
11. [Testing](#testing)
12. [Troubleshooting](#troubleshooting)
13. [Documentation index](#documentation-index)

---

## Feature overview

* **Upload & validation** — drag-and-drop upload with extension, MIME-type,
  size (25 MB) and pixel-dimension validation; corrupt files are rejected.
* **Floodwater segmentation** — binary water mask, overlay visualisation and
  `Flood Coverage (%) = Floodwater Pixels / Valid Analysed Pixels × 100`,
  where no-data pixels are excluded from the denominator.
* **Building detection** — bounding boxes with genuine detector confidence.
* **Road / linear-infrastructure damage** — *not classified*: the xBD damage
  taxonomy that the classifier is trained on applies to buildings only. Flooded
  roads appear in the floodwater mask but carry no separate damage class.
* **Building damage classification** — three damage classes with per-building
  softmax probabilities: **No damage**, **Moderate damage** and **Destroyed**.
  The two middle xBD subtypes (`minor-damage` + `major-damage`) are merged
  into `moderate-damage` because they are confused with each other far more
  often than with any other class; the original subtypes are preserved
  verbatim in the dataset.
* **Damage severity assessment** — transparent, documented rule (see below),
  reported separately from the per-building classes.
* **Confidence & uncertainty** — real model confidences; a warning is raised
  when the models are not confident, instead of presenting unreliable output
  as fact.
* **Before/after comparison** — change map, newly-flooded area, building count
  change and the full post-disaster analysis (severity, damage breakdown,
  confidence, recommendations) with before/after deltas. Comparisons are
  analysed on the page and are not stored in assessment history.
* **Geographical map** — Leaflet map with severity-coloured markers for
  assessments that have user-supplied coordinates, plus a three-category
  severity filter (Low / Moderate / High, with Severe grouped under High).
* **Dashboard** — summary cards, three-category severity distribution
  (Low / Moderate / High, with Severe grouped under High), building damage
  breakdown, flood-coverage chart and historical trend, all computed from the
  database, with a proper empty state when there is no data.
* **PDF reports** — professional, downloadable, multi-section assessment
  report including the images, the measured metrics and the limitations.
* **Assessment history** — searchable / filterable table with deletion that
  also removes the stored image, the generated artefacts and the reports.
* **AI explainability** — segmentation overlays, colour-coded detection boxes,
  a Gaussian-blurred damage heatmap and a binary mask.

---

## Project structure

```
FYP/flood-damage-assessment/
├── frontend/                     React 18 + Vite + Tailwind + Recharts + Leaflet
│   ├── src/
│   │   ├── components/           Dropzone, image viewer, badges, toasts, charts helpers
│   │   ├── pages/                Dashboard, NewAssessment, ImageAnalysis,
│   │   │                         AssessmentResults, Compare, MapPage, History,
│   │   │                         Reports, About
│   │   ├── layouts/              MainLayout, Sidebar, Topbar
│   │   ├── services/api.js       Central API client
│   │   └── App.jsx               Routes
│   ├── package.json
│   └── vite.config.js
├── backend/                      FastAPI application
│   ├── app/
│   │   ├── api/routes/           assessments, dashboard, reports, compare, health
│   │   ├── models/               Assessment, Detection, Report (SQLAlchemy ORM)
│   │   ├── schemas/              Pydantic request/response models + mappers
│   │   ├── database/             Engine/session + versioned schema migrations
│   │   ├── services/             assessment, analysis, dashboard, report services
│   │   ├── core/                 Config, logging, security, exceptions
│   │   └── main.py               Application entry point
│   ├── tests/                    pytest suite (API, AI layer, end-to-end)
│   └── requirements.txt
├── ai_models/
│   ├── flood_segmentation/       U-Net architecture + training script + weights
│   ├── building_detection/       YOLOv8 training script + weights
│   ├── damage_classification/    ResNet-18 architecture + training script + weights
│   ├── preprocessing/            Shared image utilities
│   ├── training/                 (shared training helpers)
│   ├── visualization.py          Overlay / heatmap / change-map rendering
│   └── inference.py              Unified inference pipeline
├── data/
│   ├── raw/                      Downloaded real datasets (git-ignored)
│   ├── processed/                Dataset summaries produced by the scripts
│   ├── annotations/              YOLO labels + building crops
│   ├── train/ validation/ test/  Prepared segmentation tiles
│   └── README.md
├── storage/
│   ├── uploads/                  Uploaded images
│   ├── results/                  Generated masks, overlays, heatmaps
│   ├── reports/                  Generated PDF reports
│   └── logs/                     Application + training logs
├── scripts/
│   ├── download_datasets.py      Fetches the real datasets
│   ├── prepare_dataset.py        Converts them into training-ready data
│   ├── verify_datasets.py        Verifies what is actually on disk
│   └── train_models.py           Trains all three models
├── docs/                         Additional design notes
├── tests/                        Frontend / end-to-end test scripts
├── README.md
├── DATASET_DOCUMENTATION.md
├── MODEL_DOCUMENTATION.md
├── TESTING_REPORT.md
├── requirements.txt
├── .env.example
└── .gitignore
```

---

## Installation

### Prerequisites

* **Python 3.10+** (tested on 3.11)
* **Node.js 18+** (tested on 24)
* ~6 GB of free disk space for the datasets and model weights
* Internet access for the first dataset download

### 1. Backend

```bash
cd FYP/flood-damage-assessment

python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux / macOS
# source .venv/bin/activate

pip install -r requirements.txt
```

> **CPU-only machines are fully supported.** The models are small enough to
> train and run on CPU; the scripts automatically fall back to CPU when no
> CUDA device is present.

### 2. Frontend

```bash
cd FYP/flood-damage-assessment/frontend
npm install
```

### 3. Configuration (optional)

```bash
cp .env.example .env       # Windows: copy .env.example .env
```

Edit `.env` if you want to change the database URL, the upload limit, the CORS
origins or the model weight locations. **Never commit `.env`** — it is listed
in `.gitignore`.

---

## Downloading the real datasets

```bash
cd FYP/flood-damage-assessment
python scripts/download_datasets.py --dataset all
```

This downloads:

| Dataset | Mirror | Size | Notes |
|---|---|---|---|
| Sen1Floods11 | `huggingface.co/datasets/KozaMateusz/sen1floods11` | ~1.0 GB | complete hand-labelled subset |
| xBD / xView2 | `huggingface.co/datasets/aryananand/xBD` | ~1.4 GB | documented, event-stratified subset |
| FloodNet | `huggingface.co/datasets/torchgeo/floodnet` | ~1.1 GB | fetched member-by-member from the 12.8 GB zip via HTTP range requests |

The scripts are resumable and idempotent. After the download, verify what is
actually on disk:

```bash
python scripts/verify_datasets.py
```

This writes `data/raw/download_manifest.json` with the real file counts.

---

## Preparing the datasets

```bash
python scripts/prepare_dataset.py --dataset all
```

This produces:

* `data/{train,validation,test}/flood/*.jpg` + `_mask.png` + `_valid.png` —
  256 × 256 Sen1Floods11 tiles with a flood mask and a valid-pixel mask.
* `data/annotations/xbd_yolo/{train,validation,test}/{images,labels}` — a
  YOLO-format dataset built from the xBD building polygons.
* `data/annotations/building_crops/<damage-class>/*.jpg` — 96 × 96 building
  crops labelled with the original xBD damage subtype.

---

## Training the models

```bash
python scripts/train_models.py --all
```

The segmentation decision threshold is a hyper-parameter of the deployed
pipeline, so it is selected on the **validation** split:

```bash
python scripts/tune_segmentation_threshold.py
```

This script sweeps the threshold, picks the value with the best validation
IoU (0.40 for the delivered model) and records the sweep in
`ai_models/flood_segmentation/weights/threshold_sweep.json`. The test split
is only *reported*, never used for the selection.

or stage by stage:

```bash
python ai_models/flood_segmentation/train.py  --epochs 18 --batch-size 8
python ai_models/damage_classification/train.py --epochs 8 --batch-size 32
python ai_models/building_detection/train.py   --epochs 35 --batch-size 8
```

Each stage writes its weights and a `metrics.json` with the **measured**
metrics to `ai_models/<task>/weights/`. The API surfaces these metrics in the
results page, the "About" page and the PDF report.

> **No GPU?** Use `--device cpu`, reduce `--epochs`, and lower
> `--batch-size`. Transfer learning is used for the damage classifier
> (ImageNet-pretrained ResNet-18), so CPU training is practical.

---

## Running the application

### Terminal 1 — backend

```bash
cd FYP/flood-damage-assessment/backend
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

### Terminal 2 — frontend

```bash
cd FYP/flood-damage-assessment/frontend
npm run dev
```

### URLs

| Resource | URL |
|---|---|
| Frontend application | <http://127.0.0.1:5173> |
| Backend API | <http://127.0.0.1:8000> |
| Interactive API docs (Swagger UI) | <http://127.0.0.1:8000/docs> |
| ReDoc | <http://127.0.0.1:8000/redoc> |
| Health check | <http://127.0.0.1:8000/api/health> |
| OpenAPI schema | <http://127.0.0.1:8000/openapi.json> |

The Vite dev server proxies `/api` and `/files` to the backend, so no CORS
configuration is required during development.

### Production build of the frontend

```bash
cd FYP/flood-damage-assessment/frontend
npm run build          # outputs frontend/dist
npm run preview        # serves the build on http://127.0.0.1:4173
```

### Key file locations

| Item | Path |
|---|---|
| Database (SQLite) | `storage/flood_damage.db` |
| Raw datasets | `data/raw/{sen1floods11,xbd,floodnet}` |
| Prepared training data | `data/{train,validation,test}`, `data/annotations` |
| Flood segmentation weights | `ai_models/flood_segmentation/weights/flood_unet.pt` |
| Building detection weights | `ai_models/building_detection/weights/building_yolov8n.pt` |
| Damage classifier weights | `ai_models/damage_classification/weights/damage_resnet18.pt` |
| Uploaded images | `storage/uploads` |
| Generated visualisations | `storage/results/<assessment_id>` |
| PDF reports | `storage/reports` |
| Application logs | `storage/logs/app.log` |

---

## API reference

| Method | Endpoint | Purpose |
|---|---|---|
| `POST` | `/api/assessments/upload` | Upload an image (multipart `file`) |
| `POST` | `/api/assessments/analyze` | Run the AI assessment (`assessment_id`, optional `latitude`/`longitude`/`location_label`, optional `synchronous`) |
| `GET` | `/api/assessments` | List assessments (`severity`, `status`, `search`, `limit`, `offset`) |
| `GET` | `/api/assessments/{id}` | Full assessment with detections, artefacts and metrics |
| `DELETE` | `/api/assessments/{id}` | Delete the assessment, its rows and its files |
| `GET` | `/api/dashboard/stats` | Aggregated dashboard statistics |
| `POST` | `/api/assessments/compare` | Before/after comparison (multipart `pre_image`, `post_image`) |
| `POST` | `/api/reports/generate/{id}` | Generate the PDF report |
| `GET` | `/api/reports` | List generated reports |
| `GET` | `/api/reports/{id}/download` | Download the PDF report |
| `GET` | `/api/health` | Service health, DB status and model-availability |
| `GET` | `/files/<path>` | Static access to uploads, results and reports |

Example:

```bash
# 1. upload
curl -X POST http://127.0.0.1:8000/api/assessments/upload \
     -F "file=@data/raw/xbd/train/images/midwest-flooding_00000000_post_disaster.png"

# 2. analyse
curl -X POST http://127.0.0.1:8000/api/assessments/analyze \
     -H "Content-Type: application/json" \
     -d '{"assessment_id": 1, "latitude": 29.76, "longitude": -95.36, "synchronous": true}'

# 3. fetch the result
curl http://127.0.0.1:8000/api/assessments/1

# 4. generate + download the report
curl -X POST http://127.0.0.1:8000/api/reports/generate/1
curl -o report.pdf http://127.0.0.1:8000/api/reports/1/download
```

---

## Database

SQLite by default (file `storage/flood_damage.db`), designed so that
PostgreSQL can be used by changing one environment variable:

```bash
DATABASE_URL=postgresql+psycopg://user:password@localhost:5432/flood
```

Tables:

* **`assessments`** — id, reference code, file information, upload date,
  severity, severity score, flood coverage, building counts, analysis status,
  progress, error message, optional latitude/longitude/label, artefact paths,
  model confidence, uncertainty note, recommendations, model info, statistics.
* **`detections`** — id, assessment id, object type, damage category,
  confidence, detection confidence, damage confidence, damage probabilities,
  bounding box, area, flood-exposure flag and ratio.
* **`reports`** — id, assessment id, filename, path, size, generation
  timestamp.
* **`schema_migrations`** — applied schema revisions.

Schema creation and migration are handled by
`backend/app/database/init_db.py`, which records every applied revision and
is safe to run on every start-up. Image binaries are **never** stored in the
database; only file paths are.

---

## Severity methodology

The overall severity is a transparent, reproducible rule — not a black box:

```
building_score = (1.00 * destroyed + 0.45 * moderate) / buildings
flood_score    = min(1, flood_coverage_pct / 50)
severity_score = 100 * (0.65 * building_score + 0.35 * flood_score)

score < 12   -> Low
score < 32   -> Moderate
score < 60   -> High
otherwise    -> Severe
```

Important: **a building is never labelled "destroyed" merely because it is
surrounded by floodwater.** The damage class always comes from the trained
damage classifier; flood proximity is reported separately as *flood exposure*.

---

## Testing

```bash
# Backend (API, AI layer and end-to-end workflow)
cd FYP/flood-damage-assessment/backend
python -m pytest tests -v

# Frontend end-to-end (requires Playwright + Chromium)
cd FYP/flood-damage-assessment
python tests/test_e2e_frontend.py
```

See `TESTING_REPORT.md` for the recorded results.

---

## Known limitations

* The damage taxonomy applies to **buildings only**; roads and other linear
  infrastructure are not given a damage class.
* Flood coverage is a **pixel percentage of the analysed scene**; it is never
  converted to square kilometres because the imagery is not georeferenced.
* The models were trained on satellite imagery (Sen1Floods11, xBD) and UAV
  imagery (FloodNet). Ground-level photographs are out of distribution and
  trigger a low-confidence warning.
* The before/after comparison aligns the two images by resizing only; no
  geometric registration is performed.
* All outputs are **preliminary decision support**, not certified emergency
  instructions.

See `MODEL_DOCUMENTATION.md` §11 and `TESTING_REPORT.md` §6 for the full list.

---

## Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `ModelUnavailableError` on analysis | the weights have not been trained yet | run `python scripts/train_models.py --all` |
| `Flood segmentation weights not found` | wrong working directory | run every command from `FYP/flood-damage-assessment` |
| Frontend shows "Cannot reach the backend" | backend not running / wrong port | start `uvicorn app.main:app --port 8000` and check `/api/health` |
| Upload rejected with 415 | unsupported extension | use JPEG, PNG, TIFF or WEBP |
| Upload rejected with 422 | file > 25 MB or smaller than 32 × 32 px | resize the image or raise `MAX_UPLOAD_MB` |
| Dataset download stalls | slow mirror | re-run the download script — it resumes; optionally export `HF_TOKEN` |
| `Model not found: yolov8n.pt` | first YOLO run needs the base checkpoint | the training script downloads it automatically; a network connection is required once |

---

## Feature status

Every row below was produced by `scripts/final_status.py`, which exercises the
feature against the running system. The complete output is in
`docs/final_status.json` and in `TESTING_REPORT.md` §2.3.

| Feature | Status | Verified by |
|---|---|---|
| Image upload with format / size / dimension validation | PASS | `test_upload_*` (5 API tests) |
| Floodwater segmentation + flood coverage % | PASS | `test_full_analysis_on_real_dataset_image` |
| Building detection with confidence scores | PASS | `test_full_analysis_on_real_dataset_image` |
| Building damage classification (3 classes: no-damage / moderate / destroyed) | PASS | `test_full_analysis_on_real_dataset_image` |
| Overall damage severity with documented rules | PASS | `test_severity_*` (3 rule tests) |
| Model confidence & uncertainty warnings | PASS | `test_full_analysis_on_real_dataset_image` |
| Annotated image, segmentation overlay, heatmap, mask | PASS | `test_full_analysis_on_real_dataset_image` |
| Grad-CAM model explanations | PASS | `final_status.py` |
| Damage statistics & charts | PASS | Playwright *results shows damage breakdown chart* |
| PDF report generation and download | PASS | `test_report_*` + Playwright download |
| Database persistence (assessments / detections / reports) | PASS | `test_complete_workflow` |
| Assessment history, search, filtering, deletion | PASS | Playwright *history lists the assessment* |
| Geographical map with severity markers | PASS | Playwright *map renders* |
| Before / after comparison | PASS | `test_before_after_comparison_on_real_pair` |
| Dashboard statistics from the database | PASS | `test_dashboard_counts_match_database` |
| Empty states instead of fabricated data | PASS | Playwright *dashboard loads* |
| Real datasets downloaded and documented | PASS | `scripts/verify_datasets.py` |
| Trained model weights with measured metrics | PASS | `ai_models/*/weights/metrics.json` |

**26 / 26 automated feature checks PASS, 44 / 44 pytest tests PASS,
24 / 24 browser end-to-end checks PASS.**

### Measured model performance (held-out test splits)

| Model | Metric | Value |
|---|---|---|
| FloodUNet (segmentation) | IoU / Dice / F1 | **0.403 / 0.574 / 0.574** |
| FloodUNet (segmentation) | Precision / Recall / Accuracy | 0.577 / 0.571 / 0.843 |
| YOLOv8n (detection) | mAP@50 / mAP@50:95 | **0.329 / 0.133** |
| YOLOv8n (detection) | Precision / Recall | 0.490 / 0.340 |
| ResNet-18 (damage, 3 classes) | Accuracy / macro F1 | **0.664 / 0.574** |
| ResNet-18 (damage, 3 classes) | F1 per class (no / moderate / destroyed) | 0.736 / **0.643** / 0.344 |

The segmentation decision threshold (0.40) was selected on the *validation*
split; the test split was only used for reporting.

---

## Documentation index

| Document | Contents |
|---|---|
| `PROJECT_SUMMARY.md` | **A-to-Z handoff summary** — the whole system in one file, with every number traced to its source |
| `README.md` | This file — installation and execution |
| `DATASET_DOCUMENTATION.md` | Datasets, licences, real download counts, preprocessing, splits, limitations |
| `MODEL_DOCUMENTATION.md` | Architectures, training recipes, measured metrics, severity rules |
| `TESTING_REPORT.md` | Test inventory, results, bugs found and fixed, remaining limitations |

---

## Licence & ethics

This is an academic project. The datasets remain under their own licences
(see `DATASET_DOCUMENTATION.md`). The system produces **preliminary
decision-support output**, not certified emergency instructions; it must not
be used as the sole basis for life-safety decisions.
