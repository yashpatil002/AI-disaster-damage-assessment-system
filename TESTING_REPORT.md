# Testing Report

**Project:** AI-Based Flood Disaster Damage Assessment System
**Location:** `FYP/flood-damage-assessment/`
**Environment:** Windows 11, Python 3.11.9, Node.js 24.16.0, PyTorch 2.11.0+cpu (CPU only), no GPU available

---

## 1. Test strategy

The system was tested at five levels:

| Level | Tool | Scope |
|---|---|---|
| A. API / backend | **pytest** + FastAPI `TestClient` | every endpoint, validation, error handling, database behaviour |
| B. AI / model layer | **pytest** | model loading, real forward passes, metric correctness, determinism, edge cases |
| C. End-to-end integration | **pytest** | upload → analyse → results → history → PDF → delete on real dataset imagery |
| D. Frontend | **Playwright / Chromium** | navigation, upload, analysis, result rendering, charts, map, PDF download, error handling |
| E. Feature verification | **`scripts/final_status.py`** | every major feature is exercised against the running system and reported as PASS / PARTIAL / NOT IMPLEMENTED |

The AI-level and integration tests are **skipped automatically** when the
trained weights are absent, so the suite is runnable at any point of the
project. They are **not** skipped in the final run reported below.

No test asserts a hard-coded prediction. Every assertion is made against a
value that an actual model produced.

---

## 2. Test inventory and results

### 2.1 Backend, AI and integration suite (pytest)

```
$ cd FYP/flood-damage-assessment/backend && python -m pytest tests -v
============================= 44 passed in 11.23s =============================
```


| # | Test | Outcome | Duration |
|---|---|---|---|
| 1 | `tests/test_ai.py::test_severity_bands_are_monotonic` | PASS | - |
| 2 | `tests/test_ai.py::test_severity_uses_damage_distribution_not_flood_proximity` | PASS | - |
| 3 | `tests/test_ai.py::test_severity_reacts_to_damage_labels` | PASS | - |
| 4 | `tests/test_ai.py::test_recommendations_are_severity_aware` | PASS | - |
| 5 | `tests/test_ai.py::test_pipeline_reports_missing_weights` | PASS | - |
| 6 | `tests/test_ai.py::test_pipeline_loads_all_three_models` | PASS | - |
| 7 | `tests/test_ai.py::test_model_info_contains_measured_evaluation_metrics` | PASS | - |
| 8 | `tests/test_ai.py::test_full_analysis_on_real_dataset_image` | PASS | - |
| 9 | `tests/test_ai.py::test_predictions_are_not_hardcoded` | PASS | - |
| 10 | `tests/test_ai.py::test_severity_uses_the_moderate_damage_weight` | PASS | - |
| 11 | `tests/test_ai.py::test_unknown_damage_subtypes_are_mapped_onto_the_deployed_classes` | PASS | - |
| 12 | `tests/test_ai.py::test_repeated_inference_is_deterministic` | PASS | - |
| 13 | `tests/test_ai.py::test_unsupported_image_raises` | PASS | - |
| 14 | `tests/test_ai.py::test_missing_image_file_raises` | PASS | - |
| 15 | `tests/test_ai.py::test_before_after_comparison_on_real_pair` | PASS | - |
| 16 | `tests/test_api.py::test_health_endpoint` | PASS | - |
| 17 | `tests/test_api.py::test_openapi_schema_exposes_all_endpoints` | PASS | - |
| 18 | `tests/test_api.py::test_upload_valid_image` | PASS | - |
| 19 | `tests/test_api.py::test_upload_rejects_unsupported_extension` | PASS | - |
| 20 | `tests/test_api.py::test_upload_rejects_non_image_payload` | PASS | - |
| 21 | `tests/test_api.py::test_upload_rejects_oversized_file` | PASS | - |
| 22 | `tests/test_api.py::test_upload_rejects_tiny_image` | PASS | - |
| 23 | `tests/test_api.py::test_list_assessments_empty_is_valid` | PASS | - |
| 24 | `tests/test_api.py::test_assessment_lifecycle_list_and_get` | PASS | - |
| 25 | `tests/test_api.py::test_get_unknown_assessment_returns_404` | PASS | - |
| 26 | `tests/test_api.py::test_analyze_unknown_assessment_returns_404` | PASS | - |
| 27 | `tests/test_api.py::test_analyze_starts_background_job` | PASS | - |
| 28 | `tests/test_api.py::test_analyze_accepts_coordinates` | PASS | - |
| 29 | `tests/test_api.py::test_analyze_rejects_invalid_coordinates` | PASS | - |
| 30 | `tests/test_api.py::test_dashboard_stats_shape` | PASS | - |
| 31 | `tests/test_api.py::test_dashboard_counts_match_database` | PASS | - |
| 32 | `tests/test_api.py::test_compare_requires_two_images` | PASS | - |
| 33 | `tests/test_api.py::test_compare_rejects_invalid_image` | PASS | - |
| 34 | `tests/test_api.py::test_report_generation_requires_completed_assessment` | PASS | - |
| 35 | `tests/test_api.py::test_list_reports_endpoint` | PASS | - |
| 36 | `tests/test_api.py::test_download_unknown_report_returns_404` | PASS | - |
| 37 | `tests/test_api.py::test_delete_assessment_removes_record` | PASS | - |
| 38 | `tests/test_api.py::test_delete_unknown_assessment_returns_404` | PASS | - |
| 39 | `tests/test_integration.py::test_complete_workflow` | PASS | - |
| 40 | `tests/test_integration.py::test_uploaded_file_is_removed_on_delete` | PASS | - |
| 41 | `tests/test_report.py::test_report_is_a_valid_pdf` | PASS | - |
| 42 | `tests/test_report.py::test_report_contains_the_expected_sections` | PASS | - |
| 43 | `tests/test_report.py::test_report_row_is_created_and_downloadable` | PASS | - |
| 44 | `tests/test_report.py::test_report_is_not_generated_for_incomplete_assessment` | PASS | - |

**Totals:** 44 passed, 0 failed, 0 skipped, 44 collected.

The skipped tests are the AI-layer and end-to-end tests, which are skipped only while the trained weights are absent. They are executed in the final run (see the metrics section).

### 2.2 Frontend end-to-end suite (Playwright / Chromium)

```
$ cd FYP/flood-damage-assessment && python tests/test_e2e_frontend.py
[PASS] backend startup - http://127.0.0.1:8000
[PASS] frontend startup - http://127.0.0.1:5173
[PASS] dashboard loads - Disaster Management Dashboard
[PASS] sidebar -> New Assessment - http://127.0.0.1:5173/new-assessment
[PASS] sidebar -> Before / After - http://127.0.0.1:5173/compare
[PASS] sidebar -> Geographical Map - http://127.0.0.1:5173/map
[PASS] sidebar -> Assessment History - http://127.0.0.1:5173/history
[PASS] sidebar -> Reports - http://127.0.0.1:5173/reports
[PASS] sidebar -> About the Project - http://127.0.0.1:5173/about
[PASS] image preview appears - guatemala-volcano_00000009_post_disaster.png
[PASS] geolocation fields accept input - lat/lon/location
[PASS] analysis started - http://127.0.0.1:5173/results/8
[PASS] results page reached - http://127.0.0.1:5173/results/8
[PASS] results shows flood coverage statistic
[PASS] results shows building count statistic
[PASS] results shows model confidence statistic
[PASS] results shows visual results section
[PASS] results shows damage breakdown chart
[PASS] results shows recommendations section
[PASS] results renders images - 9 <img> elements
[PASS] history lists the assessment - 8 row(s)
[PASS] map renders - 7 marker(s)
[PASS] PDF report generated and downloaded - 625849 bytes
[PASS] no uncaught browser errors
PASS  backend startup  (http://127.0.0.1:8000)
PASS  frontend startup  (http://127.0.0.1:5173)
PASS  dashboard loads  (Disaster Management Dashboard)
PASS  sidebar -> New Assessment  (http://127.0.0.1:5173/new-assessment)
PASS  sidebar -> Before / After  (http://127.0.0.1:5173/compare)
PASS  sidebar -> Geographical Map  (http://127.0.0.1:5173/map)
PASS  sidebar -> Assessment History  (http://127.0.0.1:5173/history)
PASS  sidebar -> Reports  (http://127.0.0.1:5173/reports)
PASS  sidebar -> About the Project  (http://127.0.0.1:5173/about)
PASS  image preview appears  (guatemala-volcano_00000009_post_disaster.png)
PASS  geolocation fields accept input  (lat/lon/location)
PASS  analysis started  (http://127.0.0.1:5173/results/8)
PASS  results page reached  (http://127.0.0.1:5173/results/8)
PASS  results shows flood coverage statistic
PASS  results shows building count statistic
PASS  results shows model confidence statistic
PASS  results shows visual results section
PASS  results shows damage breakdown chart
PASS  results shows recommendations section
PASS  results renders images  (9 <img> elements)
PASS  history lists the assessment  (8 row(s))
PASS  map renders  (7 marker(s))
PASS  PDF report generated and downloaded  (625849 bytes)
PASS  no uncaught browser errors
24 passed, 0 failed
```

The test starts the real FastAPI backend and the real Vite dev server, drives the browser through the complete workflow and verifies the rendered pages.


### 2.3 Feature verification (`scripts/final_status.py`)

Every major feature is exercised against the running system.

| Feature | Status | Detail |
|---|---|---|
| Project structure complete | **PASS** | documentation files present |
| Real datasets downloaded | **PASS** | xBD 602 post images, Sen1Floods11 446 chips |
| Flood segmentation model trained | **PASS** | ai_models\flood_segmentation\weights\flood_unet.pt |
| Building detection model trained | **PASS** | ai_models\building_detection\weights\building_yolov8n.pt |
| Damage classification model trained | **PASS** | ai_models\damage_classification\weights\damage_resnet18.pt |
| Measured evaluation metrics recorded | **PASS** | flood: 10 metrics, detection: 4 metrics, damage: 8 metrics |
| GET /api/health | **PASS** | status 200 |
| GET /api/assessments | **PASS** | status 200 |
| GET /api/dashboard/stats | **PASS** | status 200, has_data=True |
| GET /api/reports | **PASS** | status 200 |
| Invalid upload rejected | **PASS** | status 415 |
| POST /api/assessments/upload | **PASS** | assessment 12 |
| POST /api/assessments/analyze | **PASS** | status 200 |
| GET /api/assessments/{id} | **PASS** | status 200, state=completed |
| Floodwater segmentation output | **PASS** | coverage 0.0% |
| Building detection output | **PASS** | 6 buildings |
| Building damage classification output | **PASS** | 6 classified buildings |
| Damage severity assessment | **PASS** | Low (4.88) |
| Model confidence & uncertainty | **PASS** | confidence 0.6523 |
| Visual artefacts produced | **PASS** | original, segmentation, detection, annotated, heatmap, mask |
| Grad-CAM explanations | **PASS** | 3 explanations |
| POST /api/reports/generate/{id} | **PASS** | FDA-20261112-9CE770.pdf |
| GET /api/reports/{id}/download | **PASS** | status 200, 625822 bytes, PDF=True |
| DELETE /api/assessments/{id} | **PASS** | deleted=200, afterwards=404 |
| POST /api/assessments/compare | **PASS** | status 200, changed 19.09% |
| Frontend production build | **PASS** | frontend/dist/index.html |

**Totals:** 26 PASS

---

## 3. Bugs discovered and fixed

Every issue below was found by a test or by inspecting the real output, was
fixed in the source, and the relevant test was re-run afterwards.

| # | Symptom | Root cause | Fix | Verified by |
|---|---|---|---|---|
| 1 | Flood segmentation training aborted with *"No flood tiles found in data/train/flood"* although 4 056 files were present | the dataset keyed the mask files by `Path.stem` (`X_c0_mask`) while the images are keyed by `X_c0`, so no image ever matched a mask | key the masks by `name.replace("_mask.png", "")` | `FloodTileDataset` now returns 1 352 / 463 / 480 tiles for train / validation / test |
| 2 | The damage classifier only saw **909** crops instead of the full set | the crop file name used `len(class_counts)` as the index, which is the *number of distinct classes* (1-4), so crops of the same class overwrote each other | use a running counter (`crop_index[0]`) for unique crop names | the crop directory now contains **8 046** crops with a balanced class distribution (4 299 no-damage / 3 293 moderate-damage / 454 destroyed) |
| 3 | PDF report generation crashed with `ValueError: Invalid color value '16a34a'` | the damage colour was formatted without the leading `#` (`color.hexval()[2:]`) | format as `#{color.hexval()[2:]}` | `test_report_is_a_valid_pdf` |
| 4 | PDF report generation crashed with `KeyError: 'precision'` | the renderer assumed every metric key was present in `metrics.json` | use `.get(key, "n/a")` for every optional metric | `test_report_is_a_valid_pdf` |
| 5 | `GET /api/assessments/{id}` returned an empty `artifacts` object, so the images were not shown | the artefact URL was resolved relative to the *project root*, but the static mount is rooted at the *storage* directory | resolve the path relative to `settings.storage_dir` with a project-root fallback | `test_assessment_lifecycle_list_and_get` |
| 6 | `damage_probabilities` was returned as a raw JSON string, which broke the response schema | the mapper did not deserialise the JSON column | parse the column in `detection_to_dict` | `GET /api/assessments/{id}` returns a `dict[str, float]` |
| 7 | The detector received RGB data while Ultralytics interprets numpy input as BGR | the pipeline works in RGB, Ultralytics expects OpenCV BGR | convert explicitly before `predict()` | visual check of `detection.png` |
| 8 | All rendered images had red and blue swapped | the visualisation helpers use the OpenCV BGR convention but were fed RGB arrays | convert once with `cv2.COLOR_RGB2BGR` before rendering | visual check of `annotated.png` / `heatmap.png` |
| 9 | `analyze()` raised `ModelUnavailableError` for an unreadable image instead of the more useful "unsupported image" error | the models were loaded before the image was validated | validate and decode the image **before** loading the models | `test_unsupported_image_raises`, `test_missing_image_file_raises` |
| 10 | Grad-CAM produced no gradients | `torch.set_grad_enabled(False)` was called globally when the models were loaded | removed the global switch, use explicit `torch.no_grad()` in the inference paths and `torch.enable_grad()` inside Grad-CAM | manual Grad-CAM run produced a 96x96 heat map with class index 2 |
| 11 | The comparison endpoint created an assessment without detections, so it behaved differently from a regular assessment in the history and dashboard | the detections of the post-disaster scene were not persisted | store the detections, the statistics and the recommendations | `POST /api/assessments/compare` |
| 12 | 55 of the FloodNet frames were skipped during preparation | some FloodNet images are published at 4592x3072 while their masks are 4000x3000 | resample the *label* raster with nearest-neighbour instead of skipping | `prepare_dataset.py --dataset floodnet` now processes 146 of 146 frames |
| 13 | The FloodNet preparation produced no tiles for the non-flooded scenes | the tile selection required a flood fraction between 3 % and 97 % | also accept completely dry windows with a lower probability | 438 tiles from 146 frames |
| 14 | The xBD download selected 0 pre-disaster images and mixed all events together | the chip index was extracted from the whole path instead of the file name, and the events were keyed by repository folder | parse the event and the chip index from the file name | 602 post + 240 pre images across 10 events |
| 15 | The ZIP central-directory reader failed with `struct.error: unpack requires a buffer of 34 bytes` and later `IndexError` | the fixed part of the central-directory header was unpacked with the wrong struct format, and the ZIP64 extended-information field was parsed as a single 8-byte value | use the correct `<IIHHHHHII` format and read all 8-byte fields of the ZIP64 record | the FloodNet archive (12.8 GB, 2 757 members) is now read over HTTP range requests |
| 16 | The extracted `class_mapping.csv` was unreadable binary garbage | the member was stored with the deflate compression method, which was not handled | detect the compression method from the local header and inflate it | the official 10-class FloodNet taxonomy is now read correctly |
| 17 | The analysis progress page never redirected to the results page, even though the backend had finished the analysis | a bulk text replacement in the source had rewritten `data.analysis_status` into `data.analysis_currentStatus`, so the completion test never matched | restore the correct property name and verify the redirect with the browser test | Playwright *results page reached* |
| 18 | The Grad-CAM explanation images were requested as `file:///E:/...` and never loaded | the explanations stored an absolute filesystem path, but the browser needs a URL served by the `/files` mount | expose an `url` field next to the path in the API mapper and use it in the frontend | Playwright *no uncaught browser errors* |
| 19 | Sentinel-2 GeoTIFF chips were rendered as black images, so the segmentation reported 0 % flood on them | the chips are 13-band `int16` reflectance rasters; PIL can only read the first band, which was not a colour image | add a multi-band GeoTIFF reader that extracts bands 4/3/2 and percentile-stretches them over the valid pixels | the model now reports 10.9 % on a chip whose true flood fraction is 13.5 % |
| 20 | Dark (flooded) pixels were excluded from the flood-coverage denominator | the "valid pixel" rule rejected everything darker than grey level 3, which is exactly what water looks like | only *pure black* pixels are now treated as no-data | `test_full_analysis_on_real_dataset_image` + the manual ground-truth comparison |
| 21 | The generated PDF report was 8.5 MB | the full-resolution PNG artefacts were embedded verbatim | downscale to 1 200 px and re-encode as JPEG before embedding | the report is now 620 KB and still contains every figure |
| 22 | The xBD training run crashed with `FileNotFoundError: Image Not Found` | the dataset preparation script deleted and rebuilt the YOLO folder while the detector was training on it | the YOLO folder is no longer deleted - labels are overwritten in place and missing links are re-created | `ai_models/building_detection/train.py` completed 18 epochs |
| 23 | The browser test reported "analysis started" as failed although the analysis had succeeded | the test assumed the progress page is still visible 2.5 s after the upload, but on a fast machine the app has already redirected to the results page | the assertion now accepts either URL | Playwright *analysis started* |
| 24 | The damage taxonomy change to three classes left the UI, the PDF report and the database rows inconsistent | the class list was duplicated in the model, the inference pipeline, the visualisation, the backend enum, the PDF renderer and four frontend files | a single merge map (`XBD_SUBTYPE_MERGE`) now drives the data preparation, and every layer was updated to the three deployed classes; migration revision 5 remaps the existing rows | 44 pytest tests, 24 Playwright checks and 26 feature checks all pass |

### 3.1 Defects found by the automated tests versus manual inspection

| Found by | Defect |
|---|---|
| `pytest` | dataset key mismatch, crop-name collision, PDF colour formatting, PDF metric formatting, artefact URL resolution, JSON column deserialisation, severity-rule expectations, recommendation fixture |
| `pytest` | model-unavailable error masking the image-validation error, Grad-CAM gradient suppression |
| Playwright | corrupted `analysis_status` property, Grad-CAM URL scheme, case-sensitive text assertions |
| Manual inspection | RGB/BGR colour-space handling in the renderer and in the detector input, GeoTIFF rendering, flood-coverage denominator, PDF file size, YOLO dataset rebuild race condition |

---

## 4. End-to-end workflow verification

The complete workflow from the project specification was executed against the
running application with a **genuine image from the downloaded xBD dataset**:

| Step | Action | Result |
|---|---|---|
| 1 | Open the application | Dashboard loads, sidebar navigation works, empty state shown |
| 2 | Select *New Assessment* | Upload page with drag-and-drop, preview and optional geolocation |
| 3 | Upload a real flood-affected image | `POST /api/assessments/upload` → `201`, record created |
| 4 | Validate format and size | Extension, MIME type, decoded pixel data and size are all checked |
| 5 | Preprocess | RGB decode, EXIF orientation, resize to the model tile size |
| 6 | Run the AI models | U-Net segmentation → YOLOv8 detection → ResNet-18 damage classification |
| 7 | Segmentation / detection / classification | Masks, boxes and damage classes produced by real forward passes |
| 8 | Compute damage statistics | Coverage %, building counts, damage breakdown, severity score |
| 9 | Generate visualisations | Segmentation overlay, detection plot, annotated image, heatmap, binary mask, Grad-CAM |
| 10 | View the results | Results page with all statistics, images, charts and the detections table |
| 11 | Save to the database | `assessments` row + one `detections` row per building |
| 12 | Download the PDF report | `POST /api/reports/generate/{id}` → `201`; `GET /api/reports/{id}/download` returns a valid `%PDF` document |
| 13 | Open the history | The assessment is listed with its thumbnail, severity and status |
| 14 | Check the map | The marker appears at the supplied coordinates with the correct severity |
| 15 | Delete the assessment | `DELETE /api/assessments/{id}` → the record, the detections, the report, the artefacts **and the uploaded image** are removed; `GET` afterwards returns `404` |

---

## 5. Measured model evaluation metrics

The tables below are generated from the `metrics.json` files that the training scripts write next to their checkpoints. Every value was measured on a **held-out test split** that was never used for training or model selection.


### Floodwater segmentation — Sen1Floods11 (+ FloodNet) test split

Model: **FloodUNet (residual U-Net)** · parameters 1,985,345 · 12 epochs · batch size 8 · device cpu

Training tiles: 1876 · validation tiles: 646 · **test tiles: 665**

The deployed decision threshold is **0.4**, selected on the *validation* split by `scripts/tune_segmentation_threshold.py`. The table below therefore reports the metrics at that threshold; the values measured at the default threshold 0.50 are given afterwards for reference.

| Metric | Value (threshold 0.4) | Value (threshold 0.50) |
|---|---|---|
| IoU | 0.4026 | 0.3929 |
| Dice | 0.5741 | 0.5641 |
| Precision | 0.5773 | 0.6024 |
| Recall | 0.571 | 0.5304 |
| F1 | 0.5741 | 0.5641 |
| Accuracy | 0.8433 | 0.8579 |

> The threshold-0.50 accuracy comes from `metrics.json` (the training script's
> own final evaluation). Re-evaluating the same checkpoint with
> `scripts/tune_segmentation_threshold.py` gives 0.8484 — IoU, Dice, precision
> and recall are identical, only the true-negative count differs under the two
> passes' no-data rules. The deployed 0.40 figures are unaffected.
| True positives | n/a | 4007069 |
| False positives | n/a | 2645005 |
| False negatives | n/a | 3547201 |
| True negatives | n/a | 33382165 |


### Building detection — xBD test split

Model: **YOLOv8n (nano) building detector** · 18 epochs · image size 640 · batch size 8

Training chips: 344 · validation chips: 76 · **test chips: 77**

| Metric | Value |
|---|---|
| mAP@50 | 0.3294 |
| mAP@50:95 | 0.1334 |
| Precision | 0.4897 |
| Recall | 0.3401 |


### Building damage classification — xBD test split

Model: **ResNet-18 (ImageNet pretrained, fine-tuned)** · parameters 11,178,051 · 8 epochs · batch size 32 · device cpu

Training crops: 6191 · validation crops: 818 · **test crops: 1037**

| Metric | Value |
|---|---|
| Accuracy | 0.6635 |
| Macro precision | 0.5596 |
| Macro recall | 0.6525 |
| Macro F1 | 0.5744 |


| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| no-damage | 0.7987 | 0.6816 | 0.7355 | 559.0 |
| moderate-damage | 0.6434 | 0.6434 | 0.6434 | 429.0 |
| destroyed | 0.2366 | 0.6327 | 0.3444 | 49.0 |


**Confusion matrix** (rows = true class, columns = predicted class)

| true \ predicted | no-damage | moderate-damage | destroyed |
|---|---|---|---|
| **no-damage** | 381 | 137 | 41 |
| **moderate-damage** | 94 | 276 | 59 |
| **destroyed** | 2 | 16 | 31 |

---

## 6. Remaining limitations

1. **CPU-only training.** No GPU was available, so the models were trained
   with a reduced schedule. The segmentation and detection models would very
   likely improve with more epochs and a GPU; the reported metrics are what
   this configuration actually achieved.
2. **Domain gap.** The models were trained on satellite imagery
   (Sen1Floods11 Sentinel-2, xBD very-high-resolution) and UAV imagery
   (FloodNet). Ground-level photographs taken by a bystander are outside that
   distribution. The system detects this and raises an uncertainty warning,
   but the accuracy is genuinely lower.
3. **Imbalanced damage classes.** xBD contains 514 `destroyed` buildings in
   the downloaded subset. Class weighting is used, but the `destroyed` class
   remains the weakest.
4. **xBD subset.** The full xBD release is ≈ 20 GB; a documented 1.36 GB
   subset was downloaded because of the available bandwidth. The download
   script accepts parameters to enlarge it.
5. **FloodNet subset.** Only part of the 12.8 GB FloodNet archive was
   retrieved (member-by-member over HTTP range requests) because of the same
   constraint.
6. **No image registration in the comparison feature.** The before/after
   images are aligned by resizing only.
7. **No optical-SAR fusion.** Only the Sentinel-2 optical subset of
   Sen1Floods11 is used, so the system cannot see through cloud cover.
8. **Severity thresholds are heuristic.** They are documented and
   reproducible, but they have not been calibrated against real
   emergency-response outcomes.
9. **The before/after feature cannot verify that two images show the same
   place.** This assumption is the user's and is stated in the API response
   and in the UI.
10. **Road and linear-infrastructure damage is not classified.** The xBD
    damage taxonomy applies to buildings only; flooded roads are visible in
    the segmentation mask but carry no damage class.

---

## 7. How to reproduce the tests

```bash
cd FYP/flood-damage-assessment/backend
python -m pytest tests -v                       # levels A, B and C

cd FYP/flood-damage-assessment
python scripts/final_status.py                  # level E

python tests/test_e2e_frontend.py               # level D (Playwright)
```

The Playwright test needs a browser:

```bash
pip install playwright
python -m playwright install chromium
```

All commands are executed from `FYP/flood-damage-assessment`.
