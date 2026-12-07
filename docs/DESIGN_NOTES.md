# Design notes

Short design records for the parts of the system that are not obvious from
the code.

---

## 1. Why three separate models instead of one multi-task network?

The three tasks come from **different datasets with different label
semantics**:

| Task | Dataset | Label space |
|---|---|---|
| Floodwater segmentation | Sen1Floods11 (Sentinel-2 optical, 10 m) | binary water / no-water polygons |
| Building detection | xBD (very-high-resolution satellite) | building polygons |
| Building damage | xBD | `no-damage` / `minor-damage` / `major-damage` / `destroyed` |

Merging them would require a common label ontology that does not exist in the
source annotations, and would force the network to learn two very different
image statistics (10 m multi-spectral vs. 0.3 m pan-sharpened). Keeping them
separate lets each model be trained and evaluated against its own ground
truth, and lets each part be replaced independently.

The downside is that a user upload must match the domain of at least one of
the models; the system detects this and raises an uncertainty warning rather
than pretending the output is reliable.

---

## 2. Damage classification versus flood proximity

A very common failure mode in flood-damage systems is to label a building as
"destroyed" because it is surrounded by water. That is a heuristic, not a
measurement, and it is wrong often enough to be dangerous.

In this project:

* the **damage class** of a building is *only* ever produced by the trained
  ResNet-18 classifier;
* the **flood exposure** (fraction of the bounding box that is covered by the
  segmentation mask) is stored as a *separate* field and is only used for
  visualisation and for the "newly flooded" computation in the comparison
  feature.

The overall severity formula blends both, but the per-building breakdown
always reflects the classifier.

---

## 3. Severity formula

```
building_score = (1.00*destroyed + 0.60*major + 0.25*minor) / buildings
flood_score    = min(1, flood_coverage_pct / 50)
severity_score = 100 * (0.65*building_score + 0.35*flood_score)
```

Design goals:

* **Transparent** — a reviewer can reproduce the number with a calculator.
* **Monotonic** — more destroyed buildings always raises the score.
* **Bounded** — 50 % flood coverage already counts as "fully flooded",
  because a scene that is half water does not become twice as severe.
* **Robust to empty scenes** — when no buildings are detected the building
  term is 0 and the severity is driven by the flood term alone; the
  recommendations engine adds an explicit note about that.

Thresholds (`< 12 Low`, `< 32 Moderate`, `< 60 High`, else `Severe`) were
chosen so that the four bands are reachable with the measured model outputs
and are evenly spaced on the 0-100 score.

---

## 4. Confidence handling

Three different confidences exist and are never mixed up:

| Confidence | Source | Meaning |
|---|---|---|
| Detection confidence | YOLOv8 objectness × class probability | how sure the detector is that a building is there |
| Damage confidence | softmax of the ResNet-18 head | how sure the classifier is about the damage class |
| Overall confidence | `0.45 * detection + 0.55 * damage` (mean over buildings) | headline number in the UI and the PDF |

When no building is detected the overall confidence falls back to the mean
predicted water probability of the segmentation model, and an uncertainty note
explains that the severity is driven by flood extent only.

Confidence **below 0.45** triggers a visible uncertainty warning on the
results page and in the PDF report.

---

## 5. Background analysis

`POST /api/assessments/analyze` accepts a `synchronous` flag:

* `synchronous = false` (default) — the analysis is queued as a FastAPI
  background task and the response returns `202 Accepted` immediately. The
  frontend polls `GET /api/assessments/{id}` and renders a live progress bar
  driven by the `progress` column, which the analysis service updates at each
  pipeline stage.
* `synchronous = true` — the request blocks until the pipeline finishes. This
  is what the test-suite uses, because it makes the tests deterministic.

Both paths use the same code; the background task simply opens its **own**
database session, because the request-scoped session is closed as soon as the
response has been sent.

---

## 6. Storage layout and deletion semantics

Image binaries are never stored in the database.

```
storage/
├── uploads/<secure_name>            # the uploaded image
├── results/<assessment_id>/*.png     # segmentation, detection, annotated, heatmap, mask
├── reports/<reference_code>.pdf
└── flood_damage.db                   # SQLite
```

Deleting an assessment removes, in one transaction-bound operation:

1. the `reports` rows and the PDF files on disk,
2. the generated result artefacts and the `results/<id>` directory,
3. the uploaded image,
4. the `assessments` row (the `detections` and `reports` rows cascade via the
   ORM relationship and the `ON DELETE CASCADE` foreign keys).

---

## 7. Database portability

The schema is written with SQLAlchemy 2.0 declarative models, so switching
from SQLite to PostgreSQL is a single environment variable:

```bash
DATABASE_URL=postgresql+psycopg://user:password@localhost:5432/flood
```

Schema management uses a small versioned migration table
(`schema_migrations`) on top of `create_all`, so that an existing database is
upgraded rather than recreated.

---

## 8. Frontend architecture

* **React 18 + Vite** — fast dev server with a built-in proxy for `/api` and
  `/files`, so the browser only ever talks to one origin in development.
* **Tailwind CSS** — a single, small design system: navy for the chrome,
  green/amber/orange/red for the four severity levels, consistent spacing and
  card primitives.
* **Recharts** — the dashboard and results charts.
* **Leaflet + react-leaflet** — the geographical map with OpenStreetMap tiles.
* **lucide-react** — the icon set.

The API client (`src/services/api.js`) is the only place that talks to the
backend. It converts failures into an `ApiError` carrying the server's
message, so every page can show a meaningful error instead of "something went
wrong".

Every visible control is wired to a real action: navigation links, the upload
dropzone (with client-side validation *and* server-side validation), the
analysis trigger, the re-analysis button, the PDF generator and downloader,
the delete button, the map severity filters and the history search/filter.
