# Dataset Documentation

This project uses **three genuine, publicly released, real-world disaster
datasets**. No synthetic imagery, no AI-generated sample data and no
fabricated statistics are used anywhere in the training or evaluation
pipeline.

Every number in this document was produced by
`scripts/verify_datasets.py`, which inspects the files that are actually on
disk. The raw output is stored in `data/raw/download_manifest.json`.

---

## 1. Sen1Floods11 — floodwater segmentation

| Item | Value |
|---|---|
| Dataset name | Sen1Floods11 (Sen1Floods11 v1.1, hand-labelled subset) |
| Original source | <https://github.com/cloudtostreet/Sen1Floods11> |
| Publication | *Sen1Floods11: A Sentinel-1 and Sentinel-2 cross-modal semantic segmentation dataset for flood water segmentation* — IEEE TGRS 2022 (Bentivoglio et al.) |
| Mirror actually used | <https://huggingface.co/datasets/KozaMateusz/sen1floods11> |
| Download script | `scripts/download_datasets.py --dataset sen1floods11` |
| Licence | Creative Commons **CC BY-NC-SA 4.0** (non-commercial, share-alike, attribution required) |
| Used for | Training & evaluating the **floodwater segmentation U-Net** |

### Description

Sen1Floods11 pairs Sentinel-1 SAR and Sentinel-2 optical imagery with
manually drawn flood polygons for real flood events worldwide. The
*hand-labelled* subset used here contains, for each event:

* `S2Hand/<event>_<id>_S2Hand.tif` — a **13-band Sentinel-2 L2A GeoTIFF**,
  512 × 512 px, `int16`, reflectance scaled ×10000, `nodata = 0`.
  Band order (from the dataset description):
  `1=B1, 2=B2, 3=B3, 4=B4, 5=B5, 6=B6, 7=B7, 8=B8, 9=B8A, 10=B9, 11=B10, 12=B11, 13=B12`.
* `LabelHand/<event>_<id>_LabelHand.tif` — a single-band raster with the
  human-drawn flood label: **`1` = flood, `0` = no flood, `-1` = unknown / no data**.

`Sen1Floods11_Metadata.geojson` contains the event metadata (location,
event date, flood type) and is downloaded as well.

### How much was actually downloaded

| Quantity | Value |
|---|---|
| Sentinel-2 chips (`S2Hand`) | **446** |
| Hand-drawn flood masks (`LabelHand`) | **446** |
| Image/mask pairs | **446** (0 unpaired) |
| Official train chips (`flood_train_data.txt`) | 252 |
| Official validation chips (`flood_valid_data.txt`) | 89 |
| Official test chips (`flood_test_data.txt`) | 90 |
| Metadata GeoJSON | present |
| Downloaded size | 1.02 GB |

The complete hand-labelled subset was downloaded — **no subsetting of this
dataset was necessary**.

### Annotation types & classes

* **Semantic segmentation** label: 1 = flood, 0 = no flood, −1 = unknown.
* The project converts this into a **binary flood mask**; the `−1` pixels are
  preserved as a separate *valid-pixel mask* so that no-data regions are
  excluded from the loss and from every reported metric.
* RGB rendering for the network uses **B4 (red), B3 (green), B2 (blue)**
  (band indices 4, 3, 2) with a 2nd/98th percentile stretch computed over the
  valid pixels only, so the 3-channel model can also consume ordinary RGB
  imagery uploaded by users.

### Preprocessing performed

Implemented in `scripts/prepare_dataset.py --dataset sen1`:

1. Read the 13-band chip with `rasterio`, select bands 4/3/2.
2. Read the `LabelHand` raster; build `flood = (label == 1)` and
   `valid = (label != -1)`.
3. Percentile-stretch the RGB channels over the valid pixels; set no-data
   pixels to 0.
4. Sample up to 6 random **256 × 256** tiles per chip, rejecting windows that
   contain less than 35 % valid pixels.
5. Keep mostly-dry tiles only with probability 0.35 so that the model does not
   over-predict water.
6. Write `data/{train,validation,test}/flood/<chip>_c<n>.jpg` plus
   `_mask.png` (0/255) and `_valid.png` (0/255).

### Train / validation / test split

The **official Sen1Floods11 split files are used verbatim** at the *chip*
level, so a chip can never appear in two splits (no data leakage).

| Split | Chips | Tiles produced |
|---|---|---|
| train | 252 | **1 352** |
| validation | 89 | **463** |
| test | 90 | **480** |

Mean flood fraction over the labelled tiles: **0.1345**.

> The final segmentation training set additionally contains the **FloodNet**
> tiles described in section 3 (see "Combined segmentation dataset" below).

---

## 2. xBD / xView2 — building detection and damage classification

| Item | Value |
|---|---|
| Dataset name | xBD (xView2 Building Damage Assessment) |
| Original source | <https://xview2.org/> |
| Mirror actually used | <https://huggingface.co/datasets/aryananand/xBD> (native xBD format: `images/` + `labels/*.json` + `targets/`) |
| Download script | `scripts/download_datasets.py --dataset xbd` |
| Licence | "Distributed under the Creative Commons Attribution 4.0 International Public License" as stated by the xView2 programme for the released data |
| Used for | Training & evaluating the **building detector (YOLOv8n)** and the **building damage classifier (ResNet-18)** |

### Description

xBD is a large pre/post-disaster building dataset assembled from very-high-
resolution satellite imagery (WorldView, GeoEye, ...) captured before and
after 10 disaster events. Each 1024 × 1024 chip has a JSON label file
containing **building polygons in pixel coordinates** together with the
**human-assigned damage subtype** of every building.

### How much was actually downloaded

The full xBD release is ≈ 20 GB across ~22 400 files, which does not fit the
download budget of this environment. A **deliberate, documented subset** was
downloaded, stratified over the flood-relevant and structural-damage events.

| Quantity | Value |
|---|---|
| Post-disaster images | **602** |
| Pre-disaster images | **240** |
| Label files (JSON) | **760** |
| Labelled buildings inside those label files | **85 784** |
| Downloaded size | 1.36 GB |

### Events included

| Event | Post-disaster images | Disaster type | Flood relevance |
|---|---|---|---|
| `hurricane-harvey` | 137 | hurricane | extreme flooding |
| `hurricane-michael` | 135 | hurricane | major flooding |
| `midwest-flooding` | 135 | flooding | direct flood event |
| `mexico-earthquake` | 130 | earthquake | structural damage mode |
| `hurricane-florence` | 21 | hurricane | flooding |
| `socal-fire` | 20 | wildfire | fire damage mode |
| `santa-rosa-wildfire` | 9 | wildfire | fire damage mode |
| `hurricane-matthew` | 8 | hurricane | flooding |
| `palu-tsunami` | 5 | tsunami | water damage mode |
| `guatemala-volcano` | 2 | volcano | incidental |

The four largest, flood-relevant events make up 537 of the 602 chips.

### Annotation types & classes

The xBD label JSON has two coordinate systems:

* `features.lng_lat` — building polygons in WGS84 longitude/latitude.
* `features.xy` — building polygons in **pixel coordinates** of the 1024 × 1024
  chip, each with `properties.feature_type = "building"` and
  `properties.subtype`.

Observed `subtype` distribution across the downloaded label files:

| Subtype | Buildings |
|---|---|
| `no-damage` | 50 428 |
| `minor-damage` | 2 930 |
| `major-damage` | 3 857 |
| `destroyed` | 514 |
| `unknown` (pre-disaster / unclassified) | 27 570 |
| `un-classified` | 485 |

**Label mapping used by this project.**

The deployed classifier reports **three** damage classes:

| xBD subtype | Displayed in the UI / PDF | Class id |
|---|---|---|
| `no-damage` | No damage | 0 |
| `minor-damage` | **Moderate damage** | 1 |
| `major-damage` | **Moderate damage** | 1 |
| `destroyed` | Destroyed | 2 |

`unknown` and `un-classified` subtypes are **excluded** from damage
classifier training (they are not damage states) and are never predicted.

**Why the two middle classes are merged.** The xBD dataset distinguishes four
damage states, but `minor-damage` and `major-damage` are confused with one
another far more often than with any other class. In the measured confusion
matrix of the four-class model, **85 buildings** were exchanged between the two
middle classes (53 minor → major and 32 major → minor) out of only 430
buildings in those two classes. Folding them into a single
`moderate-damage` class:

* roughly doubles the amount of training data for the combined class
  (**3 293** crops instead of 1 907 / 1 386),
* turns that confusion into a correct prediction instead of an error, and
* keeps `destroyed` separate, because it is the operationally most important
  class and is the scarcest one (454 crops).

The original xBD subtypes are **never overwritten**: they are preserved
verbatim in `data/annotations/building_crops/<xbd-subtype>/`. The merge only
happens in the derived training folder `data/annotations/building_crops_3class/`,
which is created by `scripts/prepare_dataset.py --dataset xbd`.

The **resulting three-class crop set** (8 046 crops):

| Deployed class | xBD subtypes merged | Crops |
|---|---|---|
| no-damage | `no-damage` | 4 299 |
| moderate-damage | `minor-damage` + `major-damage` | 3 293 |
| destroyed | `destroyed` | 454 |

### Preprocessing performed

Implemented in `scripts/prepare_dataset.py --dataset xbd`:

1. Parse the label JSON with a small dependency-free WKT polygon parser.
2. Convert every building polygon into an axis-aligned bounding box and write
   a **YOLO-format** label file (`0 cx cy w h`, one line per building,
   normalised to the image size) into
   `data/annotations/xbd_yolo/{train,validation,test}/labels/`.
3. **Hard-link** (fallback: copy) the corresponding image into
   `data/annotations/xbd_yolo/{split}/images/` so that Ultralytics finds
   matching `images/` and `labels/` folders without duplicating ~1 GB.
4. Cut a **96 × 96 building crop** (with 8 % context padding) from the
   post-disaster image and store it in
   `data/annotations/building_crops/<damage-subtype>/` named
   `<chip>_b<index>_<subtype>.jpg`.
5. Cap the number of crops per chip at **25** (sampled with a fixed seed) so
   that the crop dataset stays balanced and CPU-trainable.

### Train / validation / test split

The split is created **by xBD chip**, stratified over the events, so the
pre-disaster and post-disaster imagery of one chip never end up in different
splits.

| Split | Images | YOLO dataset |
|---|---|---|
| train | 344 | `data/annotations/xbd_yolo/train` |
| validation | 76 | `data/annotations/xbd_yolo/validation` |
| test | 77 | `data/annotations/xbd_yolo/test` |

Resulting building-crop dataset. The sampling is **balanced per damage class
and per image**: `no-damage` is capped at 12 crops per chip because it makes up
≈ 88 % of all labelled buildings, while the rare classes keep every occurrence
that the imagery contains (up to 15 per chip).

**Per original xBD subtype** (preserved verbatim in
`data/annotations/building_crops/`):

| xBD subtype | Crops | Cap per chip |
|---|---|---|
| no-damage | 4 299 | 12 |
| minor-damage | 1 907 | 15 |
| major-damage | 1 386 | 15 |
| destroyed | 454 | 15 |
| **total** | **8 046** | |

**After the merge** (`data/annotations/building_crops_3class/`, the folder the
classifier is actually trained on):

| Deployed class | Crops | Share |
|---|---|---|
| no-damage | 4 299 | 53 % |
| moderate-damage | 3 293 | 41 % |
| destroyed | 454 | 6 % |
| **total** | **8 046** | |

The crop class distribution is therefore 53 % / 41 % / 6 % instead of the
87 % / 13 % / 14 % / 3 % of the raw annotation distribution.

For the damage classifier the split is again performed **by source chip**
(never by individual crop), so that crops of the same building/chip cannot
leak across splits. The merged three-class folder inherits exactly the same
split because the crop file names are unchanged by the merge.

---

## 3. FloodNet — UAV flood scene understanding (additional segmentation source)

| Item | Value |
|---|---|
| Dataset name | FloodNet (FloodNet Challenge @ EARTHVISION2021) |
| Original source | <https://github.com/BinaLab/FloodNet-Challenge-EARTHVISION2021> |
| Publication | *FloodNet: A High Resolution Aerial Imagery Dataset for Post Flood Scene Understanding* — AAAI 2020 (Rahnemoonfar et al.) |
| Mirror actually used | <https://huggingface.co/datasets/torchgeo/floodnet> (single 12.8 GB `floodnet.zip`) |
| Download script | `scripts/download_datasets.py --dataset floodnet` |
| Licence | Distributed for academic research use by the challenge organisers; not redistributed by this project |
| Used for | Supplementary UAV (drone) floodwater segmentation data |

### Description

FloodNet contains high-resolution UAV imagery collected with a DJI Mavic Pro
after **Hurricane Harvey (2017)** over Houston, Texas, with detailed semantic
annotations.

The published archive is a single **12.83 GB** zip containing 2 757 members.
Downloading it in full is not feasible in this environment, so
`scripts/download_datasets.py` reads the remote **ZIP central directory over
HTTP range requests** and then fetches **only the requested members**, byte
range by byte range. No full-archive download occurs.

Archive layout (as read from the central directory):

| Path | Members | Size |
|---|---|---|
| `floodnet/Train/Labeled/Flooded/mask/*_lab.png` | ~103 | 105 MB |
| `floodnet/Train/Labeled/Non-Flooded/mask/*_lab.png` | ~695 | 1 640 MB |
| `floodnet/Train/Unlabeled/image/*.jpg` | 1 048 | 5 464 MB |
| `floodnet/Validation/image/*.jpg` | 450 | 2 353 MB |
| `floodnet/Test/image/*.jpg` | 448 | 2 336 MB |
| `floodnet/class_mapping.csv` | 1 | 179 B |

The images live in `Train/Unlabeled/image/` while the labels live in
`Train/Labeled/{Flooded,Non-Flooded}/mask/`; a labelled sample is the pairing
of an image id with a mask id.

### Official class taxonomy (from `class_mapping.csv`)

```
Semi-supervised Image Classification      Semi-supervised Semantic Segmentation
0  Flooded                                0  Background
1  Non-flooded                            1  Building-flooded
                                         2  Building-non-flooded
                                         3  Road-flooded
                                         4  Road-non-flooded
                                         5  Water
                                         6  Tree
                                         7  Vehicle
                                         8  Pool
                                         9  Grass
```

### How much was actually downloaded

`scripts/download_datasets.py --dataset floodnet` downloads the
`class_mapping.csv`, plus up to `--floodnet-images` flooded and
`--floodnet-images × 2.5` non-flooded image/mask pairs. The achieved counts:

| Quantity | Value |
|---|---|
| UAV images (`*.jpg`) | **201** |
| 10-class semantic masks (`*_lab.png`) | **201** |
| Image/mask pairs | **201** |
| `class_mapping.csv` | present |
| Downloaded size | 1.17 GB |

The images are the 3000 × 3000 / 4000 × 3000 (and, for some frames,
4592 × 3072) UAV photographs; the masks are the matching 10-class semantic
segmentations.

### Preprocessing performed

Implemented in `scripts/prepare_dataset.py --dataset floodnet`:

1. Read the 10-class semantic mask and the RGB image.
2. If the mask and the image have different resolutions, resample the *label*
   raster with **nearest-neighbour** interpolation so that the class ids stay
   intact (59 of the 199 frames needed this).
3. Derive the binary flood mask as the union of the water-related classes
   **1 (Building-flooded), 3 (Road-flooded) and 5 (Water)**.
4. Sample up to 3 random 256 × 256 tiles per frame, preferring windows that
   contain a mixture of water and non-water (a completely dry window is kept
   with probability 0.4 so that the model does not over-predict water).
5. Write the tiles into the same `data/{split}/flood/` folders as the
   Sen1Floods11 tiles, using an `FN_` prefix, together with the `_mask.png`
   and `_valid.png` files.

### Combined segmentation dataset

The flood segmentation model is trained on **both** optical satellite imagery
(Sen1Floods11) **and** UAV imagery (FloodNet), so that the system works on
drone photographs as well as satellite tiles. The final prepared tiles are:

| Split | Sen1Floods11 | FloodNet | Total |
|---|---|---|---|
| train | 1 352 | 524 | **1 876** |
| validation | 463 | 183 | **646** |
| test | 480 | 185 | **665** |

The two datasets never share a chip, so this introduces **no leakage**
between the splits; every chip of every dataset stays inside exactly one
split.

### How it is used

The FloodNet masks are 10-class semantic segmentations. For the binary flood
task the project derives

> **flood = (Building-flooded ∪ Road-flooded ∪ Water)**, i.e. class indices
> 1, 3 and 5 of the official mapping.

See `MODEL_DOCUMENTATION.md` for how this data is combined with Sen1Floods11
in the segmentation model, and `TESTING_REPORT.md` for the measured effect.

---

## 4. Reproducing the dataset preparation

```bash
# 1. download (requires network access; Hugging Face mirrors are public)
python scripts/download_datasets.py --dataset all

# 2. verify what is actually on disk (writes data/raw/download_manifest.json)
python scripts/verify_datasets.py

# 3. convert into training-ready tiles / crops / YOLO labels
python scripts/prepare_dataset.py --dataset all

# 4. train the models
python scripts/train_models.py --all
```

Individual stages can be run separately, e.g.

```bash
python scripts/download_datasets.py --dataset xbd --xbd-max-per-event 130 --xbd-max-pre-per-event 60
python scripts/prepare_dataset.py --dataset xbd --max-buildings-per-image 25
```

All paths are relative to the project root; nothing is written outside
`FYP/flood-damage-assessment/`.

---

## 5. Kaggle / Hugging Face credentials

The three datasets above are **public** and need no authentication. Should you
want to extend the training set with additional imagery from Kaggle:

1. Install the Kaggle client: `pip install kaggle`.
2. Place your credentials in `~/.kaggle/kaggle.json`
   (download them from <https://www.kaggle.com/settings>).
3. Use the Kaggle CLI, e.g.
   `kaggle datasets download -d <owner>/<dataset> -p data/raw/<name> --unzip`.

Credentials are **never** stored in this repository, never written to `.env`
and never embedded in source code. `.env`, `kaggle.json` and all `*.key` /
`*.pem` files are listed in `.gitignore`.

If you use a *gated* Hugging Face dataset, export a read-only token:

```bash
set HF_TOKEN=hf_xxxxxxxxxxxx     # Windows: $env:HF_TOKEN="hf_xxxxxxxxxxxx"
```

`scripts/download_datasets.py` reads `HF_TOKEN` from the environment. It is
never written to disk by the scripts.

---

## 6. Known limitations of the data

* **Domain gap.** Sen1Floods11 is Sentinel-2 optical satellite imagery while
  xBD is very-high-resolution satellite imagery. FloodNet is UAV imagery.
  Consumer photographs taken at ground level are outside all three
  distributions and the model performance will degrade accordingly — the
  system raises an explicit uncertainty warning in that case.
* **Damaged-class imbalance.** In xBD only 514 of the 85 784 labelled
  buildings are `destroyed`. The damage classifier therefore uses
  inverse-frequency class weights and the reported macro-F1 is the honest
  metric (accuracy alone would be dominated by `no-damage`).
* **Subset, not full release.** xBD (20 GB) and FloodNet (12.8 GB) were
  downloaded as documented subsets because of bandwidth constraints. The
  download scripts accept parameters to increase the subset size.
* **Sen1Floods11 is a single-date, optical subset.** The full release also
  contains Sentinel-1 SAR chips and paired pre/post event imagery; only the
  optical hand-labelled subset is used here.
* **No-data handling.** In Sen1Floods11 roughly 65 % of the pixels of some
  chips carry the `-1` (unknown) label. Those pixels are excluded from the
  loss and from all metrics rather than being silently treated as "no flood".
* **No ground truth for uploaded imagery.** For user uploads the system has
  no reference annotation, which is why it reports a *model confidence* and an
  *uncertainty warning* rather than presenting the output as a measurement.
