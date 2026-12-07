# Model Documentation

This document describes the three models used by the system, the exact
training recipes, the **measured** evaluation metrics and the reasoning
behind the severity rules.

> The metric tables in section 5 are filled in from the `metrics.json` files
> that each training script writes next to its weights. Every number in them
> was produced by evaluating the trained checkpoint on a **held-out test
> split** that was never used for training or model selection.

---

## 1. Overview

| | Flood segmentation | Building detection | Damage classification |
|---|---|---|---|
| Class | `FloodUNet` | `YOLOv8n` | `DamageClassifier` (ResNet-18) |
| Task | binary semantic segmentation | object detection (1 class) | image classification (3 classes) |
| Framework | PyTorch | Ultralytics | PyTorch / torchvision |
| Source file | `ai_models/flood_segmentation/model.py` | Ultralytics `yolov8n.pt` | `ai_models/damage_classification/model.py` |
| Weights | `ai_models/flood_segmentation/weights/flood_unet.pt` | `ai_models/building_detection/weights/building_yolov8n.pt` | `ai_models/damage_classification/weights/damage_resnet18.pt` |
| Training data | Sen1Floods11 + FloodNet | xBD building polygons | xBD building crops |
| Parameters | 1 985 345 | ~3.2 M (YOLOv8n) | 11 178 564 |
| Input | 3 × 256 × 256 RGB | 640 × 640 RGB | 3 × 96 × 96 RGB |

---

## 2. Floodwater segmentation — `FloodUNet`

### 2.1 Architecture

A compact **residual U-Net** implemented directly in PyTorch
(`ai_models/flood_segmentation/model.py`):

```
input 3 × 256 × 256
  encoder stem   Conv7×7/2 + BN + ReLU        ->  32 × 128 × 128
  block1         2 × (Conv3×3 + BN + ReLU)    ->  32 × 128 × 128
  down1          MaxPool2                     ->  32 ×  64 ×  64
  block2         2 × (Conv3×3 + BN + ReLU)    ->  64 ×  64 ×  64
  down2          MaxPool2                     ->  64 ×  32 ×  32
  block3         2 × (Conv3×3 + BN + ReLU)    -> 128 ×  32 ×  32
  down3          MaxPool2                     -> 128 ×  16 ×  16
  block4         2 × (Conv3×3 + BN + ReLU)    -> 256 ×  16 ×  16
  decoder        bilinear upsample + skip concat + 2 × (Conv3×3 + BN + ReLU)
                 -> 256 → 128 → 64 → 32 → 32 × 256 × 256
  head           Conv1×1 -> 1 logit
  output         sigmoid -> water probability
```

* **Skip connections** carry the high-resolution spatial detail that is
  essential for thin, irregular flood boundaries.
* **BatchNorm + ReLU** instead of a plain U-Net keeps the network trainable
  with a small batch size on CPU.
* **Bilinear upsampling** in the decoder is cheaper than transposed
  convolutions and is stable at this resolution.
* The network is deliberately small (≈2 M parameters) so that it trains and
  runs on a CPU-only machine.

### 2.2 Training data

The segmentation network is trained on **two** real flood datasets so that
it works on satellite *and* drone imagery:

| Dataset | Modality | Tiles (train / val / test) |
|---|---|---|
| Sen1Floods11 | Sentinel-2 optical satellite, 10 m | 1 352 / 463 / 480 |
| FloodNet | DJI Mavic Pro UAV, 3000 × 4000 px | 524 / 183 / 185 |
| **total** | | **1 876 / 646 / 665** |

The two datasets share no chip, so the split discipline is preserved (see
`DATASET_DOCUMENTATION.md`).

### 2.3 Training recipe

| Hyper-parameter | Value |
|---|---|
| Loss | masked **BCE** (positive weight 2.0) **+ Dice** loss |
| Optimiser | AdamW, lr 1e-3, weight decay 1e-4 |
| LR schedule | cosine annealing over the full epoch budget |
| Gradient clipping | global norm 5.0 |
| Epochs | 12 |
| Batch size | 8 |
| Input size | 256 × 256 |
| Resume support | `--resume` continues from an existing checkpoint |
| Augmentation | horizontal flip, vertical flip, 90° rotations, brightness/contrast jitter |
| Loss masking | pixels with the Sen1Floods11 `-1` (unknown) label are **excluded** |
| Model selection | highest validation **IoU** |
| Seed | 42 |
| Device | CPU or CUDA (auto-detected) |

Command:

```bash
python ai_models/flood_segmentation/train.py --epochs 12 --batch-size 8
```

### 2.4 Evaluation

Metrics are computed **only over the labelled pixels** of the held-out
`data/test/flood` split (480 tiles, 90 official test chips):

* **IoU** — intersection over union of the predicted and the true water mask.
* **Dice** — `2·TP / (2·TP + FP + FN)`.
* **Precision** — `TP / (TP + FP)`.
* **Recall** — `TP / (TP + FN)`.
* **F1** — harmonic mean of precision and recall.
* **Accuracy** — pixel accuracy over the labelled pixels.

The measured values are in section 5.

### 2.5 Decision threshold

The binary decision threshold is a hyper-parameter of the deployed pipeline.
It was selected on the **validation** split with
`scripts/tune_segmentation_threshold.py` (never on the test split):

| Threshold | Val IoU | Val Dice | Val P | Val R |
|---|---|---|---|---|
| 0.30 | 0.3881 | 0.5591 | 0.5121 | 0.6157 |
| 0.35 | 0.3933 | 0.5646 | 0.5383 | 0.5935 |
| **0.40 (selected)** | **0.3962** | **0.5675** | 0.5590 | 0.5763 |
| 0.45 | 0.3961 | 0.5675 | 0.5783 | 0.5571 |
| 0.50 (default of 0.5) | 0.3930 | 0.5643 | 0.5999 | 0.5327 |
| 0.60 | 0.3746 | 0.5450 | 0.6414 | 0.4738 |

The full sweep (validation **and** test) is stored in
`ai_models/flood_segmentation/weights/threshold_sweep.json`. The deployed
default is `SEGMENTATION_THRESHOLD=0.40`.

### 2.6 Inference behaviour

At inference the uploaded image is resized to the training tile size, the
network produces a water probability map, and the map is resized back to the
original resolution and thresholded at the validation-selected threshold
(0.40, configurable via `SEGMENTATION_THRESHOLD`).

**Flood coverage** is then

```
Flood Coverage (%) = Floodwater Pixels / Valid Analysed Pixels × 100
```

where *valid analysed pixels* excludes near-black no-data regions (common in
satellite imagery) — see `DamageAnalysisPipeline._valid_pixel_mask`.

---

## 3. Building detection — YOLOv8n

### 3.1 Why a separate detector

The xBD annotations give **building polygons with damage subtypes**. Two
design options were possible:

1. a 4-class detector (`no-damage`, `minor-damage`, `major-damage`,
   `destroyed`), or
2. a single-class `building` detector plus a separate damage classifier.

Option 2 was chosen because the xBD damage distribution is extremely skewed
(≈ 59 % `no-damage` vs. ≈ 0.6 % `destroyed`). Training a detector on such an
imbalanced label set produces poor localisation for the rare classes. Option
2 lets the detector learn *where buildings are* (a well-posed, balanced
problem) and the classifier learn *how damaged they are* (a classification
problem where class weighting is effective).

### 3.2 Data conversion

The xBD label JSON stores building polygons as WKT in pixel coordinates. The
preparation script converts each polygon into an axis-aligned bounding box and
writes a standard YOLO label file:

```
<class_id> <x_center> <y_center> <width> <height>
```

all normalised to the image size, with a single class (`0 = building`).
Images are hard-linked into the YOLO folder layout so that no data is
duplicated on disk.

### 3.3 Training recipe

| Hyper-parameter | Value |
|---|---|
| Base model | `yolov8n.pt` (COCO-pretrained) |
| Epochs | 30 |
| Image size | 640 |
| Batch size | 8 |
| Optimiser | auto (SGD/AdamW, Ultralytics default schedule with warm-up) |
| Patience | 15 (early stopping) |
| Seed | 42 |
| Train / val / test | 344 / 76 / 77 chips (chip-level, event-stratified) |

Command:

```bash
python ai_models/building_detection/train.py --epochs 30 --batch-size 8
```

The script moves `best.pt` to
`ai_models/building_detection/weights/building_yolov8n.pt` and then runs
`model.val(split="test")` to obtain the **held-out** detection metrics.

### 3.4 Evaluation metrics

* **Precision** — fraction of predicted boxes that are correct.
* **Recall** — fraction of ground-truth buildings that are found.
* **mAP@50** — mean average precision at IoU 0.5.
* **mAP@50:95** — mean average precision averaged over IoU 0.5:0.95 (the
  stricter COCO-style metric).

---

## 4. Building damage classification — ResNet-18

### 4.1 Architecture

`torchvision` ResNet-18 with the ImageNet-pretrained convolutional backbone
and a replaced classification head:

```
input 3 × 96 × 96
  conv1 7×7/2 + BN + ReLU + maxpool     ->  64 ×  24 ×  24
  layer1 2 × BasicBlock                 ->  64 ×  24 ×  24
  layer2 2 × BasicBlock (stride 2)      -> 128 ×  12 ×  12
  layer3 2 × BasicBlock (stride 2)      -> 256 ×   6 ×   6
  layer4 2 × BasicBlock (stride 2)      -> 512 ×   3 ×   3
  avgpool                               ->  512
  dropout(0.3) + Linear(512 -> 4)       ->  4 logits
```

### 4.2 Class mapping

The classifier has **three** output logits:

| Logit | xBD subtype(s) merged | UI label |
|---|---|---|
| 0 | `no-damage` | No damage |
| 1 | `minor-damage` **+** `major-damage` | Moderate damage |
| 2 | `destroyed` | Destroyed |

xBD subtypes `unknown` and `un-classified` are **excluded** from training
because they are not damage states, and the model can never predict them.

**Why `minor-damage` and `major-damage` are merged.** In the measured
four-class confusion matrix, 85 of the 430 buildings in the two middle classes
were exchanged with each other (53 minor -> major, 32 major -> minor) - that
single confusion accounted for a large share of the total error. Merging:

* doubles the training data for the combined class (3 293 crops instead of
  1 907 / 1 386),
* converts that confusion into a correct prediction, and
* keeps `destroyed` separate, where it belongs operationally.

The original xBD subtypes are preserved verbatim in
`data/annotations/building_crops/`; the merge only happens in the derived
`data/annotations/building_crops_3class/` folder used for training.

#### Measured effect of the merge

Both models were trained with the same recipe, the same crop sampling and the
same chip-level split, and evaluated on the **same held-out test split**. The
four-class checkpoint is kept for reference in
`ai_models/damage_classification/weights/damage_resnet18_4class_backup.pt`.

| Metric | 4-class model | **3-class model (deployed)** | Change |
|---|---|---|---|
| Accuracy | 0.5849 | **0.6635** | **+13 % relative** |
| Macro F1 | 0.4948 | **0.5744** | **+16 % relative** |
| Macro precision | 0.4838 | 0.5596 | +16 % relative |
| Macro recall | 0.5472 | 0.6525 | +19 % relative |

Per class:

| Class | 4-class F1 | 3-class F1 |
|---|---|---|
| no-damage | 0.736 | 0.736 |
| minor-damage | 0.432 | merged into *Moderate damage* |
| major-damage | 0.479 | merged into *Moderate damage* |
| **moderate-damage** | - | **0.643** |
| destroyed | 0.333 | **0.344** |

The merged class reaches an F1 of **0.643**, far above the 0.432 / 0.479 of
its two constituents, and `destroyed` also improves slightly (0.333 -> 0.344
F1, recall 0.46 -> 0.63). The 85 minor/major confusions that used to be
errors are now correct predictions.

The price is granularity: a building that the xBD annotators called
`minor-damage` and one they called `major-damage` are no longer
distinguishable. For an operational triage tool that groups everything
between "intact" and "collapsed" into one actionable category, that is the
right trade-off - and it is stated explicitly in the UI, the PDF report and
this document.

### 4.3 Training data

8 046 building crops cut from the 497 annotated xBD chips, distributed over
the three deployed classes as

| Class | xBD subtypes | Crops | Share |
|---|---|---|---|
| no-damage | `no-damage` | 4 299 | 53 % |
| moderate-damage | `minor-damage` + `major-damage` | 3 293 | 41 % |
| destroyed | `destroyed` | 454 | 6 % |

### 4.4 Training recipe

| Hyper-parameter | Value |
|---|---|
| Initialisation | ImageNet pretrained (`ResNet18_Weights.IMAGENET1K_V1`) |
| Loss | cross-entropy with **inverse-frequency class weights** |
| Optimiser | AdamW, lr 3e-4, weight decay 1e-4 |
| LR schedule | cosine annealing |
| Epochs | 6 |
| Batch size | 32 |
| Input size | 96 × 96 |
| Augmentation | horizontal flip, vertical flip, small rotation (±8°) |
| Model selection | highest validation **macro F1** |
| Split | **by source chip**, never by individual crop |
| Crop sampling | balanced per class and per chip (`no-damage` ≤ 12, others ≤ 15) |
| Seed | 7 |

> **Why the crops are re-sampled per class.** A first training run that took
> every building polygon produced a crop set with the same 87 / 13 / 14 / 3
> distribution as the raw annotations. That run reached an accuracy of 0.682
> but a macro F1 of only 0.453, because the rare classes were effectively
> ignored. Re-sampling with a per-class cap (at most 12 `no-damage` and 15 of
> each rare class per chip) produced a 53 / 24 / 17 / 6 distribution and a
> **macro F1 of 0.495** — the `destroyed` F1 alone rose from 0.124 to 0.333
> and its recall from 0.46 to 0.59. The delivered model is the re-sampled
> one; accuracy is lower (0.585) simply because the evaluation set is no
> longer dominated by `no-damage`, which is the honest trade-off.

Command:

```bash
python ai_models/damage_classification/train.py --epochs 7 --batch-size 32
```

### 4.5 Class weights

Even after the per-class re-sampling the training set is still dominated by
`no-damage`, so inverse-frequency weights are applied on top:

```
weight_c = N / (C · n_c)      with N = total crops, C = 4
```

For the delivered three-class run the weights were
`[0.635, 0.801, 5.685]` for
`[no-damage, moderate-damage, destroyed]`. This is what allows the scarce but
operationally critical `destroyed` class to be learned at all.

### 4.6 Evaluation metrics

* **Accuracy** — overall correct predictions.
* **Macro precision / recall / F1** — averaged over the four classes (the
  honest metric under class imbalance).
* **Per-class precision, recall, F1 and support.**
* **Confusion matrix** — 4 × 4, stored in `metrics.json` and displayed on the
  results page.

---

## 5. Measured evaluation results

All values below were produced by the training scripts on the **held-out test
split** and are stored in:

```
ai_models/flood_segmentation/weights/metrics.json
ai_models/building_detection/weights/metrics.json
ai_models/damage_classification/weights/metrics.json
```

### 5.1 Floodwater segmentation — Sen1Floods11 + FloodNet test split

Model: **FloodUNet (residual U-Net)** &middot; parameters: 1,985,345 &middot; epochs: 12 &middot; batch size: 8 &middot; device: cpu

Trained on 1876 tiles, validated on 646, evaluated on **665 held-out test tiles** (best validation IoU 0.393).

Deployed decision threshold: **0.4** (selected on the *validation* split, see section 2.5).

| Metric | Value at threshold 0.4 |
|---|---|
| IoU | 0.4026 |
| Dice | 0.5741 |
| Precision | 0.5773 |
| Recall | 0.571 |
| F1 | 0.5741 |
| Accuracy | 0.8433 |

For reference, the metrics measured at the default threshold 0.50:

| Metric | Value at threshold 0.50 |
|---|---|
| IoU | 0.3929 |
| Dice | 0.5641 |
| Precision | 0.6024 |
| Recall | 0.5304 |
| F1 | 0.5641 |
| Accuracy | 0.8579 ¹ |

> ¹ The threshold-0.50 row comes from `metrics.json`, written by the training
> script's own final evaluation. Re-evaluating the *same* checkpoint with
> `scripts/tune_segmentation_threshold.py` over the valid-pixel masks gives
> **0.8484** for accuracy — IoU, Dice, precision and recall are identical; the
> two passes count true negatives under a slightly different no-data rule. The
> deployed figures in the table above are unaffected: they come from the sweep,
> which is also what selected the threshold.


### 5.2 Building detection — xBD test split

Model: **YOLOv8n (nano) building detector** &middot; epochs: 18 &middot; image size: 640 &middot; batch size: 8

Trained on 344 chips, validated on 76, evaluated on **77 held-out test chips**.

| Metric | Value (held-out test split) |
|---|---|
| mAP@50 | 0.3294 |
| mAP@50:95 | 0.1334 |
| Precision | 0.4897 |
| Recall | 0.3401 |


### 5.3 Building damage classification — xBD test split

Model: **ResNet-18 (ImageNet pretrained, fine-tuned)** &middot; parameters: 11,178,051 &middot; epochs: 8 &middot; batch size: 32 &middot; device: cpu

Trained on 6191 crops, validated on 818, evaluated on **1037 held-out test crops** (best validation macro F1 0.5703).

| Metric | Value (held-out test split) |
|---|---|
| Accuracy | 0.6635 |
| Macro precision | 0.5596 |
| Macro recall | 0.6525 |
| Macro F1 | 0.5744 |
| Test samples | 1037 |


**Per-class performance**

| Class | Precision / Recall / F1 (support) |
|---|---|
| no-damage | 0.7987 / 0.6816 / 0.7355 (support 559.0) |
| moderate-damage | 0.6434 / 0.6434 / 0.6434 (support 429.0) |
| destroyed | 0.2366 / 0.6327 / 0.3444 (support 49.0) |


**Confusion matrix** (rows = true class, columns = predicted class)

| true \ predicted | no-damage | moderate-damage | destroyed |
|---|---|---|---|
| **no-damage** | 381 | 137 | 41 |
| **moderate-damage** | 94 | 276 | 59 |
| **destroyed** | 2 | 16 | 31 |


### 5.4 Training history


**Flood segmentation**

| Epoch | Train loss | Validation |
|---|---|---|
| 2 | 1.2993 | val IoU 0.3369 / Dice 0.504 |
| 3 | 1.2787 | val IoU 0.3255 / Dice 0.4911 |
| 4 | 1.2461 | val IoU 0.2367 / Dice 0.3828 |
| 5 | 1.2521 | val IoU 0.305 / Dice 0.4674 |
| 6 | 1.2411 | val IoU 0.3196 / Dice 0.4844 |
| 7 | 1.2185 | val IoU 0.3318 / Dice 0.4982 |
| 8 | 1.2092 | val IoU 0.3381 / Dice 0.5053 |
| 9 | 1.1966 | val IoU 0.3904 / Dice 0.5616 |
| 10 | 1.1788 | val IoU 0.3807 / Dice 0.5514 |
| 11 | 1.1683 | val IoU 0.3814 / Dice 0.5522 |
| 12 | 1.1357 | val IoU 0.393 / Dice 0.5643 |


**Damage classification**

| Epoch | Train loss | Validation |
|---|---|---|
| 1 | 1.0354 | val acc 0.588 / macro F1 0.5111 |
| 2 | 0.8119 | val acc 0.5844 / macro F1 0.5118 |
| 3 | 0.7554 | val acc 0.6112 / macro F1 0.5366 |
| 4 | 0.714 | val acc 0.5782 / macro F1 0.5059 |
| 5 | 0.6492 | val acc 0.6235 / macro F1 0.5489 |
| 6 | 0.5748 | val acc 0.632 / macro F1 0.563 |
| 7 | 0.5264 | val acc 0.6381 / macro F1 0.5522 |
| 8 | 0.4739 | val acc 0.6455 / macro F1 0.5703 |
---

## 6. Severity assessment rules

The overall severity is a **transparent, reproducible rule** rather than a
black box:

```
building_score = (1.00 · destroyed + 0.45 · moderate) / buildings
flood_score    = min(1, flood_coverage_pct / 50)
severity_score = 100 · (0.65 · building_score + 0.35 · flood_score)
```

The `moderate` weight of **0.45** is the share-weighted average of the two
original xBD subtypes that it contains (0.25 for `minor-damage` and 0.60 for
`major-damage`, weighted by their 58 % / 42 % share of the merged class).

| Severity score | Level |
|---|---|
| `score < 12` | Low |
| `12 ≤ score < 32` | Moderate |
| `32 ≤ score < 60` | High |
| `score ≥ 60` | Severe |

Properties:

* **Monotonic** — more destroyed buildings always increase the score.
* **Bounded** — 50 % flood coverage already counts as full flood severity.
* **Transparent** — a reviewer can reproduce the number by hand.
* **Robust** — when no building is detected the building term is 0 and the
  severity is driven by the flood term alone; the recommendations engine adds
  an explicit note about that.

### 6.1 Damage classes are never inferred from flood proximity

A building surrounded by floodwater is **not** labelled `destroyed`. The
damage class always comes from the trained classifier. Flood proximity is
stored separately as **flood exposure** (the fraction of the building's
bounding box covered by the segmentation mask) and is used only for
visualisation and for the "newly flooded" computation of the comparison
feature.

This behaviour is asserted by the automated test
`test_severity_uses_damage_distribution_not_flood_proximity`.

---

## 7. Confidence and uncertainty

| Confidence | Source | Range |
|---|---|---|
| Detection confidence | YOLOv8 objectness × class probability | 0-1 |
| Damage confidence | softmax probability of the predicted damage class | 0-1 |
| Overall confidence | `0.45 · mean(detection) + 0.55 · mean(damage)` | 0-1 |
| Segmentation confidence | mean predicted water probability over the valid pixels | 0-1 |

Rules:

* Overall confidence **below 0.45** → an explicit uncertainty warning is
  attached to the assessment, shown on the results page and printed in the
  PDF report.
* **No buildings detected** → the warning states that the breakdown is empty
  and that the severity reflects flood extent only.
* **No flood and no buildings** → the warning states that the image may not
  show a flood-affected scene.
* The system never fabricates a confidence value; every number comes from the
  models.

---

## 8. Recommendations

Recommendations are generated from the severity level plus scene-specific
observations (flood coverage above 40 %, zero destroyed buildings, zero
detected buildings). Every list ends with the disclaimer that the output is
preliminary decision support and not certified emergency instructions.

---

## 9. Before/after comparison

| Output | Method |
|---|---|
| Change map | absolute difference of the two RGB images, Otsu-style threshold at 28, morphological open + close |
| Change overlay | the change mask blended 50/50 over the post-disaster image |
| Newly flooded area | `(post_water_mask AND NOT pre_water_mask)` computed with the **same trained segmentation model** on both scenes |
| Building count change | detections on the pre-disaster scene vs. the post-disaster scene |

The two images are aligned by **resizing** the post-disaster image to the
pre-disaster geometry. No geometric registration is performed, and the API
response states this explicitly, because the system cannot verify that two
uploaded images depict the same place and period.

---

## 10. Reproducibility

```bash
python scripts/download_datasets.py --dataset all
python scripts/verify_datasets.py
python scripts/prepare_dataset.py --dataset all
python scripts/train_models.py --all
```

* Every script uses a fixed random seed (42 / 7 / 9 / 1234 depending on the
  stage).
* The dataset preparation and the train/validation/test splits are
  deterministic, so re-running the pipeline reproduces the same splits.
* The measured metrics are written to `metrics.json` next to each checkpoint,
  and the API serves them so that the UI, the PDF report and this document
  all report the same numbers.

---

## 11. Known limitations of the models

1. **Domain gap.** Sen1Floods11 is 10 m Sentinel-2 optical imagery; xBD is
   0.3 m very-high-resolution satellite imagery. Both are overhead views.
   Ground-level photographs and oblique drone views are out of distribution —
   the system flags this with a low-confidence warning, but the accuracy is
   genuinely lower there.
2. **Sensor- and season-dependence.** Water appearance changes with the
   sensor, the season and the sediment load; a model trained on a set of
   events does not transfer perfectly to an unseen flood type.
3. **Damage classes are visual proxies.** The xBD labels were produced by
   human annotators from imagery; they are not structural assessments.
4. **`destroyed` is rare.** Even with class weighting the classifier's
   precision on `destroyed` is limited by the number of examples available
   (514 labelled buildings in the whole downloaded subset).
5. **No optical-SAR fusion.** The published Sen1Floods11 release contains
   Sentinel-1 SAR chips, which are much more robust to cloud cover; only the
   optical subset is used here, so the system cannot see through clouds.
6. **No road or linear-infrastructure damage class.** The xBD damage taxonomy
   used by the classifier applies to buildings only. Flooded roads are visible
   in the floodwater segmentation mask, but they receive no separate damage
   class and are not counted in the building breakdown.
7. **The severity rule is a heuristic.** It is transparent and reproducible,
   but it has not been calibrated against real emergency-response outcomes.
