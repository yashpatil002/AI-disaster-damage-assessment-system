# Data directory

This folder holds everything that is derived from the **real** public disaster
datasets. Nothing in here is synthetic.

```
data/
├── raw/                 # the datasets exactly as published (git-ignored)
│   ├── sen1floods11/    # Sentinel-2 chips + hand-drawn flood masks
│   ├── xbd/             # xBD pre/post disaster imagery + label JSON
│   ├── floodnet/        # FloodNet UAV imagery + semantic masks
│   └── download_manifest.json   # verified record of what is on disk
├── processed/           # JSON summaries produced by the preparation scripts
├── annotations/
│   ├── xbd_yolo/        # YOLO-format detection dataset (hard-linked images)
│   └── building_crops/  # 96x96 building crops labelled with xBD damage types
├── train/               # prepared segmentation tiles (train split)
├── validation/          # prepared segmentation tiles (validation split)
├── test/                # prepared segmentation tiles (held-out test split)
└── README.md
```

## Regenerating everything

```bash
python scripts/download_datasets.py --dataset all   # fetch the real data
python scripts/verify_datasets.py                    # record what is really on disk
python scripts/prepare_dataset.py --dataset all      # build the training sets
python scripts/train_models.py --all                 # train the three models
```

## Prepared tile format

For every segmentation tile three files are written:

| File | Content |
|---|---|
| `<chip>_c<n>.jpg` | 256 x 256 RGB tile |
| `<chip>_c<n>_mask.png` | flood mask, 0 = no flood, 255 = flood |
| `<chip>_c<n>_valid.png` | valid-pixel mask, 255 = labelled, 0 = no data (`-1` in the source) |

The valid-pixel mask is used to exclude Sen1Floods11's *unknown* regions from
the training loss **and** from every reported metric.

## Split policy (no data leakage)

* **Sen1Floods11** — the official `flood_train_data.txt`,
  `flood_valid_data.txt` and `flood_test_data.txt` files are used verbatim at
  the **chip** level.
* **xBD** — the split is created **per chip** and stratified over the events,
  so the pre- and post-disaster imagery of one chip never lands in different
  splits. The damage-classifier split is performed **per source chip** as
  well, never per individual crop.
