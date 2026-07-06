# Data directory

Nothing in `raw/` or `processed/` is committed — everything is reproducible from scripts.

```
data/
├── raw/          # VOCdevkit/ lands here (download_voc.py)
├── processed/
│   ├── splits/   # frozen image-ID lists + train/val split (JSON, committed-safe)
│   ├── stats/    # dataset_stats.json, pos_weight.json, EDA plots
│   └── validation_report.json
└── README.md
```

## Reproduce

```bash
# VOC2007 trainval (~450 MB, ~5,011 images) + subset list
python src/data/download_voc.py --config configs/data.yaml

# quick local iteration: cap at 1,000 images
python src/data/download_voc.py --config configs/data.yaml --subset-size 1000

# validate integrity (gate for the pipeline)
python src/data/validate_dataset.py --config configs/data.yaml

# stats, imbalance analysis, pos_weight for the classification loss
python src/data/dataset_stats.py --config configs/data.yaml

# train/val split (saved to processed/splits/)
python src/data/preprocessing.py --config configs/data.yaml
```

## Why VOC2007, and its limits

- ~5k images / 20 classes: downloads and trains in minutes-to-hours on a single consumer GPU — the whole point of this portfolio project. COCO (~120k images, 80 classes) would multiply every iteration loop by ~25x.
- Class imbalance is real: `person` appears in ~40% of images; `sheep`/`bus` in a few percent. `dataset_stats.py` quantifies it and derives per-class `pos_weight` used by the classification loss.
- Segmentation masks exist for only a small subset (VOC2007: ~422 trainval / VOC2012: ~2,913 images). Segmentation therefore uses VOC2012's seg subset (`configs/segmentation.yaml` overrides the year).
- Results on this subset are portfolio-scale, not comparable to published VOC benchmarks (those train on 07+12 trainval, ~16.5k images).
