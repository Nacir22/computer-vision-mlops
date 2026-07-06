"""Download and prepare a (subsampled) Pascal VOC dataset.

Uses torchvision's VOCDetection/VOCSegmentation downloaders, then optionally
caps the image list to --subset-size for fast local iteration. The chosen
subset (list of image IDs) is written to data/processed/splits/ so every
later stage (training, eval, EDA) sees exactly the same images.

Usage:
    python src/data/download_voc.py --config configs/data.yaml
    python src/data/download_voc.py --config configs/data.yaml --subset-size 1000
    python src/data/download_voc.py --config configs/data.yaml --year 2012 --segmentation
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from torchvision.datasets import VOCDetection, VOCSegmentation

from src.utils.config import load_config
from src.utils.logger import get_logger

logger = get_logger("download_voc")


def download_voc(
    root: str | Path,
    year: str = "2007",
    image_set: str = "trainval",
    segmentation: bool = False,
    download: bool = True,
):
    """Download VOC via torchvision. Returns the dataset object."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    cls = VOCSegmentation if segmentation else VOCDetection
    logger.info("Preparing VOC%s %s (%s) under %s ...", year, image_set,
                "segmentation" if segmentation else "detection", root)
    ds = cls(root=str(root), year=year, image_set=image_set, download=download)
    logger.info("Dataset ready: %d images", len(ds))
    return ds


def build_subset(
    ds,
    subset_size: int | None,
    seed: int,
    segmentation: bool = False,
) -> list[str]:
    """Return a (possibly capped) list of image IDs, deterministic under seed."""
    if segmentation:
        ids = [Path(p).stem for p in ds.images]
    else:
        ids = [Path(p).stem for p in ds.images]
    if subset_size is not None and subset_size < len(ids):
        rng = random.Random(seed)
        ids = sorted(rng.sample(ids, subset_size))
        logger.info("Subsampled to %d images (seed=%d)", len(ids), seed)
    return ids


def save_split(ids: list[str], out_dir: str | Path, name: str, meta: dict) -> Path:
    """Persist image-ID list + metadata for reproducibility."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{name}.json"
    with out_path.open("w", encoding="utf-8") as fh:
        json.dump({"meta": meta, "ids": ids}, fh, indent=2)
    logger.info("Wrote %s (%d ids)", out_path, len(ids))
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/data.yaml")
    parser.add_argument("--subset-size", type=int, default=None,
                        help="Cap number of images (overrides config)")
    parser.add_argument("--year", default=None, help="Override VOC year (2007/2012)")
    parser.add_argument("--image-set", default=None, help="Override image set")
    parser.add_argument("--segmentation", action="store_true",
                        help="Also prepare the segmentation subset")
    parser.add_argument("--no-download", action="store_true",
                        help="Assume data already present; just build subset lists")
    args = parser.parse_args()

    cfg = load_config(args.config)
    year = str(args.year or cfg.dataset.year)
    image_set = args.image_set or cfg.dataset.image_set
    subset_size = args.subset_size if args.subset_size is not None else cfg.dataset.subset_size
    seed = cfg.split.seed
    root = cfg.dataset.root

    ds = download_voc(root, year, image_set, segmentation=False,
                      download=not args.no_download and cfg.dataset.download)
    ids = build_subset(ds, subset_size, seed)
    save_split(ids, cfg.split.output_dir, f"voc{year}_{image_set}_subset",
               {"year": year, "image_set": image_set, "subset_size": subset_size, "seed": seed})

    if args.segmentation:
        # Segmentation masks exist only for a small subset of VOC images.
        seg_set = "train" if image_set == "trainval" and year == "2012" else image_set
        seg_ds = download_voc(root, year, seg_set, segmentation=True,
                              download=not args.no_download and cfg.dataset.download)
        seg_ids = build_subset(seg_ds, None, seed, segmentation=True)
        save_split(seg_ids, cfg.split.output_dir, f"voc{year}_{seg_set}_seg",
                   {"year": year, "image_set": seg_set, "segmentation": True, "seed": seed})

    logger.info("Done. Next: python src/data/validate_dataset.py --config %s", args.config)


if __name__ == "__main__":
    main()
