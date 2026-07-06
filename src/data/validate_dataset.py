"""Validate the prepared VOC dataset: directories, images, annotations, masks.

Checks performed:
  - expected directory layout exists
  - every image in the subset opens and is non-trivially sized
  - every annotation XML parses, classes are known, boxes are inside the
    image, non-degenerate, and xmin<xmax / ymin<ymax
  - (optional) segmentation masks exist, decode, and match image dimensions

Exits non-zero if hard errors are found — usable as a pipeline gate.

Usage:
    python src/data/validate_dataset.py --config configs/data.yaml
    python src/data/validate_dataset.py --config configs/data.yaml --check-masks
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from src.data.voc_parsing import CLASS_TO_IDX, load_ids, parse_annotation, voc_paths
from src.utils.config import load_config
from src.utils.logger import get_logger

logger = get_logger("validate_dataset")


def validate(config_path: str, check_masks: bool = False, split_json: str | None = None) -> dict:
    cfg = load_config(config_path)
    year = str(cfg.dataset.year)
    paths = voc_paths(cfg.dataset.root, year)

    report: dict = {"errors": [], "warnings": [], "checked_images": 0, "checked_boxes": 0,
                    "checked_masks": 0}

    # --- directory layout ---
    for key in ("images", "annotations"):
        if not paths[key].is_dir():
            report["errors"].append(f"Missing directory: {paths[key]}")
    if report["errors"]:
        return report

    # --- resolve subset ---
    if split_json is None:
        split_json = str(Path(cfg.split.output_dir) / f"voc{year}_{cfg.dataset.image_set}_subset.json")
    if Path(split_json).exists():
        ids = load_ids(split_json)
        logger.info("Validating %d images from %s", len(ids), split_json)
    else:
        ids = sorted(p.stem for p in paths["images"].glob("*.jpg"))
        report["warnings"].append(f"No subset file at {split_json}; validating all {len(ids)} images")

    min_side = cfg.validation.min_image_size
    max_ar = cfg.validation.max_aspect_ratio
    min_box = cfg.validation.min_bbox_size

    for image_id in ids:
        img_path = paths["images"] / f"{image_id}.jpg"
        ann_path = paths["annotations"] / f"{image_id}.xml"

        if not img_path.exists():
            report["errors"].append(f"Missing image: {img_path.name}")
            continue
        if not ann_path.exists():
            report["errors"].append(f"Missing annotation: {ann_path.name}")
            continue

        # image integrity
        try:
            with Image.open(img_path) as im:
                im.verify()
            with Image.open(img_path) as im:
                w, h = im.size
                mode = im.mode
        except Exception as exc:
            report["errors"].append(f"Corrupt image {img_path.name}: {exc}")
            continue

        if min(w, h) < min_side:
            report["errors"].append(f"{image_id}: image too small ({w}x{h})")
        if max(w, h) / max(min(w, h), 1) > max_ar:
            report["warnings"].append(f"{image_id}: extreme aspect ratio {w}x{h}")
        if mode not in ("RGB", "L"):
            report["warnings"].append(f"{image_id}: unusual mode {mode}")

        # annotation integrity
        try:
            ann = parse_annotation(ann_path)
        except Exception as exc:
            report["errors"].append(f"Bad XML {ann_path.name}: {exc}")
            continue

        if (ann.width, ann.height) != (w, h):
            report["warnings"].append(
                f"{image_id}: XML size {ann.width}x{ann.height} != image {w}x{h}")
        if not ann.objects:
            report["warnings"].append(f"{image_id}: no objects")

        for obj in ann.objects:
            if obj.name not in CLASS_TO_IDX:
                report["errors"].append(f"{image_id}: unknown class '{obj.name}'")
                continue
            x1, y1, x2, y2 = obj.bbox
            if not (0 <= x1 < x2 <= w + 1 and 0 <= y1 < y2 <= h + 1):
                report["errors"].append(f"{image_id}: box out of bounds {obj.bbox} in {w}x{h}")
            elif (x2 - x1) < min_box or (y2 - y1) < min_box:
                report["errors"].append(f"{image_id}: degenerate box {obj.bbox}")
            report["checked_boxes"] += 1

        # segmentation mask (optional)
        if check_masks:
            mask_path = paths["masks"] / f"{image_id}.png"
            if mask_path.exists():
                try:
                    mask = np.array(Image.open(mask_path))
                    if mask.shape[:2] != (h, w):
                        report["errors"].append(
                            f"{image_id}: mask shape {mask.shape[:2]} != image {h, w}")
                    valid = set(np.unique(mask)) - set(range(21)) - {255}
                    if valid:
                        report["errors"].append(f"{image_id}: unexpected mask values {valid}")
                    report["checked_masks"] += 1
                except Exception as exc:
                    report["errors"].append(f"Corrupt mask {mask_path.name}: {exc}")

        report["checked_images"] += 1

    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/data.yaml")
    parser.add_argument("--check-masks", action="store_true")
    parser.add_argument("--split-json", default=None)
    parser.add_argument("--report-out", default="data/processed/validation_report.json")
    args = parser.parse_args()

    report = validate(args.config, args.check_masks, args.split_json)

    out = Path(args.report_out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)

    logger.info("Checked %d images, %d boxes, %d masks",
                report["checked_images"], report["checked_boxes"], report["checked_masks"])
    logger.info("%d errors, %d warnings — full report: %s",
                len(report["errors"]), len(report["warnings"]), out)
    for err in report["errors"][:20]:
        logger.error(err)
    if report["errors"]:
        sys.exit(1)
    logger.info("Dataset validation PASSED")


if __name__ == "__main__":
    main()
