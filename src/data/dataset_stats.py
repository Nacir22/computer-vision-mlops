"""Dataset statistics / EDA: class distribution, image sizes, objects per image,
class imbalance, co-occurrence, and BCE pos_weight computation.

Outputs JSON + plots to data/processed/stats/ (consumed by the EDA notebook
and by training, which reads pos_weight.json for the imbalance-aware loss).

Usage:
    python src/data/dataset_stats.py --config configs/data.yaml
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from src.data.voc_parsing import VOC_CLASSES, load_ids, parse_annotation, voc_paths
from src.utils.config import load_config
from src.utils.logger import get_logger
from src.utils.visualization import plot_class_distribution

logger = get_logger("dataset_stats")


def compute_stats(config_path: str, split_json: str | None = None) -> dict:
    cfg = load_config(config_path)
    year = str(cfg.dataset.year)
    paths = voc_paths(cfg.dataset.root, year)

    if split_json is None:
        split_json = str(Path(cfg.split.output_dir) / f"voc{year}_{cfg.dataset.image_set}_subset.json")
    ids = load_ids(split_json) if Path(split_json).exists() else sorted(
        p.stem for p in paths["annotations"].glob("*.xml"))

    object_counts: Counter = Counter()          # boxes per class
    image_counts: Counter = Counter()           # images containing class
    objects_per_image: list[int] = []
    widths: list[int] = []
    heights: list[int] = []
    box_areas_rel: list[float] = []
    cooccurrence = np.zeros((len(VOC_CLASSES), len(VOC_CLASSES)), dtype=int)

    for image_id in ids:
        ann = parse_annotation(paths["annotations"] / f"{image_id}.xml")
        widths.append(ann.width)
        heights.append(ann.height)
        objects_per_image.append(len(ann.objects))
        present = ann.labels
        for i in present:
            image_counts[VOC_CLASSES[i]] += 1
            for j in present:
                cooccurrence[i, j] += 1
        for obj in ann.objects:
            object_counts[obj.name] += 1
            x1, y1, x2, y2 = obj.bbox
            box_areas_rel.append(((x2 - x1) * (y2 - y1)) / max(ann.width * ann.height, 1))

    n = len(ids)
    # pos_weight for BCEWithLogitsLoss: (negatives / positives) per class
    pos = np.array([image_counts.get(c, 0) for c in VOC_CLASSES], dtype=float)
    pos_weight = np.clip((n - pos) / np.maximum(pos, 1), 1.0, 20.0)  # cap to avoid instability

    stats = {
        "num_images": n,
        "num_objects": int(sum(object_counts.values())),
        "objects_per_image": {
            "mean": float(np.mean(objects_per_image)),
            "median": float(np.median(objects_per_image)),
            "max": int(np.max(objects_per_image)),
        },
        "image_size": {
            "width_mean": float(np.mean(widths)), "height_mean": float(np.mean(heights)),
            "width_range": [int(np.min(widths)), int(np.max(widths))],
            "height_range": [int(np.min(heights)), int(np.max(heights))],
        },
        "bbox_relative_area": {
            "mean": float(np.mean(box_areas_rel)), "median": float(np.median(box_areas_rel)),
            "p10": float(np.percentile(box_areas_rel, 10)),
        },
        "object_counts": dict(object_counts.most_common()),
        "image_counts": {c: image_counts.get(c, 0) for c in VOC_CLASSES},
        "imbalance_ratio": float(max(image_counts.values()) / max(min(
            v for v in image_counts.values() if v > 0), 1)) if image_counts else None,
        "pos_weight": {c: float(w) for c, w in zip(VOC_CLASSES, pos_weight)},
    }
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/data.yaml")
    parser.add_argument("--split-json", default=None)
    parser.add_argument("--out-dir", default="data/processed/stats")
    args = parser.parse_args()

    stats = compute_stats(args.config, args.split_json)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "dataset_stats.json").open("w", encoding="utf-8") as fh:
        json.dump(stats, fh, indent=2)
    with (out_dir / "pos_weight.json").open("w", encoding="utf-8") as fh:
        json.dump(stats["pos_weight"], fh, indent=2)

    plot_class_distribution(stats["object_counts"], out_dir / "class_distribution_objects.png",
                            "Objects per class")
    plot_class_distribution(stats["image_counts"], out_dir / "class_distribution_images.png",
                            "Images containing each class")

    logger.info("Images: %d | Objects: %d | Mean obj/img: %.2f | Imbalance ratio: %.1fx",
                stats["num_images"], stats["num_objects"],
                stats["objects_per_image"]["mean"], stats["imbalance_ratio"] or 0)
    logger.info("Stats + plots written to %s", out_dir)


if __name__ == "__main__":
    main()
