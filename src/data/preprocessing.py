"""Create and persist the train/val split.

Multi-label stratification is approximated with iterative assignment on the
rarest class per image (good enough at VOC scale, avoids an extra dependency).
The split is saved as JSON and reused by every training script → reproducible.

Usage:
    python src/data/preprocessing.py --config configs/data.yaml
"""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

from src.data.voc_parsing import load_ids, parse_annotation, voc_paths
from src.utils.config import load_config
from src.utils.logger import get_logger

logger = get_logger("preprocessing")


def stratified_multilabel_split(
    ids: list[str], labels_per_id: dict[str, list[int]], val_fraction: float, seed: int
) -> tuple[list[str], list[str]]:
    """Approximate stratified split for multi-label data.

    Groups images by their rarest label, then splits each group — keeps rare
    classes represented in both train and val.
    """
    class_freq = Counter(lbl for labels in labels_per_id.values() for lbl in labels)
    rng = random.Random(seed)

    groups: dict[int, list[str]] = {}
    for image_id in ids:
        labels = labels_per_id.get(image_id, [])
        key = min(labels, key=lambda c: class_freq[c]) if labels else -1
        groups.setdefault(key, []).append(image_id)

    train_ids: list[str] = []
    val_ids: list[str] = []
    for _, group in sorted(groups.items()):
        group = sorted(group)
        rng.shuffle(group)
        n_val = max(1, round(len(group) * val_fraction)) if len(group) > 1 else 0
        val_ids.extend(group[:n_val])
        train_ids.extend(group[n_val:])

    rng.shuffle(train_ids)
    return train_ids, val_ids


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/data.yaml")
    parser.add_argument("--split-json", default=None, help="Subset ID list to split")
    args = parser.parse_args()

    cfg = load_config(args.config)
    year = str(cfg.dataset.year)
    paths = voc_paths(cfg.dataset.root, year)
    out_dir = Path(cfg.split.output_dir)

    subset_json = args.split_json or str(out_dir / f"voc{year}_{cfg.dataset.image_set}_subset.json")
    ids = load_ids(subset_json)
    logger.info("Splitting %d images (val_fraction=%.2f, seed=%d)",
                len(ids), cfg.split.val_fraction, cfg.split.seed)

    labels_per_id = {
        i: parse_annotation(paths["annotations"] / f"{i}.xml").labels for i in ids
    }
    train_ids, val_ids = stratified_multilabel_split(
        ids, labels_per_id, cfg.split.val_fraction, cfg.split.seed)

    out_path = out_dir / f"voc{year}_{cfg.dataset.image_set}_trainval_split.json"
    with out_path.open("w", encoding="utf-8") as fh:
        json.dump({
            "meta": {"year": year, "image_set": cfg.dataset.image_set,
                     "val_fraction": cfg.split.val_fraction, "seed": cfg.split.seed},
            "train": sorted(train_ids),
            "val": sorted(val_ids),
        }, fh, indent=2)

    logger.info("train=%d  val=%d  → %s", len(train_ids), len(val_ids), out_path)


def load_split(split_path: str | Path) -> tuple[list[str], list[str]]:
    """Load a persisted train/val split."""
    with Path(split_path).open("r", encoding="utf-8") as fh:
        payload = json.load(fh)
    return payload["train"], payload["val"]


if __name__ == "__main__":
    main()
