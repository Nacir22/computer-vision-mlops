"""Standalone segmentation evaluation: pixel acc, per-class IoU, mIoU, Dice.

Usage:
    python src/evaluation/evaluate_segmentation.py \
        --checkpoint models/checkpoints/segmentation_best.pt \
        --config configs/segmentation.yaml
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from src.data.voc_parsing import VOC_CLASSES
from src.models.segmentation import build_segmenter
from src.training.common import load_checkpoint
from src.training.metrics import SegmentationMetric
from src.training.train_segmentation import build_dataloaders
from src.utils.config import load_task_config
from src.utils.device import device_summary, get_device
from src.utils.logger import get_logger

logger = get_logger("evaluate_segmentation")


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="models/checkpoints/segmentation_best.pt")
    parser.add_argument("--config", default="configs/segmentation.yaml")
    parser.add_argument("--out", default="data/processed/eval_segmentation.json")
    args = parser.parse_args()

    task_cfg, data_cfg = load_task_config(args.config)
    device = get_device()
    _, val_loader = build_dataloaders(task_cfg, data_cfg)

    model = build_segmenter(num_classes=task_cfg.model.num_classes, pretrained=False,
                            aux_loss=task_cfg.model.aux_loss)
    load_checkpoint(args.checkpoint, model)
    model.to(device).eval()

    metric = SegmentationMetric(num_classes=task_cfg.model.num_classes)
    for images, masks in val_loader:
        preds = model(images.to(device))["out"].argmax(dim=1)
        metric.update(preds, masks)
    results = metric.compute()

    class_names = ["background"] + VOC_CLASSES
    per_class = {class_names[i]: round(v, 4)
                 for i, v in results.pop("per_class_iou").items() if i < len(class_names)}
    report = {"device": device_summary(),
              "metrics": {k: round(v, 4) for k, v in results.items()},
              "per_class_iou": per_class,
              "checkpoint": args.checkpoint}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    logger.info("mIoU=%.4f | pixel_acc=%.4f | Dice=%.4f", results["miou"],
                results["pixel_accuracy"], results["mean_dice"])
    logger.info("Report → %s", out)


if __name__ == "__main__":
    main()
