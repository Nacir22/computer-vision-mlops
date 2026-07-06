"""Standalone evaluation of a trained classification checkpoint on the val split.

Usage:
    python src/evaluation/evaluate_classification.py \
        --checkpoint models/checkpoints/classification_best.pt \
        --config configs/classification.yaml
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from src.data.voc_parsing import VOC_CLASSES
from src.models.classification import build_classifier
from src.training.common import load_checkpoint
from src.training.losses import build_classification_loss
from src.training.metrics import per_class_f1
from src.training.train_classification import build_dataloaders, evaluate
from src.utils.config import load_task_config
from src.utils.device import get_device
from src.utils.logger import get_logger

logger = get_logger("evaluate_classification")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="models/checkpoints/classification_best.pt")
    parser.add_argument("--config", default="configs/classification.yaml")
    parser.add_argument("--out", default="data/processed/eval_classification.json")
    args = parser.parse_args()

    task_cfg, data_cfg = load_task_config(args.config)
    device = get_device()
    _, val_loader = build_dataloaders(task_cfg, data_cfg)

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model = build_classifier(architecture=ckpt.get("architecture", "resnet18"),
                             num_classes=ckpt.get("num_classes", 20),
                             pretrained=False, freeze_backbone=False)
    load_checkpoint(args.checkpoint, model)
    model.to(device)

    criterion = build_classification_loss()
    metrics, logits, targets = evaluate(model, val_loader, criterion, device,
                                        task_cfg.evaluation.decision_threshold)
    f1s = per_class_f1(logits, targets, task_cfg.evaluation.decision_threshold)

    report = {"metrics": {k: round(v, 4) for k, v in metrics.items()},
              "per_class_f1": {c: round(float(f), 4) for c, f in zip(VOC_CLASSES, f1s)},
              "checkpoint": args.checkpoint,
              "epoch": ckpt.get("epoch")}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    logger.info("Val metrics: %s", report["metrics"])
    logger.info("Report → %s", out)


if __name__ == "__main__":
    main()
