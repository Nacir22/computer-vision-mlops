"""Single entry point for building any task model from a config dict."""
from __future__ import annotations

import torch.nn as nn

from src.models.classification import build_classifier
from src.models.detection import build_detector
from src.models.segmentation import build_segmenter


def create_model(task: str, model_cfg: dict) -> nn.Module:
    """Build a model for `task` ('classification' | 'detection' | 'segmentation')."""
    if task == "classification":
        return build_classifier(
            architecture=model_cfg.get("architecture", "resnet18"),
            num_classes=model_cfg.get("num_classes", 20),
            pretrained=model_cfg.get("pretrained", True),
            freeze_backbone=model_cfg.get("freeze_backbone", True),
        )
    if task == "detection":
        return build_detector(
            num_classes=model_cfg.get("num_classes", 21),
            pretrained=model_cfg.get("pretrained", True),
            trainable_backbone_layers=model_cfg.get("trainable_backbone_layers", 3),
            min_size=model_cfg.get("min_size", 600),
            max_size=model_cfg.get("max_size", 1000),
        )
    if task == "segmentation":
        return build_segmenter(
            num_classes=model_cfg.get("num_classes", 21),
            pretrained=model_cfg.get("pretrained", True),
            aux_loss=model_cfg.get("aux_loss", True),
        )
    raise ValueError(f"Unknown task: {task}")
