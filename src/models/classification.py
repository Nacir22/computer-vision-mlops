"""Multi-label classification models: fine-tuned ResNet18 / MobileNetV3."""
from __future__ import annotations

import torch
import torch.nn as nn
from torchvision import models


def build_classifier(
    architecture: str = "resnet18",
    num_classes: int = 20,
    pretrained: bool = True,
    freeze_backbone: bool = True,
) -> nn.Module:
    """Build an ImageNet-pretrained classifier with a fresh head.

    freeze_backbone=True freezes everything except the new head — stage-1
    training. Call unfreeze_last_block(model) at `unfreeze_at_epoch`.
    """
    if architecture == "resnet18":
        weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.resnet18(weights=weights)
        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, num_classes)
        head = model.fc
    elif architecture == "mobilenet_v3_large":
        weights = models.MobileNet_V3_Large_Weights.IMAGENET1K_V2 if pretrained else None
        model = models.mobilenet_v3_large(weights=weights)
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_features, num_classes)
        head = model.classifier[-1]
    else:
        raise ValueError(f"Unsupported architecture: {architecture}")

    if freeze_backbone:
        for param in model.parameters():
            param.requires_grad = False
        for param in head.parameters():
            param.requires_grad = True

    return model


def unfreeze_last_block(model: nn.Module, architecture: str = "resnet18") -> list[str]:
    """Unfreeze the final backbone stage for stage-2 fine-tuning.

    Returns the names of newly-unfrozen parameter groups (for logging).
    """
    unfrozen: list[str] = []
    if architecture == "resnet18":
        targets = ("layer4",)
    elif architecture == "mobilenet_v3_large":
        targets = ("features.13", "features.14", "features.15", "features.16")
    else:
        raise ValueError(f"Unsupported architecture: {architecture}")

    for name, param in model.named_parameters():
        if any(name.startswith(t) for t in targets):
            if not param.requires_grad:
                param.requires_grad = True
                unfrozen.append(name)
    return unfrozen


def head_and_backbone_params(model: nn.Module) -> tuple[list[torch.nn.Parameter], list[torch.nn.Parameter]]:
    """Split trainable params into (head, backbone) for per-group LRs."""
    head_params, backbone_params = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if name.startswith(("fc", "classifier")):
            head_params.append(param)
        else:
            backbone_params.append(param)
    return head_params, backbone_params
