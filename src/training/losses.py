"""Loss functions. Kept minimal: the models mostly bring their own losses
(Faster R-CNN returns a loss dict; DeepLabV3 uses CE with ignore_index)."""
from __future__ import annotations

import torch
import torch.nn as nn


def build_classification_loss(pos_weight: torch.Tensor | None = None) -> nn.Module:
    """Multi-label BCE with optional per-class positive weights (imbalance)."""
    return nn.BCEWithLogitsLoss(pos_weight=pos_weight)


def build_segmentation_loss(ignore_index: int = 255) -> nn.Module:
    """Pixel-wise cross entropy ignoring VOC's void border label (255)."""
    return nn.CrossEntropyLoss(ignore_index=ignore_index)


class SegmentationLossWithAux(nn.Module):
    """DeepLabV3 main + auxiliary head loss: L = L_main + w * L_aux."""

    def __init__(self, aux_weight: float = 0.4, ignore_index: int = 255) -> None:
        super().__init__()
        self.ce = nn.CrossEntropyLoss(ignore_index=ignore_index)
        self.aux_weight = aux_weight

    def forward(self, outputs: dict[str, torch.Tensor], target: torch.Tensor) -> torch.Tensor:
        loss = self.ce(outputs["out"], target)
        if "aux" in outputs and self.aux_weight > 0:
            loss = loss + self.aux_weight * self.ce(outputs["aux"], target)
        return loss
