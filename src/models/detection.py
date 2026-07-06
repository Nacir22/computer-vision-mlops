"""Object detection model: Faster R-CNN ResNet50-FPN fine-tuned from COCO."""
from __future__ import annotations

import torch.nn as nn
from torchvision.models.detection import FasterRCNN_ResNet50_FPN_Weights, fasterrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor


def build_detector(
    num_classes: int = 21,
    pretrained: bool = True,
    trainable_backbone_layers: int = 3,
    min_size: int = 600,
    max_size: int = 1000,
) -> nn.Module:
    """COCO-pretrained Faster R-CNN with a new VOC-sized box predictor head.

    num_classes includes background (20 VOC classes + 1 = 21).
    Never trained from scratch — see project realism constraints.
    """
    weights = FasterRCNN_ResNet50_FPN_Weights.COCO_V1 if pretrained else None
    model = fasterrcnn_resnet50_fpn(
        weights=weights,
        trainable_backbone_layers=trainable_backbone_layers,
        min_size=min_size,
        max_size=max_size,
    )
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
    return model
