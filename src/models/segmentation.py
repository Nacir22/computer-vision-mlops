"""Semantic segmentation model: DeepLabV3-ResNet50 fine-tuned for VOC."""
from __future__ import annotations

import torch.nn as nn
from torchvision.models.segmentation import DeepLabV3_ResNet50_Weights, deeplabv3_resnet50
from torchvision.models.segmentation.deeplabv3 import DeepLabHead
from torchvision.models.segmentation.fcn import FCNHead


def build_segmenter(
    num_classes: int = 21,
    pretrained: bool = True,
    aux_loss: bool = True,
) -> nn.Module:
    """COCO-with-VOC-labels pretrained DeepLabV3 with fresh heads.

    The pretrained checkpoint conveniently already targets the 21 VOC classes;
    heads are still re-initialized when num_classes differs.
    """
    weights = DeepLabV3_ResNet50_Weights.COCO_WITH_VOC_LABELS_V1 if pretrained else None
    model = deeplabv3_resnet50(weights=weights, aux_loss=aux_loss)
    if model.classifier[-1].out_channels != num_classes:
        model.classifier = DeepLabHead(2048, num_classes)
        if aux_loss:
            model.aux_classifier = FCNHead(1024, num_classes)
    return model
