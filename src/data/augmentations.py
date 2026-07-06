"""Albumentations transform factories for all three tasks.

Deliberately modest: flip, crop, color jitter, blur/noise, small rotation.
Detection uses bbox-safe transforms (pascal_voc format); segmentation uses
mask-safe ones. Parameters are config-overridable via the `aug` dict.
"""
from __future__ import annotations

from typing import Any

import albumentations as A
from albumentations.pytorch import ToTensorV2

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def classification_transforms(image_size: int = 224, train: bool = True,
                              aug: dict[str, Any] | None = None) -> A.Compose:
    aug = aug or {}
    if not train:
        return A.Compose([
            A.Resize(image_size, image_size),
            A.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            ToTensorV2(),
        ])
    return A.Compose([
        A.RandomResizedCrop(size=(image_size, image_size),
                            scale=aug.get("crop_scale", (0.7, 1.0))),
        A.HorizontalFlip(p=0.5),
        A.Rotate(limit=aug.get("rotate_limit", 10), p=0.3),
        A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.5),
        A.OneOf([
            A.GaussianBlur(blur_limit=(3, 5)),
            A.GaussNoise(std_range=(0.02, 0.1)),
        ], p=0.2),
        A.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ToTensorV2(),
    ])


def detection_transforms(train: bool = True, aug: dict[str, Any] | None = None) -> A.Compose:
    """Bbox-safe transforms. No resize here — Faster R-CNN's internal
    GeneralizedRCNNTransform handles resizing + normalization, so we only
    convert to tensor and do geometric/photometric augmentation."""
    aug = aug or {}
    bbox_params = A.BboxParams(format="pascal_voc", label_fields=["labels"],
                               min_visibility=0.3)
    if not train:
        return A.Compose([
            A.Normalize(mean=0, std=1, max_pixel_value=255.0),  # just scale to [0,1]
            ToTensorV2(),
        ], bbox_params=bbox_params)
    return A.Compose([
        A.HorizontalFlip(p=0.5),
        A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.4),
        A.OneOf([
            A.GaussianBlur(blur_limit=(3, 5)),
            A.GaussNoise(std_range=(0.02, 0.08)),
        ], p=0.15),
        A.Normalize(mean=0, std=1, max_pixel_value=255.0),
        ToTensorV2(),
    ], bbox_params=bbox_params)


def segmentation_transforms(image_size: int = 480, train: bool = True,
                            aug: dict[str, Any] | None = None) -> A.Compose:
    """Mask-safe transforms; masks pass through nearest-neighbor resampling."""
    aug = aug or {}
    if not train:
        return A.Compose([
            A.Resize(image_size, image_size),
            A.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            ToTensorV2(),
        ])
    return A.Compose([
        A.RandomScale(scale_limit=aug.get("scale_limit", 0.25), p=0.5),
        A.PadIfNeeded(image_size, image_size, border_mode=0, fill=0, fill_mask=255),
        A.RandomCrop(image_size, image_size),
        A.HorizontalFlip(p=0.5),
        A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.4),
        A.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ToTensorV2(),
    ])
