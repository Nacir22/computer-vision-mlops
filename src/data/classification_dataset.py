"""Multi-label classification dataset over Pascal VOC.

Labels are derived from image-level object categories: an image containing a
dog and a car gets a 20-dim multi-hot target with those two classes set.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from src.data.voc_parsing import VOC_CLASSES, parse_annotation, voc_paths


class VOCClassificationDataset(Dataset):
    """Returns (image_tensor, multi_hot_target) pairs."""

    def __init__(
        self,
        root: str | Path,
        year: str,
        image_ids: list[str],
        transforms=None,
        include_difficult: bool = True,
    ) -> None:
        self.paths = voc_paths(root, year)
        self.image_ids = list(image_ids)
        self.transforms = transforms
        self.include_difficult = include_difficult
        self.num_classes = len(VOC_CLASSES)

    def __len__(self) -> int:
        return len(self.image_ids)

    def _load_image(self, image_id: str) -> np.ndarray:
        path = self.paths["images"] / f"{image_id}.jpg"
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(f"Could not read image: {path}")
        return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        image_id = self.image_ids[index]
        image = self._load_image(image_id)
        ann = parse_annotation(self.paths["annotations"] / f"{image_id}.xml")

        target = torch.zeros(self.num_classes, dtype=torch.float32)
        for obj in ann.objects:
            if not self.include_difficult and obj.difficult:
                continue
            target[VOC_CLASSES.index(obj.name)] = 1.0

        if self.transforms is not None:
            image = self.transforms(image=image)["image"]
        else:
            image = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0

        return image, target
