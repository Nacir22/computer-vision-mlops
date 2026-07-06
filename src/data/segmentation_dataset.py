"""Semantic segmentation dataset over Pascal VOC.

Masks are PNG palette images: pixel values 0=background, 1..20=classes,
255=void border (ignored by the loss via ignore_index=255).
Only ~2,913 VOC2012 images have masks — see configs/segmentation.yaml.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from src.data.voc_parsing import voc_paths


class VOCSegmentationDataset(Dataset):
    def __init__(
        self,
        root: str | Path,
        year: str,
        image_ids: list[str],
        transforms=None,
    ) -> None:
        self.paths = voc_paths(root, year)
        self.image_ids = list(image_ids)
        self.transforms = transforms

    def __len__(self) -> int:
        return len(self.image_ids)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        image_id = self.image_ids[index]
        img_path = self.paths["images"] / f"{image_id}.jpg"
        mask_path = self.paths["masks"] / f"{image_id}.png"

        image = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(f"Could not read image: {img_path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        # PIL keeps palette indices (class ids); cv2 would decode RGB colors.
        mask = np.array(Image.open(mask_path), dtype=np.uint8)

        if self.transforms is not None:
            transformed = self.transforms(image=image, mask=mask)
            image, mask = transformed["image"], transformed["mask"]
            mask = mask.long() if isinstance(mask, torch.Tensor) else torch.from_numpy(mask).long()
        else:
            image = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0
            mask = torch.from_numpy(mask).long()

        return image, mask
