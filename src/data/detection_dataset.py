"""Object detection dataset over Pascal VOC (TorchVision detection format).

Targets follow the Faster R-CNN convention:
    {"boxes": FloatTensor[N,4] xyxy, "labels": Int64Tensor[N] (1..20, 0=background),
     "image_id", "area", "iscrowd"}
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from src.data.voc_parsing import CLASS_TO_IDX, parse_annotation, voc_paths


class VOCDetectionDataset(Dataset):
    def __init__(
        self,
        root: str | Path,
        year: str,
        image_ids: list[str],
        transforms=None,
        include_difficult: bool = False,
    ) -> None:
        self.paths = voc_paths(root, year)
        self.image_ids = list(image_ids)
        self.transforms = transforms
        self.include_difficult = include_difficult

    def __len__(self) -> int:
        return len(self.image_ids)

    def __getitem__(self, index: int):
        image_id = self.image_ids[index]
        img_path = self.paths["images"] / f"{image_id}.jpg"
        image = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(f"Could not read image: {img_path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        h, w = image.shape[:2]

        ann = parse_annotation(self.paths["annotations"] / f"{image_id}.xml")
        boxes: list[list[float]] = []
        labels: list[int] = []
        for obj in ann.objects:
            if not self.include_difficult and obj.difficult:
                continue
            x1, y1, x2, y2 = obj.bbox
            # clamp to image bounds; VOC boxes are 1-based inclusive
            x1, y1 = max(0.0, x1 - 1), max(0.0, y1 - 1)
            x2, y2 = min(float(w), x2), min(float(h), y2)
            if x2 <= x1 or y2 <= y1:
                continue
            boxes.append([x1, y1, x2, y2])
            labels.append(CLASS_TO_IDX[obj.name] + 1)  # shift: 0 is background

        if self.transforms is not None:
            transformed = self.transforms(image=image, bboxes=boxes, labels=labels)
            image = transformed["image"]
            boxes = [list(b) for b in transformed["bboxes"]]
            labels = list(transformed["labels"])
        else:
            image = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0

        boxes_t = torch.as_tensor(boxes, dtype=torch.float32).reshape(-1, 4)
        labels_t = torch.as_tensor(labels, dtype=torch.int64)
        area = (boxes_t[:, 2] - boxes_t[:, 0]) * (boxes_t[:, 3] - boxes_t[:, 1])

        target = {
            "boxes": boxes_t,
            "labels": labels_t,
            "image_id": torch.tensor(index),
            "area": area,
            "iscrowd": torch.zeros(len(labels), dtype=torch.int64),
        }
        return image, target


def detection_collate(batch):
    """Variable-size images → list-based batching (TorchVision detection API)."""
    return tuple(zip(*batch))
