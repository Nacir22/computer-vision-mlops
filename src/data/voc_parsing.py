"""Shared Pascal VOC parsing helpers (XML annotations → typed records).

Kept dependency-light (stdlib xml + PIL only) so the validation and stats
tooling can run before torch is even installed.
"""
from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

VOC_CLASSES = [
    "aeroplane", "bicycle", "bird", "boat", "bottle", "bus", "car", "cat",
    "chair", "cow", "diningtable", "dog", "horse", "motorbike", "person",
    "pottedplant", "sheep", "sofa", "train", "tvmonitor",
]
CLASS_TO_IDX = {name: i for i, name in enumerate(VOC_CLASSES)}


@dataclass
class VOCObject:
    name: str
    bbox: tuple[float, float, float, float]  # xmin, ymin, xmax, ymax
    difficult: bool = False


@dataclass
class VOCAnnotation:
    image_id: str
    width: int
    height: int
    objects: list[VOCObject] = field(default_factory=list)

    @property
    def labels(self) -> list[int]:
        """0-based class indices present in this image (deduplicated)."""
        return sorted({CLASS_TO_IDX[o.name] for o in self.objects if o.name in CLASS_TO_IDX})


def voc_paths(root: str | Path, year: str) -> dict[str, Path]:
    """Standard VOCdevkit layout paths."""
    base = Path(root) / "VOCdevkit" / f"VOC{year}"
    return {
        "base": base,
        "images": base / "JPEGImages",
        "annotations": base / "Annotations",
        "masks": base / "SegmentationClass",
        "sets": base / "ImageSets" / "Main",
        "seg_sets": base / "ImageSets" / "Segmentation",
    }


def parse_annotation(xml_path: str | Path) -> VOCAnnotation:
    """Parse one VOC XML annotation file."""
    xml_path = Path(xml_path)
    tree = ET.parse(xml_path)
    root = tree.getroot()

    size = root.find("size")
    width = int(size.findtext("width", "0"))
    height = int(size.findtext("height", "0"))

    objects: list[VOCObject] = []
    for obj in root.iter("object"):
        name = obj.findtext("name", "").strip()
        difficult = obj.findtext("difficult", "0").strip() == "1"
        bb = obj.find("bndbox")
        bbox = (
            float(bb.findtext("xmin", "0")),
            float(bb.findtext("ymin", "0")),
            float(bb.findtext("xmax", "0")),
            float(bb.findtext("ymax", "0")),
        )
        objects.append(VOCObject(name=name, bbox=bbox, difficult=difficult))

    return VOCAnnotation(image_id=xml_path.stem, width=width, height=height, objects=objects)


def load_ids(split_json: str | Path) -> list[str]:
    """Load an image-ID list produced by download_voc.py / preprocessing.py."""
    import json

    with Path(split_json).open("r", encoding="utf-8") as fh:
        payload = json.load(fh)
    return payload["ids"]
