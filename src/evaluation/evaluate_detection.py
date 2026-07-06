"""Standalone detection evaluation: COCO-style mAP + per-class AP + latency.

Usage:
    python src/evaluation/evaluate_detection.py \
        --checkpoint models/checkpoints/detection_best.pt \
        --config configs/detection.yaml
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from src.data.voc_parsing import VOC_CLASSES
from src.models.detection import build_detector
from src.training.common import load_checkpoint
from src.training.metrics import build_map_metric
from src.training.train_detection import build_dataloaders
from src.utils.config import load_task_config
from src.utils.device import device_summary, get_device
from src.utils.logger import get_logger

logger = get_logger("evaluate_detection")


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="models/checkpoints/detection_best.pt")
    parser.add_argument("--config", default="configs/detection.yaml")
    parser.add_argument("--out", default="data/processed/eval_detection.json")
    args = parser.parse_args()

    task_cfg, data_cfg = load_task_config(args.config)
    device = get_device()
    _, val_loader = build_dataloaders(task_cfg, data_cfg)

    model = build_detector(num_classes=task_cfg.model.num_classes, pretrained=False)
    load_checkpoint(args.checkpoint, model)
    model.to(device).eval()

    metric = build_map_metric()
    latencies = []
    n_images = 0
    for images, targets in val_loader:
        images_dev = [img.to(device) for img in images]
        t0 = time.perf_counter()
        outputs = model(images_dev)
        if device.type == "cuda":
            torch.cuda.synchronize()
        latencies.append((time.perf_counter() - t0) * 1000 / len(images))
        n_images += len(images)
        preds = [{k: v.cpu() for k, v in o.items()} for o in outputs]
        gts = [{"boxes": t["boxes"], "labels": t["labels"]} for t in targets]
        metric.update(preds, gts)

    result = metric.compute()
    per_class_ap = {}
    if "map_per_class" in result and result["map_per_class"].numel() > 1:
        classes = result.get("classes")
        for i, ap in enumerate(result["map_per_class"].tolist()):
            cls_idx = int(classes[i]) - 1 if classes is not None else i
            if 0 <= cls_idx < len(VOC_CLASSES):
                per_class_ap[VOC_CLASSES[cls_idx]] = round(float(ap), 4)

    import numpy as np

    report = {
        "device": device_summary(),
        "num_val_images": n_images,
        "map_50": round(float(result["map_50"]), 4),
        "map_75": round(float(result["map_75"]), 4),
        "mar_100": round(float(result["mar_100"]), 4),
        "per_class_ap": per_class_ap,
        "latency_ms_per_image_mean": round(float(np.mean(latencies)), 2),
        "fps": round(1000.0 / float(np.mean(latencies)), 2),
        "checkpoint": args.checkpoint,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    logger.info("mAP@0.5=%.4f | mAP@0.75=%.4f | %.1f ms/img (%.1f FPS) on %s",
                report["map_50"], report["map_75"],
                report["latency_ms_per_image_mean"], report["fps"], report["device"])
    logger.info("Report → %s", out)


if __name__ == "__main__":
    main()
