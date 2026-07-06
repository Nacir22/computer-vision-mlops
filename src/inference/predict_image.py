"""CLI single-image prediction using the exported ONNX models.

Usage:
    python src/inference/predict_image.py --task classification --image path/to/img.jpg
    python src/inference/predict_image.py --task detection --image img.jpg --save-vis out.png
"""
from __future__ import annotations

import argparse
import json

import cv2
import numpy as np

from src.data.voc_parsing import VOC_CLASSES
from src.inference.onnx_inference import (
    OnnxModel,
    preprocess_classification,
    preprocess_detection,
    sigmoid,
)
from src.utils.config import load_config
from src.utils.logger import get_logger

logger = get_logger("predict_image")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True,
                        choices=["classification", "detection", "segmentation"])
    parser.add_argument("--image", required=True)
    parser.add_argument("--config", default="configs/inference.yaml")
    parser.add_argument("--save-vis", default=None, help="Save visualization PNG")
    args = parser.parse_args()

    cfg = load_config(args.config)
    model = OnnxModel(cfg.models[args.task]["onnx_path"], list(cfg.benchmark.providers))
    image = cv2.imread(args.image, cv2.IMREAD_COLOR)
    if image is None:
        raise SystemExit(f"Could not read image: {args.image}")

    if args.task == "classification":
        batch = preprocess_classification(image, cfg.models.classification.image_size)
        probs = sigmoid(model.run(batch)[0][0])
        threshold = cfg.models.classification.decision_threshold
        result = {VOC_CLASSES[i]: round(float(p), 4)
                  for i, p in enumerate(probs) if p >= threshold}
        if not result:
            top = int(np.argmax(probs))
            result = {VOC_CLASSES[top]: round(float(probs[top]), 4)}
        print(json.dumps(result, indent=2))

    elif args.task == "detection":
        batch, sx, sy = preprocess_detection(image)
        boxes, labels, scores = model.run(batch)[:3]
        threshold = cfg.models.detection.score_threshold
        keep = scores >= threshold
        result = [{"label": VOC_CLASSES[int(l) - 1], "confidence": round(float(s), 4),
                   "box": [round(float(b[0]) * sx, 1), round(float(b[1]) * sy, 1),
                           round(float(b[2]) * sx, 1), round(float(b[3]) * sy, 1)]}
                  for b, l, s in zip(boxes[keep], labels[keep], scores[keep])]
        print(json.dumps(result, indent=2))
        if args.save_vis:
            from src.utils.visualization import draw_boxes

            rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            draw_boxes(rgb, np.array([r["box"] for r in result]),
                       [VOC_CLASSES.index(r["label"]) for r in result],
                       [r["confidence"] for r in result], VOC_CLASSES, args.save_vis)
            logger.info("Saved visualization → %s", args.save_vis)

    else:  # segmentation
        size = cfg.models.segmentation.image_size
        batch = preprocess_classification(image, size)
        logits = model.run(batch)[0][0]
        mask = np.argmax(logits, axis=0).astype(np.uint8)
        present = {VOC_CLASSES[c - 1]: round(float((mask == c).mean()), 4)
                   for c in np.unique(mask) if c != 0}
        print(json.dumps(present, indent=2))
        if args.save_vis:
            from src.utils.visualization import overlay_mask

            rgb = cv2.cvtColor(cv2.resize(image, (size, size)), cv2.COLOR_BGR2RGB)
            overlay_mask(rgb, mask, args.save_vis)
            logger.info("Saved visualization → %s", args.save_vis)


if __name__ == "__main__":
    main()
