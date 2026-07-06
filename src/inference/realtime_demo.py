"""Webcam / video real-time demo with ONNX Runtime (classification or detection).

Requires a display; runs at whatever FPS your CPU/GPU manages (the FPS counter
is drawn on the frame — honest numbers only).

Usage:
    python src/inference/realtime_demo.py --task detection            # webcam 0
    python src/inference/realtime_demo.py --task classification --source video.mp4
"""
from __future__ import annotations

import argparse
import time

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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", default="detection", choices=["classification", "detection"])
    parser.add_argument("--source", default="0", help="Webcam index or video path")
    parser.add_argument("--config", default="configs/inference.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    model = OnnxModel(cfg.models[args.task]["onnx_path"], list(cfg.benchmark.providers))
    source = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise SystemExit(f"Could not open source: {args.source}")

    fps_smooth = 0.0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t0 = time.perf_counter()

        if args.task == "classification":
            batch = preprocess_classification(frame, cfg.models.classification.image_size)
            probs = sigmoid(model.run(batch)[0][0])
            top = np.argsort(probs)[::-1][:3]
            for rank, idx in enumerate(top):
                cv2.putText(frame, f"{VOC_CLASSES[idx]}: {probs[idx]:.2f}",
                            (10, 60 + rank * 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                            (0, 255, 0), 2)
        else:
            batch, sx, sy = preprocess_detection(frame)
            boxes, labels, scores = model.run(batch)[:3]
            for box, label, score in zip(boxes, labels, scores):
                if score < cfg.models.detection.score_threshold:
                    continue
                x1, y1, x2, y2 = (int(box[0] * sx), int(box[1] * sy),
                                  int(box[2] * sx), int(box[3] * sy))
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(frame, f"{VOC_CLASSES[int(label) - 1]} {score:.2f}",
                            (x1, max(y1 - 6, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                            (0, 255, 0), 2)

        dt = time.perf_counter() - t0
        fps_smooth = 0.9 * fps_smooth + 0.1 * (1.0 / max(dt, 1e-6))
        cv2.putText(frame, f"{fps_smooth:.1f} FPS ({model.provider})", (10, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 200, 255), 2)
        cv2.imshow("cv-mlops demo (q to quit)", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
