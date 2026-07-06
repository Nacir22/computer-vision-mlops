"""Model-serving services: load ONNX models at startup, run predictions.

The API is torch-free: everything runs through ONNX Runtime + OpenCV,
keeping the serving image small (~600 MB vs ~3 GB with torch).
"""
from __future__ import annotations

import base64
import time
from pathlib import Path

import cv2
import numpy as np

from src.api.schemas import (
    ClassificationResponse,
    ClassPrediction,
    Detection,
    DetectionResponse,
    ModelInfo,
    SegmentationResponse,
)
from src.data.voc_parsing import VOC_CLASSES
from src.inference.onnx_inference import (
    OnnxModel,
    preprocess_classification,
    preprocess_detection,
    sigmoid,
)
from src.utils.config import Config, load_config
from src.utils.logger import get_logger

logger = get_logger("api.services")


class ModelRegistry:
    """Loads whatever ONNX models exist under MODEL_DIR at startup.

    Missing models are fine — endpoints for them return 503. This lets the
    same image serve Tier-1-only or all-tier deployments.
    """

    def __init__(self, config_path: str = "configs/inference.yaml") -> None:
        self.cfg: Config = load_config(config_path)
        self.models: dict[str, OnnxModel] = {}
        for task in ("classification", "detection", "segmentation"):
            path = Path(self.cfg.models[task]["onnx_path"])
            if path.exists():
                try:
                    self.models[task] = OnnxModel(path, list(self.cfg.benchmark.providers))
                    logger.info("Loaded %s model: %s (%s)", task, path,
                                self.models[task].provider)
                except Exception as exc:  # noqa: BLE001 — keep serving what loads
                    logger.error("Failed to load %s model %s: %s", task, path, exc)
            else:
                logger.warning("No %s model at %s — endpoint will return 503", task, path)

    def loaded(self) -> list[str]:
        return sorted(self.models.keys())

    def info(self) -> list[ModelInfo]:
        infos = []
        for task in ("classification", "detection", "segmentation"):
            model = self.models.get(task)
            path = str(self.cfg.models[task]["onnx_path"])
            if model:
                shape = [d if isinstance(d, int) else str(d)
                         for d in model.session.get_inputs()[0].shape]
                infos.append(ModelInfo(task=task, path=path, provider=model.provider,
                                       input_shape=shape, loaded=True))
            else:
                infos.append(ModelInfo(task=task, path=path, provider="-",
                                       input_shape=[], loaded=False))
        return infos

    # ---------- predictions ----------

    def predict_classification(self, image_bgr: np.ndarray) -> ClassificationResponse:
        model = self.models["classification"]
        image_size = self.cfg.models.classification.image_size
        threshold = self.cfg.models.classification.decision_threshold

        t0 = time.perf_counter()
        batch = preprocess_classification(image_bgr, image_size)
        logits = model.run(batch)[0][0]
        latency_ms = (time.perf_counter() - t0) * 1000

        probs = sigmoid(logits)
        preds = [ClassPrediction(label=VOC_CLASSES[i], confidence=round(float(p), 4))
                 for i, p in enumerate(probs) if p >= threshold]
        preds.sort(key=lambda p: -p.confidence)
        if not preds:  # always return the top class, flagged by low confidence
            top = int(np.argmax(probs))
            preds = [ClassPrediction(label=VOC_CLASSES[top],
                                     confidence=round(float(probs[top]), 4))]
        return ClassificationResponse(predictions=preds, threshold=threshold,
                                      latency_ms=round(latency_ms, 2))

    def predict_detection(self, image_bgr: np.ndarray) -> DetectionResponse:
        model = self.models["detection"]
        threshold = self.cfg.models.detection.score_threshold
        max_det = self.cfg.models.detection.max_detections

        t0 = time.perf_counter()
        batch, sx, sy = preprocess_detection(image_bgr)
        boxes, labels, scores = model.run(batch)[:3]
        latency_ms = (time.perf_counter() - t0) * 1000

        detections = []
        for box, label, score in zip(boxes, labels, scores):
            if score < threshold or len(detections) >= max_det:
                continue
            x1, y1, x2, y2 = box
            detections.append(Detection(
                label=VOC_CLASSES[int(label) - 1],  # shift back: 0 is background
                confidence=round(float(score), 4),
                box=[round(float(x1) * sx, 1), round(float(y1) * sy, 1),
                     round(float(x2) * sx, 1), round(float(y2) * sy, 1)],
            ))
        return DetectionResponse(detections=detections, score_threshold=threshold,
                                 latency_ms=round(latency_ms, 2))

    def predict_segmentation(self, image_bgr: np.ndarray,
                             return_mask: bool = False) -> SegmentationResponse:
        model = self.models["segmentation"]
        image_size = self.cfg.models.segmentation.image_size

        t0 = time.perf_counter()
        batch = preprocess_classification(image_bgr, image_size)  # same recipe
        logits = model.run(batch)[0][0]          # (C, H, W)
        mask = np.argmax(logits, axis=0).astype(np.uint8)
        latency_ms = (time.perf_counter() - t0) * 1000

        total = mask.size
        percentages = {
            VOC_CLASSES[c - 1]: round(float((mask == c).sum() / total), 4)
            for c in np.unique(mask) if c != 0
        }

        mask_b64 = None
        if return_mask:
            colored = cv2.applyColorMap(mask * 12, cv2.COLORMAP_JET)
            colored[mask == 0] = 0
            ok, buf = cv2.imencode(".png", colored)
            if ok:
                mask_b64 = base64.b64encode(buf.tobytes()).decode("ascii")

        return SegmentationResponse(class_percentages=percentages,
                                    mask_shape=list(mask.shape),
                                    mask_png_base64=mask_b64,
                                    latency_ms=round(latency_ms, 2))


def decode_upload(data: bytes, max_mb: int = 10) -> np.ndarray:
    """Bytes → BGR image with validation. Raises ValueError on bad input."""
    if len(data) > max_mb * 1024 * 1024:
        raise ValueError(f"File too large (>{max_mb} MB)")
    if not data:
        raise ValueError("Empty file")
    arr = np.frombuffer(data, dtype=np.uint8)
    image = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Could not decode image — is it a valid JPEG/PNG?")
    if min(image.shape[:2]) < 16:
        raise ValueError("Image too small (min side 16px)")
    return image
