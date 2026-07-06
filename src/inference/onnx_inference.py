"""ONNX Runtime inference wrappers used by the API, benchmark, and demos.

Preprocessing here mirrors the eval transforms exactly (resize → ImageNet
normalize) but in pure NumPy/OpenCV, so the serving container needs no torch.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def available_providers(preferred: list[str] | None = None) -> list[str]:
    """Intersect preferred providers with what this environment offers."""
    import onnxruntime as ort

    installed = ort.get_available_providers()
    if not preferred:
        return ["CPUExecutionProvider"]
    chosen = [p for p in preferred if p in installed]
    return chosen or ["CPUExecutionProvider"]


class OnnxModel:
    """Thin ONNX Runtime session wrapper with graph optimizations on."""

    def __init__(self, model_path: str | Path, providers: list[str] | None = None) -> None:
        import onnxruntime as ort

        self.path = Path(model_path)
        if not self.path.exists():
            raise FileNotFoundError(f"ONNX model not found: {self.path}")
        options = ort.SessionOptions()
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(
            str(self.path), sess_options=options,
            providers=available_providers(providers))
        self.input_name = self.session.get_inputs()[0].name
        self.provider = self.session.get_providers()[0]

    def run(self, batch: np.ndarray) -> list[np.ndarray]:
        return self.session.run(None, {self.input_name: batch})


def preprocess_classification(image_bgr: np.ndarray, image_size: int = 224) -> np.ndarray:
    """BGR uint8 (cv2 image) → (1,3,H,W) float32, ImageNet-normalized."""
    image = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    image = cv2.resize(image, (image_size, image_size), interpolation=cv2.INTER_LINEAR)
    image = image.astype(np.float32) / 255.0
    image = (image - IMAGENET_MEAN) / IMAGENET_STD
    return np.expand_dims(image.transpose(2, 0, 1), 0)


preprocess_segmentation = preprocess_classification  # same recipe, different size


def preprocess_detection(image_bgr: np.ndarray, size: tuple[int, int] = (600, 800)) -> tuple[np.ndarray, float, float]:
    """Detection ONNX graph embeds normalization; feed [0,1] RGB at export size.

    Returns (batch, scale_x, scale_y) so boxes can be mapped back.
    """
    h, w = image_bgr.shape[:2]
    image = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    image = cv2.resize(image, (size[1], size[0]), interpolation=cv2.INTER_LINEAR)
    image = image.astype(np.float32) / 255.0
    batch = np.expand_dims(image.transpose(2, 0, 1), 0)
    return batch, w / size[1], h / size[0]


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))
