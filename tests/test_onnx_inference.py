"""ONNX Runtime inference tests (torch-free — use the hand-built tiny model)."""
from __future__ import annotations

import numpy as np
import pytest

from src.inference.onnx_inference import (
    OnnxModel,
    available_providers,
    preprocess_classification,
    sigmoid,
)


def test_available_providers_falls_back_to_cpu():
    assert available_providers(["NotARealProvider"]) == ["CPUExecutionProvider"]
    assert "CPUExecutionProvider" in available_providers(
        ["CUDAExecutionProvider", "CPUExecutionProvider"])


def test_onnx_model_run(tiny_onnx_classifier):
    model = OnnxModel(tiny_onnx_classifier)
    out = model.run(np.random.rand(2, 3, 224, 224).astype(np.float32))
    assert out[0].shape == (2, 20)


def test_missing_model_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        OnnxModel(tmp_path / "missing.onnx")


def test_preprocess_classification_shape_and_norm():
    image = np.full((100, 150, 3), 128, dtype=np.uint8)
    batch = preprocess_classification(image, 224)
    assert batch.shape == (1, 3, 224, 224)
    assert batch.dtype == np.float32
    # 128/255 normalized with ImageNet stats is roughly in [-1, 1]
    assert -2.5 < batch.mean() < 2.5


def test_sigmoid_bounds():
    x = np.array([-50.0, 0.0, 50.0])
    s = sigmoid(x)
    assert s[0] < 1e-6 and abs(s[1] - 0.5) < 1e-9 and s[2] > 1 - 1e-6
