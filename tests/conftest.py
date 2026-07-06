"""Shared fixtures: a synthetic mini-VOC dataset and a tiny ONNX model.

Torch-dependent tests are skipped automatically when torch isn't installed
(e.g. in a lightweight CI or serving-only environment) — everything else
still runs, so the API/ONNX path is always tested.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

HAS_TORCH = importlib.util.find_spec("torch") is not None
requires_torch = pytest.mark.skipif(not HAS_TORCH, reason="torch not installed")

VOC_XML_TEMPLATE = """<annotation>
  <filename>{image_id}.jpg</filename>
  <size><width>{w}</width><height>{h}</height><depth>3</depth></size>
  {objects}
</annotation>"""

OBJ_TEMPLATE = """<object>
    <name>{name}</name><difficult>{difficult}</difficult>
    <bndbox><xmin>{x1}</xmin><ymin>{y1}</ymin><xmax>{x2}</xmax><ymax>{y2}</ymax></bndbox>
  </object>"""


@pytest.fixture(scope="session")
def mini_voc(tmp_path_factory) -> Path:
    """Synthetic VOCdevkit with 8 images, boxes and masks — no download needed."""
    import cv2

    root = tmp_path_factory.mktemp("voc")
    base = root / "VOCdevkit" / "VOC2007"
    (base / "JPEGImages").mkdir(parents=True)
    (base / "Annotations").mkdir()
    (base / "SegmentationClass").mkdir()
    (base / "ImageSets" / "Main").mkdir(parents=True)
    (base / "ImageSets" / "Segmentation").mkdir(parents=True)

    rng = np.random.default_rng(0)
    classes = ["dog", "cat", "person", "car"]
    ids = []
    for i in range(8):
        image_id = f"00000{i}"
        ids.append(image_id)
        w, h = 200 + i * 10, 150 + i * 5
        img = rng.integers(0, 255, (h, w, 3), dtype=np.uint8)
        cv2.imwrite(str(base / "JPEGImages" / f"{image_id}.jpg"), img)

        objs = []
        for j in range((i % 3) + 1):
            name = classes[(i + j) % len(classes)]
            x1, y1 = 10 + j * 30, 10 + j * 20
            objs.append(OBJ_TEMPLATE.format(name=name, difficult=0,
                                            x1=x1, y1=y1, x2=x1 + 50, y2=y1 + 40))
        (base / "Annotations" / f"{image_id}.xml").write_text(
            VOC_XML_TEMPLATE.format(image_id=image_id, w=w, h=h, objects="\n".join(objs)))

        # palette-mode mask like real VOC
        from PIL import Image

        mask = np.zeros((h, w), dtype=np.uint8)
        mask[20:60, 20:60] = (i % 20) + 1
        mask[0:5, :] = 255  # void border
        Image.fromarray(mask, mode="P").save(base / "SegmentationClass" / f"{image_id}.png")

    (base / "ImageSets" / "Main" / "trainval.txt").write_text("\n".join(ids))
    (base / "ImageSets" / "Segmentation" / "train.txt").write_text("\n".join(ids[:6]))
    (base / "ImageSets" / "Segmentation" / "val.txt").write_text("\n".join(ids[6:]))
    return root


@pytest.fixture(scope="session")
def mini_split(mini_voc, tmp_path_factory) -> Path:
    """Persisted subset + train/val split over the synthetic dataset."""
    out = tmp_path_factory.mktemp("splits")
    ids = [f"00000{i}" for i in range(8)]
    (out / "voc2007_trainval_subset.json").write_text(
        json.dumps({"meta": {"year": "2007"}, "ids": ids}))
    (out / "voc2007_trainval_trainval_split.json").write_text(
        json.dumps({"meta": {}, "train": ids[:6], "val": ids[6:]}))
    return out


@pytest.fixture(scope="session")
def tiny_onnx_classifier(tmp_path_factory) -> Path:
    """Hand-built ONNX 'classifier' (GlobalAvgPool → MatMul → Add), 20 logits.

    Built with onnx.helper directly — no torch needed — so API/ONNX tests run
    in the lean serving environment too.
    """
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    rng = np.random.default_rng(0)
    weight = numpy_helper.from_array(
        rng.normal(0, 0.1, (3, 20)).astype(np.float32), "W")
    bias = numpy_helper.from_array(np.zeros(20, dtype=np.float32), "B")

    nodes = [
        helper.make_node("GlobalAveragePool", ["input"], ["pooled"]),
        helper.make_node("Flatten", ["pooled"], ["flat"], axis=1),
        helper.make_node("MatMul", ["flat", "W"], ["mm"]),
        helper.make_node("Add", ["mm", "B"], ["output"]),
    ]
    graph = helper.make_graph(
        nodes, "tiny_classifier",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT,
                                       ["batch", 3, 224, 224])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, ["batch", 20])],
        initializer=[weight, bias])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 10
    onnx.checker.check_model(model)

    path = tmp_path_factory.mktemp("onnx") / "classification.onnx"
    onnx.save(model, str(path))
    return path


@pytest.fixture()
def api_client(tiny_onnx_classifier, tmp_path, monkeypatch):
    """FastAPI TestClient wired to the tiny ONNX model via a temp config."""
    import yaml
    from fastapi.testclient import TestClient

    cfg = {
        "models": {
            "classification": {"onnx_path": str(tiny_onnx_classifier),
                               "checkpoint": "unused.pt",
                               "image_size": 224, "decision_threshold": 0.5},
            "detection": {"onnx_path": str(tmp_path / "missing_det.onnx"),
                          "checkpoint": "unused.pt",
                          "score_threshold": 0.5, "max_detections": 100},
            "segmentation": {"onnx_path": str(tmp_path / "missing_seg.onnx"),
                             "checkpoint": "unused.pt", "image_size": 480},
        },
        "onnx_export": {"opset": 17, "dynamic_batch": True,
                        "validate_outputs": True, "atol": 1e-3},
        "benchmark": {"warmup_iterations": 1, "iterations": 3,
                      "batch_sizes": [1], "providers": ["CPUExecutionProvider"]},
        "api": {"host": "0.0.0.0", "port": 8000, "max_upload_mb": 10,
                "allowed_content_types": ["image/jpeg", "image/png"]},
    }
    cfg_path = tmp_path / "inference.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg))
    monkeypatch.setenv("INFERENCE_CONFIG", str(cfg_path))

    from src.api.main import app

    with TestClient(app) as client:
        yield client


@pytest.fixture()
def sample_jpeg() -> bytes:
    import cv2

    rng = np.random.default_rng(1)
    img = rng.integers(0, 255, (120, 160, 3), dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    return buf.tobytes()
