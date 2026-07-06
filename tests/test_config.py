"""Config loading tests (torch-free)."""
from __future__ import annotations

import pytest

from src.utils.config import Config, load_config


def test_load_real_configs():
    for path in ("configs/data.yaml", "configs/classification.yaml",
                 "configs/detection.yaml", "configs/segmentation.yaml",
                 "configs/inference.yaml", "configs/mlflow.yaml"):
        cfg = load_config(path)
        assert isinstance(cfg, Config)


def test_dotted_access():
    cfg = load_config("configs/classification.yaml")
    assert cfg.model.architecture in ("resnet18", "mobilenet_v3_large")
    assert cfg.get_nested("training.early_stopping.patience") >= 1
    assert cfg.get_nested("does.not.exist", "fallback") == "fallback"


def test_missing_config_raises():
    with pytest.raises(FileNotFoundError):
        load_config("configs/nope.yaml")


def test_task_config_year_override():
    from src.utils.config import load_task_config

    task_cfg, data_cfg = load_task_config("configs/segmentation.yaml")
    assert str(data_cfg.dataset.year) == "2012"  # segmentation forces VOC2012


def test_classes_consistent():
    from src.data.voc_parsing import VOC_CLASSES

    data_cfg = load_config("configs/data.yaml")
    assert list(data_cfg.classes) == VOC_CLASSES
    cls_cfg = load_config("configs/classification.yaml")
    assert cls_cfg.model.num_classes == len(VOC_CLASSES)
    det_cfg = load_config("configs/detection.yaml")
    assert det_cfg.model.num_classes == len(VOC_CLASSES) + 1  # + background
