"""Round-trip tests that need torch: checkpoint → ONNX export → parity, and a
1-batch training sanity run. Skipped without torch (run these on the training
machine: pytest tests/ -q)."""
from __future__ import annotations

import pytest

from tests.conftest import requires_torch


@requires_torch
def test_export_onnx_parity(tmp_path):
    """Train-free: save an untrained checkpoint, export, compare outputs."""
    import numpy as np
    import torch

    from src.inference.export_onnx import export
    from src.models.classification import build_classifier

    model = build_classifier("resnet18", pretrained=False, freeze_backbone=False)
    ckpt_path = tmp_path / "clf.pt"
    torch.save({"model_state_dict": model.state_dict(), "epoch": 0, "metrics": {},
                "architecture": "resnet18", "num_classes": 20, "image_size": 224},
               ckpt_path)

    onnx_path = export("classification", str(ckpt_path),
                       output=str(tmp_path / "clf.onnx"))
    assert onnx_path.exists()

    # independent parity check through the serving wrapper
    from src.inference.onnx_inference import OnnxModel

    ort_model = OnnxModel(onnx_path)
    x = np.random.rand(1, 3, 224, 224).astype(np.float32)
    ort_out = ort_model.run(x)[0]
    model.eval()
    with torch.no_grad():
        torch_out = model(torch.from_numpy(x)).numpy()
    assert np.abs(torch_out - ort_out).max() < 1e-3


@requires_torch
def test_training_one_batch_smoke(mini_voc, mini_split, tmp_path, monkeypatch):
    """End-to-end sanity: the training loop runs 1 epoch on 2 tiny batches,
    logs to a temp MLflow store, and writes a checkpoint."""
    import yaml

    # point configs at the synthetic dataset + temp dirs
    data_cfg = {
        "dataset": {"root": str(mini_voc), "year": "2007", "image_set": "trainval",
                    "subset_size": None, "download": False},
        "split": {"val_fraction": 0.25, "seed": 42, "output_dir": str(mini_split)},
        "validation": {"min_image_size": 32, "max_aspect_ratio": 6.0, "min_bbox_size": 2},
        "classes": [],
    }
    data_path = tmp_path / "data.yaml"
    data_path.write_text(yaml.safe_dump(data_cfg))

    mlflow_cfg = {"tracking_uri": f"file:{tmp_path / 'mlruns'}",
                  "experiment_name": "smoke",
                  "log": {"params": True, "metrics": True, "artifacts": True,
                          "log_models": False}}
    mlflow_path = tmp_path / "mlflow.yaml"
    mlflow_path.write_text(yaml.safe_dump(mlflow_cfg))

    task_cfg = {
        "task": "classification",
        "data": {"config": str(data_path), "image_size": 64, "batch_size": 2,
                 "num_workers": 0},
        "model": {"architecture": "resnet18", "pretrained": False, "num_classes": 20,
                  "freeze_backbone": False, "unfreeze_at_epoch": -1},
        "training": {"epochs": 1, "optimizer": "adamw", "lr": 1e-3, "backbone_lr": 1e-4,
                     "weight_decay": 1e-4, "scheduler": "none", "warmup_epochs": 0,
                     "mixed_precision": False, "grad_clip_norm": 5.0,
                     "early_stopping": {"patience": 5, "metric": "val_f1_macro",
                                        "mode": "max"},
                     "seed": 42},
        "loss": {"name": "bce_with_logits", "use_pos_weight": False},
        "evaluation": {"decision_threshold": 0.5},
        "checkpoints": {"dir": str(tmp_path / "ckpt"), "filename": "clf_best.pt",
                        "save_last": False},
        "mlflow": {"config": str(mlflow_path), "run_name": "smoke-test"},
    }
    task_path = tmp_path / "classification.yaml"
    task_path.write_text(yaml.safe_dump(task_cfg))

    from src.training.train_classification import main as train_main

    monkeypatch.setattr("sys.argv",
                        ["train", "--config", str(task_path), "--max-batches", "2"])
    monkeypatch.chdir(tmp_path)  # train artifacts land in tmp, not the repo
    train_main()

    assert (tmp_path / "ckpt" / "clf_best.pt").exists()
    assert (tmp_path / "mlruns").exists()
