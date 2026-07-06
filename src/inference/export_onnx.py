"""Export a trained checkpoint to ONNX and validate outputs vs PyTorch.

Usage:
    python src/inference/export_onnx.py --task classification \
        --checkpoint models/checkpoints/classification_best.pt
    python src/inference/export_onnx.py --task segmentation \
        --checkpoint models/checkpoints/segmentation_best.pt
    python src/inference/export_onnx.py --task detection \
        --checkpoint models/checkpoints/detection_best.pt

Notes:
  - classification/segmentation export with a dynamic batch axis
  - detection (Faster R-CNN) exports with fixed batch=1; TorchVision detection
    models trace with data-dependent shapes, so dynamic batching is off
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from src.models.model_factory import create_model
from src.training.common import load_checkpoint
from src.utils.config import load_config
from src.utils.logger import get_logger

logger = get_logger("export_onnx")


class SegWrapper(torch.nn.Module):
    """DeepLabV3 returns a dict; ONNX wants tensors."""

    def __init__(self, model: torch.nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)["out"]


def export(task: str, checkpoint: str, config_path: str = "configs/inference.yaml",
           output: str | None = None) -> Path:
    cfg = load_config(config_path)
    task_cfg = cfg.models[task]
    onnx_path = Path(output or task_cfg["onnx_path"])
    onnx_path.parent.mkdir(parents=True, exist_ok=True)

    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model_meta = {
        "architecture": ckpt.get("architecture"),
        "num_classes": ckpt.get("num_classes"),
    }

    if task == "classification":
        model = create_model(task, {"architecture": ckpt.get("architecture", "resnet18"),
                                    "num_classes": ckpt.get("num_classes", 20),
                                    "pretrained": False, "freeze_backbone": False})
        image_size = ckpt.get("image_size", task_cfg.get("image_size", 224))
        dummy = torch.randn(1, 3, image_size, image_size)
        dynamic_axes = {"input": {0: "batch"}, "output": {0: "batch"}}
    elif task == "segmentation":
        base = create_model(task, {"num_classes": ckpt.get("num_classes", 21),
                                   "pretrained": False, "aux_loss": True})
        image_size = ckpt.get("image_size", task_cfg.get("image_size", 480))
        dummy = torch.randn(1, 3, image_size, image_size)
        dynamic_axes = {"input": {0: "batch"}, "output": {0: "batch"}}
        model = base
    elif task == "detection":
        model = create_model(task, {"num_classes": ckpt.get("num_classes", 21),
                                    "pretrained": False})
        dummy = torch.randn(1, 3, 600, 800)
        dynamic_axes = None  # fixed shape — see module docstring
    else:
        raise ValueError(f"Unknown task: {task}")

    load_checkpoint(checkpoint, model)
    model.eval()

    if task == "segmentation":
        model = SegWrapper(model)

    output_names = (["boxes", "labels", "scores"] if task == "detection" else ["output"])
    logger.info("Exporting %s → %s (opset %d)", task, onnx_path, cfg.onnx_export.opset)
    torch.onnx.export(
        model, dummy, str(onnx_path),
        input_names=["input"], output_names=output_names,
        dynamic_axes=dynamic_axes, opset_version=cfg.onnx_export.opset,
        do_constant_folding=True,
    )

    # structural check
    import onnx

    onnx_model = onnx.load(str(onnx_path))
    onnx.checker.check_model(onnx_model)
    logger.info("ONNX structural check passed (%s, %.1f MB)",
                onnx_path.name, onnx_path.stat().st_size / 1e6)

    # numerical parity check
    if cfg.onnx_export.validate_outputs and task != "detection":
        import onnxruntime as ort

        session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        with torch.no_grad():
            torch_out = model(dummy).numpy()
        ort_out = session.run(None, {"input": dummy.numpy()})[0]
        max_diff = float(np.abs(torch_out - ort_out).max())
        atol = float(cfg.onnx_export.atol)
        if max_diff > atol:
            raise RuntimeError(f"ONNX validation failed: max diff {max_diff:.2e} > atol {atol}")
        logger.info("Numerical parity OK: max |Δ| = %.2e (atol %.0e)", max_diff, atol)

    logger.info("Export complete: %s (meta: %s)", onnx_path, model_meta)
    return onnx_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True,
                        choices=["classification", "detection", "segmentation"])
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--config", default="configs/inference.yaml")
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    export(args.task, args.checkpoint, args.config, args.output)


if __name__ == "__main__":
    main()
