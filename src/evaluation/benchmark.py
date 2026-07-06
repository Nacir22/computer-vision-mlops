"""Latency/throughput benchmark: PyTorch vs ONNX Runtime.

Warm-up iterations, fixed input size, wall-clock percentiles. Reports the
actual device it ran on — numbers in the README come from this script.

Usage:
    python src/evaluation/benchmark.py --model models/onnx/classification.onnx --backend onnxruntime
    python src/evaluation/benchmark.py --checkpoint models/checkpoints/classification_best.pt \
        --backend pytorch --task classification
    # both, side by side:
    python src/evaluation/benchmark.py --task classification --backend both \
        --checkpoint models/checkpoints/classification_best.pt \
        --model models/onnx/classification.onnx
"""
from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np

from src.utils.config import load_config
from src.utils.logger import get_logger

logger = get_logger("benchmark")


def _percentiles(times_ms: list[float]) -> dict[str, float]:
    arr = np.array(times_ms)
    return {
        "mean_ms": float(arr.mean()),
        "p50_ms": float(np.percentile(arr, 50)),
        "p95_ms": float(np.percentile(arr, 95)),
        "p99_ms": float(np.percentile(arr, 99)),
        "fps": float(1000.0 / arr.mean()),
    }


def bench_onnx(model_path: str, input_shape: tuple[int, ...], warmup: int, iters: int,
               providers: list[str] | None) -> dict:
    from src.inference.onnx_inference import OnnxModel

    model = OnnxModel(model_path, providers)
    batch = np.random.rand(*input_shape).astype(np.float32)
    for _ in range(warmup):
        model.run(batch)
    times = []
    for _ in range(iters):
        t0 = time.perf_counter()
        model.run(batch)
        times.append((time.perf_counter() - t0) * 1000)
    return {"backend": "onnxruntime", "provider": model.provider,
            "input_shape": list(input_shape), **_percentiles(times)}


def bench_pytorch(checkpoint: str, task: str, input_shape: tuple[int, ...],
                  warmup: int, iters: int) -> dict:
    import torch

    from src.models.model_factory import create_model
    from src.training.common import load_checkpoint
    from src.utils.device import device_summary, get_device

    device = get_device()
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model_cfg = {"architecture": ckpt.get("architecture", "resnet18"),
                 "num_classes": ckpt.get("num_classes", 20 if task == "classification" else 21),
                 "pretrained": False, "freeze_backbone": False}
    model = create_model(task, model_cfg)
    load_checkpoint(checkpoint, model)
    model.eval().to(device)

    batch = torch.rand(*input_shape, device=device)
    with torch.no_grad():
        for _ in range(warmup):
            model(batch)
        if device.type == "cuda":
            torch.cuda.synchronize()
        times = []
        for _ in range(iters):
            t0 = time.perf_counter()
            model(batch)
            if device.type == "cuda":
                torch.cuda.synchronize()
            times.append((time.perf_counter() - t0) * 1000)
    return {"backend": "pytorch", "device": device_summary(),
            "input_shape": list(input_shape), **_percentiles(times)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", default="classification",
                        choices=["classification", "detection", "segmentation"])
    parser.add_argument("--backend", default="onnxruntime",
                        choices=["onnxruntime", "pytorch", "both"])
    parser.add_argument("--model", default=None, help="ONNX model path")
    parser.add_argument("--checkpoint", default=None, help="PyTorch checkpoint path")
    parser.add_argument("--config", default="configs/inference.yaml")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--out", default="data/processed/benchmark_results.json")
    args = parser.parse_args()

    cfg = load_config(args.config)
    warmup = cfg.benchmark.warmup_iterations
    iters = cfg.benchmark.iterations
    size = {"classification": 224, "segmentation": 480}.get(args.task)
    input_shape = (args.batch_size, 3, size, size) if size else (1, 3, 600, 800)

    results = []
    if args.backend in ("onnxruntime", "both"):
        model_path = args.model or cfg.models[args.task]["onnx_path"]
        results.append(bench_onnx(model_path, input_shape, warmup, iters,
                                  list(cfg.benchmark.providers)))
    if args.backend in ("pytorch", "both"):
        ckpt = args.checkpoint or cfg.models[args.task]["checkpoint"]
        results.append(bench_pytorch(ckpt, args.task, input_shape, warmup, iters))

    report = {
        "task": args.task,
        "machine": {"platform": platform.platform(), "processor": platform.processor() or "unknown"},
        "warmup": warmup, "iterations": iters,
        "results": results,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    existing = json.loads(out.read_text()) if out.exists() else []
    existing.append(report)
    out.write_text(json.dumps(existing, indent=2))

    for r in results:
        logger.info("%s | %s | mean %.2f ms | p95 %.2f ms | %.1f FPS",
                    r["backend"], r.get("provider") or r.get("device"),
                    r["mean_ms"], r["p95_ms"], r["fps"])
    logger.info("Appended to %s", out)


if __name__ == "__main__":
    main()
