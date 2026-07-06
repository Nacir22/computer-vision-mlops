"""Train the Tier-2 Faster R-CNN detector with MLflow tracking.

Budget note: ~8 epochs x 25-40 min on an 8-16 GB GPU with the 5k VOC2007
subset. This is the most expensive training run in the project — start it
only after Tier 1 is fully done (see README priority tiers).

Usage:
    python src/training/train_detection.py --config configs/detection.yaml
    # sanity run:
    python src/training/train_detection.py --config configs/detection.yaml \
        --max-batches 2 --epochs 1
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import mlflow
import numpy as np
import torch
from torch.utils.data import DataLoader

from src.data.augmentations import detection_transforms
from src.data.detection_dataset import VOCDetectionDataset, detection_collate
from src.data.preprocessing import load_split
from src.models.detection import build_detector
from src.training.common import (
    EarlyStopping,
    EpochTimer,
    log_config_params,
    save_checkpoint,
    setup_mlflow,
)
from src.training.metrics import build_map_metric
from src.training.optimizer import build_optimizer
from src.training.scheduler import build_scheduler
from src.utils.config import load_task_config
from src.utils.device import amp_enabled, device_summary, get_device
from src.utils.logger import get_logger
from src.utils.seed import seed_worker, set_seed

logger = get_logger("train_detection")


def build_dataloaders(task_cfg, data_cfg, max_batches: int | None = None):
    year = str(data_cfg.dataset.year)
    split_path = Path(data_cfg.split.output_dir) / (
        f"voc{year}_{data_cfg.dataset.image_set}_trainval_split.json")
    train_ids, val_ids = load_split(split_path)
    if max_batches:
        bs = task_cfg.data.batch_size
        train_ids, val_ids = train_ids[: bs * max_batches], val_ids[: bs * max_batches]

    train_ds = VOCDetectionDataset(data_cfg.dataset.root, year, train_ids,
                                   transforms=detection_transforms(train=True))
    val_ds = VOCDetectionDataset(data_cfg.dataset.root, year, val_ids,
                                 transforms=detection_transforms(train=False))
    common = {"batch_size": task_cfg.data.batch_size,
              "num_workers": task_cfg.data.num_workers,
              "collate_fn": detection_collate,
              "worker_init_fn": seed_worker,
              "pin_memory": torch.cuda.is_available()}
    return (DataLoader(train_ds, shuffle=True, drop_last=True, **common),
            DataLoader(val_ds, shuffle=False, **common))


@torch.no_grad()
def evaluate_map(model, loader, device, score_threshold: float = 0.05) -> dict[str, float]:
    """COCO-style mAP via torchmetrics."""
    metric = build_map_metric()
    model.eval()
    for images, targets in loader:
        images = [img.to(device) for img in images]
        outputs = model(images)
        preds = [{k: v.cpu() for k, v in o.items()} for o in outputs]
        preds = [{**p, "boxes": p["boxes"][p["scores"] >= score_threshold],
                  "labels": p["labels"][p["scores"] >= score_threshold],
                  "scores": p["scores"][p["scores"] >= score_threshold]} for p in preds]
        gts = [{"boxes": t["boxes"], "labels": t["labels"]} for t in targets]
        metric.update(preds, gts)
    result = metric.compute()
    return {"map_50": float(result["map_50"]),
            "map_75": float(result["map_75"]),
            "mar_100": float(result["mar_100"])}


def train(args) -> None:
    task_cfg, data_cfg = load_task_config(args.config)
    epochs = args.epochs or task_cfg.training.epochs
    set_seed(task_cfg.training.seed)
    device = get_device()
    logger.info("Device: %s", device_summary())

    train_loader, val_loader = build_dataloaders(task_cfg, data_cfg, args.max_batches)
    logger.info("Train batches: %d | Val batches: %d", len(train_loader), len(val_loader))

    model = build_detector(
        num_classes=task_cfg.model.num_classes,
        pretrained=task_cfg.model.pretrained,
        trainable_backbone_layers=task_cfg.model.trainable_backbone_layers,
        min_size=task_cfg.data.min_size,
        max_size=task_cfg.data.max_size,
    ).to(device)

    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = build_optimizer(params, dict(task_cfg.training))
    scheduler = build_scheduler(optimizer, dict(task_cfg.training), epochs)
    use_amp = amp_enabled(task_cfg.training.mixed_precision)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    stopper = EarlyStopping(patience=task_cfg.training.early_stopping.patience,
                            mode=task_cfg.training.early_stopping.mode)
    timer = EpochTimer(epochs)
    ckpt_dir = Path(task_cfg.checkpoints.dir)
    best_path = ckpt_dir / task_cfg.checkpoints.filename

    setup_mlflow(task_cfg.mlflow.config, task_cfg.mlflow.run_name)
    log_config_params({"model": dict(task_cfg.model), "training": dict(task_cfg.training),
                       "data": {"batch_size": task_cfg.data.batch_size,
                                "year": str(data_cfg.dataset.year)}})
    mlflow.log_param("device", device_summary())

    try:
        for epoch in range(1, epochs + 1):
            timer.epoch_begin()
            model.train()
            epoch_losses = []
            for images, targets in train_loader:
                images = [img.to(device) for img in images]
                targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast("cuda", enabled=use_amp):
                    loss_dict = model(images, targets)  # detection models return loss dict
                    loss = sum(loss_dict.values())
                if not math.isfinite(loss.item()):
                    logger.error("Non-finite loss %s — stopping. Losses: %s",
                                 loss.item(), {k: v.item() for k, v in loss_dict.items()})
                    raise RuntimeError("Training diverged")
                scaler.scale(loss).backward()
                if task_cfg.training.grad_clip_norm:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(params, task_cfg.training.grad_clip_norm)
                scaler.step(optimizer)
                scaler.update()
                epoch_losses.append(loss.item())

            if scheduler is not None:
                scheduler.step()

            val_metrics = evaluate_map(model, val_loader, device,
                                       task_cfg.evaluation.score_threshold)
            timer.epoch_end()

            train_loss = float(np.mean(epoch_losses))
            mlflow.log_metric("train_loss", train_loss, step=epoch)
            for name, value in val_metrics.items():
                mlflow.log_metric(f"val_{name}", value, step=epoch)
            logger.info("epoch %02d | train_loss %.4f | val_mAP@0.5 %.4f | %s",
                        epoch, train_loss, val_metrics["map_50"], timer.report())

            monitored = val_metrics["map_50"]
            should_stop = stopper.step(monitored)
            if stopper.improved_last_step:
                save_checkpoint(model, optimizer, epoch, val_metrics, best_path,
                                extra={"num_classes": task_cfg.model.num_classes})
                logger.info("  ✓ new best (val_mAP@0.5=%.4f) → %s", monitored, best_path)
            if task_cfg.checkpoints.save_last:
                save_checkpoint(model, optimizer, epoch, val_metrics,
                                ckpt_dir / "detection_last.pt")
            if should_stop:
                logger.info("Early stopping at epoch %d (best %.4f)", epoch, stopper.best)
                break

        if best_path.exists():
            mlflow.log_artifact(str(best_path))
        logger.info("Total training time: %.1f min", timer.total_minutes())
        mlflow.log_metric("total_train_minutes", timer.total_minutes())
    finally:
        mlflow.end_run()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/detection.yaml")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--max-batches", type=int, default=None)
    args = parser.parse_args()
    train(args)


if __name__ == "__main__":
    main()
