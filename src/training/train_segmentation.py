"""Train the Tier-3 DeepLabV3 segmenter with MLflow tracking.

Uses VOC2012's segmentation subset (~1.5k train / ~1.5k val) — VOC2007 has
only ~422 seg-labeled images, too few to fine-tune meaningfully.

Usage:
    python src/training/train_segmentation.py --config configs/segmentation.yaml
    # sanity run:
    python src/training/train_segmentation.py --config configs/segmentation.yaml \
        --max-batches 2 --epochs 1
"""
from __future__ import annotations

import argparse
from pathlib import Path

import mlflow
import numpy as np
import torch
from torch.utils.data import DataLoader

from src.data.augmentations import segmentation_transforms
from src.data.segmentation_dataset import VOCSegmentationDataset
from src.data.voc_parsing import voc_paths
from src.models.segmentation import build_segmenter
from src.training.common import (
    EarlyStopping,
    EpochTimer,
    log_config_params,
    save_checkpoint,
    setup_mlflow,
)
from src.training.losses import SegmentationLossWithAux
from src.training.metrics import SegmentationMetric
from src.training.optimizer import build_optimizer
from src.training.scheduler import build_scheduler
from src.utils.config import load_task_config
from src.utils.device import amp_enabled, device_summary, get_device
from src.utils.logger import get_logger
from src.utils.seed import seed_worker, set_seed

logger = get_logger("train_segmentation")


def read_seg_ids(root: str, year: str, image_set: str) -> list[str]:
    """Read VOC's official segmentation image-set list."""
    path = voc_paths(root, year)["seg_sets"] / f"{image_set}.txt"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found — run: python src/data/download_voc.py "
            f"--config configs/data.yaml --year {year} --image-set {image_set} --segmentation")
    return [line.strip() for line in path.read_text().splitlines() if line.strip()]


def build_dataloaders(task_cfg, data_cfg, max_batches: int | None = None):
    year = str(data_cfg.dataset.year)
    root = data_cfg.dataset.root
    train_ids = read_seg_ids(root, year, task_cfg.data.image_set)
    val_ids = read_seg_ids(root, year, "val")
    if max_batches:
        bs = task_cfg.data.batch_size
        train_ids, val_ids = train_ids[: bs * max_batches], val_ids[: bs * max_batches]

    size = task_cfg.data.image_size
    train_ds = VOCSegmentationDataset(root, year, train_ids,
                                      transforms=segmentation_transforms(size, train=True))
    val_ds = VOCSegmentationDataset(root, year, val_ids,
                                    transforms=segmentation_transforms(size, train=False))
    common = {"batch_size": task_cfg.data.batch_size,
              "num_workers": task_cfg.data.num_workers,
              "worker_init_fn": seed_worker,
              "pin_memory": torch.cuda.is_available()}
    return (DataLoader(train_ds, shuffle=True, drop_last=True, **common),
            DataLoader(val_ds, shuffle=False, **common))


@torch.no_grad()
def evaluate(model, loader, device, num_classes: int) -> dict[str, float]:
    model.eval()
    metric = SegmentationMetric(num_classes=num_classes)
    for images, masks in loader:
        images = images.to(device)
        out = model(images)["out"]
        preds = out.argmax(dim=1)
        metric.update(preds, masks)
    results = metric.compute()
    results.pop("per_class_iou", None)
    return results


def train(args) -> None:
    task_cfg, data_cfg = load_task_config(args.config)
    epochs = args.epochs or task_cfg.training.epochs
    set_seed(task_cfg.training.seed)
    device = get_device()
    logger.info("Device: %s", device_summary())

    train_loader, val_loader = build_dataloaders(task_cfg, data_cfg, args.max_batches)
    logger.info("Train batches: %d | Val batches: %d", len(train_loader), len(val_loader))

    model = build_segmenter(num_classes=task_cfg.model.num_classes,
                            pretrained=task_cfg.model.pretrained,
                            aux_loss=task_cfg.model.aux_loss).to(device)
    criterion = SegmentationLossWithAux(aux_weight=task_cfg.training.aux_loss_weight,
                                        ignore_index=task_cfg.loss.ignore_index)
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
                       "data": {"image_size": task_cfg.data.image_size,
                                "batch_size": task_cfg.data.batch_size,
                                "year": str(data_cfg.dataset.year)}})
    mlflow.log_param("device", device_summary())

    try:
        for epoch in range(1, epochs + 1):
            timer.epoch_begin()
            model.train()
            epoch_losses = []
            for images, masks in train_loader:
                images, masks = images.to(device), masks.to(device)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast("cuda", enabled=use_amp):
                    outputs = model(images)
                    loss = criterion(outputs, masks)
                scaler.scale(loss).backward()
                if task_cfg.training.grad_clip_norm:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(params, task_cfg.training.grad_clip_norm)
                scaler.step(optimizer)
                scaler.update()
                epoch_losses.append(loss.item())

            if scheduler is not None:
                scheduler.step()

            val_metrics = evaluate(model, val_loader, device, task_cfg.model.num_classes)
            timer.epoch_end()

            train_loss = float(np.mean(epoch_losses))
            mlflow.log_metric("train_loss", train_loss, step=epoch)
            for name, value in val_metrics.items():
                mlflow.log_metric(f"val_{name}", value, step=epoch)
            logger.info("epoch %02d | train_loss %.4f | val_mIoU %.4f | pixel_acc %.4f | %s",
                        epoch, train_loss, val_metrics["miou"],
                        val_metrics["pixel_accuracy"], timer.report())

            monitored = val_metrics["miou"]
            should_stop = stopper.step(monitored)
            if stopper.improved_last_step:
                save_checkpoint(model, optimizer, epoch, val_metrics, best_path,
                                extra={"num_classes": task_cfg.model.num_classes,
                                       "image_size": task_cfg.data.image_size})
                logger.info("  ✓ new best (val_mIoU=%.4f) → %s", monitored, best_path)
            if task_cfg.checkpoints.save_last:
                save_checkpoint(model, optimizer, epoch, val_metrics,
                                ckpt_dir / "segmentation_last.pt")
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
    parser.add_argument("--config", default="configs/segmentation.yaml")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--max-batches", type=int, default=None)
    args = parser.parse_args()
    train(args)


if __name__ == "__main__":
    main()
