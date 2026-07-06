"""Train the Tier-1 multi-label classifier with full MLflow tracking.

Usage:
    python src/training/train_classification.py --config configs/classification.yaml
    # quick sanity run:
    python src/training/train_classification.py --config configs/classification.yaml \
        --max-batches 2 --epochs 1
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import mlflow
import numpy as np
import torch
from torch.utils.data import DataLoader

from src.data.augmentations import classification_transforms
from src.data.classification_dataset import VOCClassificationDataset
from src.data.preprocessing import load_split
from src.data.voc_parsing import VOC_CLASSES
from src.models.classification import build_classifier, head_and_backbone_params, unfreeze_last_block
from src.training.common import (
    EarlyStopping,
    EpochTimer,
    load_checkpoint,
    log_config_params,
    save_checkpoint,
    setup_mlflow,
)
from src.training.losses import build_classification_loss
from src.training.metrics import classification_metrics, multilabel_confusion_counts, per_class_f1
from src.training.optimizer import build_optimizer
from src.training.scheduler import build_scheduler
from src.utils.config import load_task_config
from src.utils.device import amp_enabled, device_summary, get_device
from src.utils.logger import get_logger
from src.utils.seed import seed_worker, set_seed

logger = get_logger("train_classification")


def build_dataloaders(task_cfg, data_cfg, max_batches: int | None = None):
    year = str(data_cfg.dataset.year)
    split_path = Path(data_cfg.split.output_dir) / (
        f"voc{year}_{data_cfg.dataset.image_set}_trainval_split.json")
    train_ids, val_ids = load_split(split_path)
    if max_batches:  # sanity-run mode: shrink the dataset itself
        bs = task_cfg.data.batch_size
        train_ids, val_ids = train_ids[: bs * max_batches], val_ids[: bs * max_batches]

    image_size = task_cfg.data.image_size
    train_ds = VOCClassificationDataset(
        data_cfg.dataset.root, year, train_ids,
        transforms=classification_transforms(image_size, train=True))
    val_ds = VOCClassificationDataset(
        data_cfg.dataset.root, year, val_ids,
        transforms=classification_transforms(image_size, train=False))

    common = {"batch_size": task_cfg.data.batch_size,
              "num_workers": task_cfg.data.num_workers,
              "worker_init_fn": seed_worker,
              "pin_memory": torch.cuda.is_available()}
    return (DataLoader(train_ds, shuffle=True, drop_last=True, **common),
            DataLoader(val_ds, shuffle=False, **common))


def load_pos_weight(device) -> torch.Tensor | None:
    path = Path("data/processed/stats/pos_weight.json")
    if not path.exists():
        logger.warning("pos_weight.json not found (run dataset_stats.py); using unweighted BCE")
        return None
    with path.open("r", encoding="utf-8") as fh:
        weights = json.load(fh)
    return torch.tensor([weights[c] for c in VOC_CLASSES], dtype=torch.float32, device=device)


@torch.no_grad()
def evaluate(model, loader, criterion, device, threshold: float):
    model.eval()
    all_logits, all_targets, losses = [], [], []
    for images, targets in loader:
        images, targets = images.to(device), targets.to(device)
        logits = model(images)
        losses.append(criterion(logits, targets).item())
        all_logits.append(logits.cpu())
        all_targets.append(targets.cpu())
    logits = torch.cat(all_logits)
    targets = torch.cat(all_targets)
    metrics = classification_metrics(logits, targets, threshold)
    metrics["loss"] = float(np.mean(losses))
    return metrics, logits, targets


def train(args) -> None:
    task_cfg, data_cfg = load_task_config(args.config)
    epochs = args.epochs or task_cfg.training.epochs
    set_seed(task_cfg.training.seed)
    device = get_device()
    logger.info("Device: %s", device_summary())

    train_loader, val_loader = build_dataloaders(task_cfg, data_cfg, args.max_batches)
    logger.info("Train batches: %d | Val batches: %d", len(train_loader), len(val_loader))

    model = build_classifier(
        architecture=task_cfg.model.architecture,
        num_classes=task_cfg.model.num_classes,
        pretrained=task_cfg.model.pretrained,
        freeze_backbone=task_cfg.model.freeze_backbone,
    ).to(device)

    pos_weight = load_pos_weight(device) if task_cfg.loss.use_pos_weight else None
    criterion = build_classification_loss(pos_weight)

    head_params, backbone_params = head_and_backbone_params(model)
    param_groups = [{"params": head_params, "lr": float(task_cfg.training.lr)}]
    if backbone_params:
        param_groups.append({"params": backbone_params,
                             "lr": float(task_cfg.training.backbone_lr)})
    optimizer = build_optimizer(param_groups, dict(task_cfg.training))
    scheduler = build_scheduler(optimizer, dict(task_cfg.training), epochs)

    use_amp = amp_enabled(task_cfg.training.mixed_precision)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    stopper = EarlyStopping(patience=task_cfg.training.early_stopping.patience,
                            mode=task_cfg.training.early_stopping.mode)
    timer = EpochTimer(epochs)
    threshold = task_cfg.evaluation.decision_threshold
    ckpt_dir = Path(task_cfg.checkpoints.dir)
    best_path = ckpt_dir / task_cfg.checkpoints.filename

    setup_mlflow(task_cfg.mlflow.config, task_cfg.mlflow.run_name)
    log_config_params({"model": dict(task_cfg.model), "training": dict(task_cfg.training),
                       "data": {"image_size": task_cfg.data.image_size,
                                "batch_size": task_cfg.data.batch_size,
                                "year": str(data_cfg.dataset.year)}})
    mlflow.log_param("device", device_summary())
    mlflow.log_param("amp", use_amp)

    history: dict[str, list[float]] = {"train_loss": [], "val_loss": [], "val_f1_macro": []}

    try:
        for epoch in range(1, epochs + 1):
            if task_cfg.model.unfreeze_at_epoch == epoch:
                unfrozen = unfreeze_last_block(model, task_cfg.model.architecture)
                # register newly-trainable params with the backbone LR group
                optimizer.add_param_group({
                    "params": [p for n, p in model.named_parameters()
                               if p.requires_grad and n in unfrozen],
                    "lr": float(task_cfg.training.backbone_lr)})
                logger.info("Epoch %d: unfroze %d backbone param tensors", epoch, len(unfrozen))

            timer.epoch_begin()
            model.train()
            epoch_losses = []
            for images, targets in train_loader:
                images, targets = images.to(device), targets.to(device)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast("cuda", enabled=use_amp):
                    logits = model(images)
                    loss = criterion(logits, targets)
                scaler.scale(loss).backward()
                if task_cfg.training.grad_clip_norm:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(),
                                                   task_cfg.training.grad_clip_norm)
                scaler.step(optimizer)
                scaler.update()
                epoch_losses.append(loss.item())

            if scheduler is not None:
                scheduler.step()

            val_metrics, val_logits, val_targets = evaluate(
                model, val_loader, criterion, device, threshold)
            timer.epoch_end()

            train_loss = float(np.mean(epoch_losses))
            history["train_loss"].append(train_loss)
            history["val_loss"].append(val_metrics["loss"])
            history["val_f1_macro"].append(val_metrics["f1_macro"])

            mlflow.log_metric("train_loss", train_loss, step=epoch)
            for name, value in val_metrics.items():
                mlflow.log_metric(f"val_{name}" if not name.startswith("val") else name,
                                  value, step=epoch)
            mlflow.log_metric("lr", optimizer.param_groups[0]["lr"], step=epoch)

            logger.info("epoch %02d | train_loss %.4f | val_loss %.4f | val_f1_macro %.4f | %s",
                        epoch, train_loss, val_metrics["loss"], val_metrics["f1_macro"],
                        timer.report())

            monitored = val_metrics["f1_macro"]
            should_stop = stopper.step(monitored)
            if stopper.improved_last_step:
                save_checkpoint(model, optimizer, epoch,
                                {**val_metrics, "monitored": monitored}, best_path,
                                extra={"architecture": task_cfg.model.architecture,
                                       "num_classes": task_cfg.model.num_classes,
                                       "image_size": task_cfg.data.image_size,
                                       "classes": VOC_CLASSES})
                logger.info("  ✓ new best (val_f1_macro=%.4f) → %s", monitored, best_path)
            if task_cfg.checkpoints.save_last:
                save_checkpoint(model, optimizer, epoch, val_metrics,
                                ckpt_dir / "classification_last.pt")
            if should_stop:
                logger.info("Early stopping at epoch %d (best %.4f)", epoch, stopper.best)
                break

        # ---- final artifacts from the best checkpoint ----
        if best_path.exists():
            load_checkpoint(best_path, model, map_location=device)
        val_metrics, val_logits, val_targets = evaluate(
            model, val_loader, criterion, device, threshold)
        logger.info("Best-model val metrics: %s",
                    {k: round(v, 4) for k, v in val_metrics.items()})

        artifacts_dir = Path("data/processed/train_artifacts")
        artifacts_dir.mkdir(parents=True, exist_ok=True)

        from src.utils.visualization import plot_training_curves

        curves = plot_training_curves(history, artifacts_dir / "classification_curves.png")
        mlflow.log_artifact(str(curves))

        f1s = per_class_f1(val_logits, val_targets, threshold)
        with (artifacts_dir / "classification_per_class_f1.json").open("w") as fh:
            json.dump({c: float(f) for c, f in zip(VOC_CLASSES, f1s)}, fh, indent=2)
        mlflow.log_artifact(str(artifacts_dir / "classification_per_class_f1.json"))

        cm = multilabel_confusion_counts(val_logits, val_targets, threshold)
        np.save(artifacts_dir / "classification_confusion.npy", cm)
        mlflow.log_artifact(str(artifacts_dir / "classification_confusion.npy"))

        if best_path.exists():
            mlflow.log_artifact(str(best_path))
        logger.info("Total training time: %.1f min", timer.total_minutes())
        mlflow.log_metric("total_train_minutes", timer.total_minutes())
    finally:
        mlflow.end_run()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/classification.yaml")
    parser.add_argument("--epochs", type=int, default=None, help="Override config epochs")
    parser.add_argument("--max-batches", type=int, default=None,
                        help="Sanity mode: cap batches per epoch")
    args = parser.parse_args()
    train(args)


if __name__ == "__main__":
    main()
