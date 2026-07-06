"""Task metrics.

classification: multi-label accuracy/precision/recall/F1 (macro + micro),
                per-class F1, multi-label 'confusion' via per-class 2x2 counts
segmentation:   pixel accuracy, per-class IoU, mIoU, Dice
detection:      mAP via torchmetrics' MeanAveragePrecision (COCO-style)
"""
from __future__ import annotations

import numpy as np
import torch
from sklearn.metrics import f1_score, precision_score, recall_score


def classification_metrics(
    logits: torch.Tensor, targets: torch.Tensor, threshold: float = 0.5
) -> dict[str, float]:
    """Multi-label metrics from raw logits and multi-hot targets."""
    probs = torch.sigmoid(logits).cpu().numpy()
    preds = (probs >= threshold).astype(int)
    y = targets.cpu().numpy().astype(int)

    return {
        "subset_accuracy": float((preds == y).all(axis=1).mean()),
        "precision_macro": float(precision_score(y, preds, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y, preds, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y, preds, average="macro", zero_division=0)),
        "f1_micro": float(f1_score(y, preds, average="micro", zero_division=0)),
    }


def per_class_f1(logits: torch.Tensor, targets: torch.Tensor, threshold: float = 0.5) -> np.ndarray:
    probs = torch.sigmoid(logits).cpu().numpy()
    preds = (probs >= threshold).astype(int)
    y = targets.cpu().numpy().astype(int)
    return f1_score(y, preds, average=None, zero_division=0)


def multilabel_confusion_counts(
    logits: torch.Tensor, targets: torch.Tensor, threshold: float = 0.5
) -> np.ndarray:
    """Per-class [[TN, FP], [FN, TP]] counts, shape (C, 2, 2)."""
    from sklearn.metrics import multilabel_confusion_matrix

    preds = (torch.sigmoid(logits).cpu().numpy() >= threshold).astype(int)
    return multilabel_confusion_matrix(targets.cpu().numpy().astype(int), preds)


class SegmentationMetric:
    """Streaming confusion-matrix-based segmentation metrics."""

    def __init__(self, num_classes: int = 21, ignore_index: int = 255) -> None:
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.confmat = np.zeros((num_classes, num_classes), dtype=np.int64)

    def update(self, pred: torch.Tensor, target: torch.Tensor) -> None:
        """pred: (N,H,W) class indices; target: (N,H,W)."""
        p = pred.cpu().numpy().ravel()
        t = target.cpu().numpy().ravel()
        keep = t != self.ignore_index
        p, t = p[keep], t[keep]
        idx = t * self.num_classes + p
        counts = np.bincount(idx, minlength=self.num_classes**2)
        self.confmat += counts.reshape(self.num_classes, self.num_classes)

    def compute(self) -> dict[str, float]:
        cm = self.confmat.astype(float)
        tp = np.diag(cm)
        fp = cm.sum(axis=0) - tp
        fn = cm.sum(axis=1) - tp
        denom_iou = tp + fp + fn
        iou = np.where(denom_iou > 0, tp / np.maximum(denom_iou, 1), np.nan)
        dice = np.where((2 * tp + fp + fn) > 0, 2 * tp / np.maximum(2 * tp + fp + fn, 1), np.nan)
        return {
            "pixel_accuracy": float(tp.sum() / max(cm.sum(), 1)),
            "miou": float(np.nanmean(iou)),
            "mean_dice": float(np.nanmean(dice)),
            "per_class_iou": {i: float(v) for i, v in enumerate(iou) if not np.isnan(v)},
        }


def build_map_metric():
    """COCO-style mAP metric for detection (lazily imports torchmetrics)."""
    from torchmetrics.detection import MeanAveragePrecision

    return MeanAveragePrecision(iou_type="bbox", iou_thresholds=[0.5, 0.75],
                                class_metrics=True)
