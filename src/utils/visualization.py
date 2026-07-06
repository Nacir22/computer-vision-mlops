"""Plotting helpers used by EDA, evaluation and error analysis.

All functions save to a file (headless-safe) and return the path.
"""
from __future__ import annotations

from pathlib import Path
from typing import Sequence

import matplotlib

matplotlib.use("Agg")  # headless-safe (Docker, CI, servers)
import matplotlib.pyplot as plt
import numpy as np

# Deterministic per-class colors for boxes/masks
_rng = np.random.default_rng(0)
CLASS_COLORS = _rng.uniform(0.2, 0.95, size=(64, 3))


def plot_confusion_matrix(
    cm: np.ndarray, class_names: Sequence[str], out_path: str | Path, title: str = "Confusion matrix"
) -> Path:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(class_names)), class_names, rotation=90, fontsize=7)
    ax.set_yticks(range(len(class_names)), class_names, fontsize=7)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    fig.colorbar(im, ax=ax, shrink=0.8)
    thresh = cm.max() / 2 if cm.max() > 0 else 0.5
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, f"{cm[i, j]:.0f}", ha="center", va="center", fontsize=6,
                    color="white" if cm[i, j] > thresh else "black")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_training_curves(history: dict[str, list[float]], out_path: str | Path) -> Path:
    """history: {'train_loss': [...], 'val_loss': [...], 'val_metric': [...]}"""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(9, 5))
    for name, values in history.items():
        ax.plot(range(1, len(values) + 1), values, marker="o", ms=3, label=name)
    ax.set_xlabel("Epoch")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_class_distribution(counts: dict[str, int], out_path: str | Path, title: str) -> Path:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    names = list(counts.keys())
    values = list(counts.values())
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(names, values, color="#4477aa")
    ax.set_xticks(range(len(names)), names, rotation=60, ha="right", fontsize=8)
    ax.set_ylabel("Count")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def draw_boxes(
    image: np.ndarray,
    boxes: np.ndarray,
    labels: Sequence[int],
    scores: Sequence[float] | None,
    class_names: Sequence[str],
    out_path: str | Path,
) -> Path:
    """Draw detection boxes on an RGB uint8 image and save it."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.imshow(image)
    for i, (box, label) in enumerate(zip(boxes, labels)):
        x1, y1, x2, y2 = box
        color = CLASS_COLORS[label % len(CLASS_COLORS)]
        ax.add_patch(plt.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, color=color, lw=2))
        text = class_names[label] if label < len(class_names) else str(label)
        if scores is not None:
            text += f" {scores[i]:.2f}"
        ax.text(x1, max(y1 - 4, 0), text, fontsize=8, color="white",
                bbox={"facecolor": color, "alpha": 0.8, "pad": 1})
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def overlay_mask(image: np.ndarray, mask: np.ndarray, out_path: str | Path, alpha: float = 0.5) -> Path:
    """Overlay a class-index mask (H, W) on an RGB image and save it."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    color_mask = CLASS_COLORS[mask.astype(int) % len(CLASS_COLORS)]
    color_mask[mask == 0] = 0  # background transparent
    blended = image.astype(float) / 255.0
    fg = mask > 0
    blended[fg] = (1 - alpha) * blended[fg] + alpha * color_mask[fg]
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.imshow(blended)
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path
