"""Classification error analysis: hardest images, per-class failure modes,
confidence histograms. Outputs JSON + a gallery of worst predictions.

Usage:
    python src/evaluation/error_analysis.py \
        --checkpoint models/checkpoints/classification_best.pt --top-k 24
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from src.data.augmentations import classification_transforms
from src.data.classification_dataset import VOCClassificationDataset
from src.data.preprocessing import load_split
from src.data.voc_parsing import VOC_CLASSES, voc_paths
from src.models.classification import build_classifier
from src.training.common import load_checkpoint
from src.utils.config import load_task_config
from src.utils.device import get_device
from src.utils.logger import get_logger

logger = get_logger("error_analysis")


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="models/checkpoints/classification_best.pt")
    parser.add_argument("--config", default="configs/classification.yaml")
    parser.add_argument("--top-k", type=int, default=24, help="Worst examples to keep")
    parser.add_argument("--out-dir", default="data/processed/error_analysis")
    args = parser.parse_args()

    task_cfg, data_cfg = load_task_config(args.config)
    device = get_device()
    year = str(data_cfg.dataset.year)
    split_path = Path(data_cfg.split.output_dir) / (
        f"voc{year}_{data_cfg.dataset.image_set}_trainval_split.json")
    _, val_ids = load_split(split_path)

    ds = VOCClassificationDataset(
        data_cfg.dataset.root, year, val_ids,
        transforms=classification_transforms(task_cfg.data.image_size, train=False))

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model = build_classifier(architecture=ckpt.get("architecture", "resnet18"),
                             num_classes=ckpt.get("num_classes", 20),
                             pretrained=False, freeze_backbone=False)
    load_checkpoint(args.checkpoint, model)
    model.to(device).eval()

    threshold = task_cfg.evaluation.decision_threshold
    criterion = torch.nn.BCEWithLogitsLoss(reduction="none")

    records = []
    for i in range(len(ds)):
        image, target = ds[i]
        logits = model(image.unsqueeze(0).to(device))[0].cpu()
        loss = criterion(logits, target).mean().item()
        probs = torch.sigmoid(logits)
        pred = (probs >= threshold).int()
        fn = [VOC_CLASSES[j] for j in range(20) if target[j] == 1 and pred[j] == 0]
        fp = [VOC_CLASSES[j] for j in range(20) if target[j] == 0 and pred[j] == 1]
        records.append({"image_id": val_ids[i], "loss": round(loss, 4),
                        "missed": fn, "spurious": fp,
                        "true": [VOC_CLASSES[j] for j in range(20) if target[j] == 1]})

    records.sort(key=lambda r: -r["loss"])
    worst = records[: args.top_k]

    # aggregate failure modes
    from collections import Counter

    missed_counter = Counter(c for r in records for c in r["missed"])
    spurious_counter = Counter(c for r in records for c in r["spurious"])

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "error_analysis.json").write_text(json.dumps({
        "num_val_images": len(records),
        "mean_loss": round(float(np.mean([r["loss"] for r in records])), 4),
        "most_missed_classes": dict(missed_counter.most_common(10)),
        "most_spurious_classes": dict(spurious_counter.most_common(10)),
        "worst_examples": worst,
    }, indent=2))

    # gallery of worst predictions
    import cv2
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    paths = voc_paths(data_cfg.dataset.root, year)
    n = min(len(worst), 12)
    fig, axes = plt.subplots(3, 4, figsize=(16, 12))
    for ax, record in zip(axes.flat, worst[:n]):
        img = cv2.cvtColor(cv2.imread(str(paths["images"] / f"{record['image_id']}.jpg")),
                           cv2.COLOR_BGR2RGB)
        ax.imshow(img)
        ax.set_title(f"true: {','.join(record['true'][:3])}\n"
                     f"missed: {','.join(record['missed'][:3])} | "
                     f"spurious: {','.join(record['spurious'][:3])}", fontsize=8)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(out_dir / "worst_predictions.png", dpi=130)
    plt.close(fig)

    logger.info("Most-missed classes: %s", dict(missed_counter.most_common(5)))
    logger.info("Analysis → %s", out_dir)


if __name__ == "__main__":
    main()
