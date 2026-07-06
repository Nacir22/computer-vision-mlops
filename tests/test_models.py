"""Model forward-pass and dataset-class tests (require torch)."""
from __future__ import annotations

import pytest

from tests.conftest import requires_torch


@requires_torch
def test_classifier_forward():
    import torch

    from src.models.model_factory import create_model

    model = create_model("classification", {"architecture": "resnet18", "num_classes": 20,
                                            "pretrained": False, "freeze_backbone": False})
    model.eval()
    with torch.no_grad():
        out = model(torch.randn(2, 3, 224, 224))
    assert out.shape == (2, 20)


@requires_torch
def test_classifier_freeze_and_unfreeze():
    from src.models.classification import build_classifier, unfreeze_last_block

    model = build_classifier("resnet18", pretrained=False, freeze_backbone=True)
    trainable = [n for n, p in model.named_parameters() if p.requires_grad]
    assert all(n.startswith("fc") for n in trainable)  # only head trains at first

    unfrozen = unfreeze_last_block(model, "resnet18")
    assert unfrozen and all(n.startswith("layer4") for n in unfrozen)


@requires_torch
def test_detector_forward_and_loss():
    import torch

    from src.models.model_factory import create_model

    model = create_model("detection", {"num_classes": 21, "pretrained": False})
    images = [torch.rand(3, 128, 160)]
    targets = [{"boxes": torch.tensor([[10.0, 10.0, 60.0, 50.0]]),
                "labels": torch.tensor([3])}]
    model.train()
    losses = model(images, targets)
    assert {"loss_classifier", "loss_box_reg"} <= set(losses)
    model.eval()
    with torch.no_grad():
        preds = model(images)
    assert {"boxes", "labels", "scores"} <= set(preds[0])


@requires_torch
def test_segmenter_forward():
    import torch

    from src.models.model_factory import create_model

    model = create_model("segmentation", {"num_classes": 21, "pretrained": False,
                                          "aux_loss": True})
    model.eval()
    with torch.no_grad():
        out = model(torch.randn(1, 3, 96, 96))
    assert out["out"].shape == (1, 21, 96, 96)


@requires_torch
def test_classification_dataset(mini_voc):
    from src.data.augmentations import classification_transforms
    from src.data.classification_dataset import VOCClassificationDataset

    ds = VOCClassificationDataset(mini_voc, "2007", [f"00000{i}" for i in range(4)],
                                  transforms=classification_transforms(96, train=True))
    image, target = ds[0]
    assert image.shape == (3, 96, 96)
    assert target.shape == (20,)
    assert target.sum() >= 1  # at least one class present


@requires_torch
def test_detection_dataset_bbox_transform(mini_voc):
    from src.data.augmentations import detection_transforms
    from src.data.detection_dataset import VOCDetectionDataset, detection_collate

    ds = VOCDetectionDataset(mini_voc, "2007", [f"00000{i}" for i in range(4)],
                             transforms=detection_transforms(train=True))
    image, target = ds[2]
    assert image.shape[0] == 3
    assert target["boxes"].shape[1] == 4
    assert (target["labels"] >= 1).all()  # 0 reserved for background

    batch = detection_collate([ds[0], ds[1]])
    assert len(batch[0]) == 2 and len(batch[1]) == 2


@requires_torch
def test_segmentation_dataset_mask_values(mini_voc):
    from src.data.augmentations import segmentation_transforms
    from src.data.segmentation_dataset import VOCSegmentationDataset

    ds = VOCSegmentationDataset(mini_voc, "2007", [f"00000{i}" for i in range(4)],
                                transforms=segmentation_transforms(96, train=False))
    image, mask = ds[0]
    assert image.shape == (3, 96, 96)
    assert mask.shape == (96, 96)
    valid = set(mask.unique().tolist()) - {255}
    assert valid <= set(range(21))


@requires_torch
def test_metrics_shapes():
    import torch

    from src.training.metrics import SegmentationMetric, classification_metrics

    logits = torch.randn(16, 20)
    targets = (torch.rand(16, 20) > 0.8).float()
    m = classification_metrics(logits, targets)
    assert {"f1_macro", "precision_macro", "recall_macro", "subset_accuracy"} <= set(m)
    assert all(0.0 <= v <= 1.0 for v in m.values())

    seg = SegmentationMetric(num_classes=21)
    seg.update(torch.randint(0, 21, (2, 32, 32)), torch.randint(0, 21, (2, 32, 32)))
    result = seg.compute()
    assert 0.0 <= result["miou"] <= 1.0
