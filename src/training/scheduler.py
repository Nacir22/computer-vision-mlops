"""LR scheduler construction from config (with optional linear warmup)."""
from __future__ import annotations

import torch
from torch.optim.lr_scheduler import (
    CosineAnnealingLR,
    LambdaLR,
    SequentialLR,
    StepLR,
)


def build_scheduler(optimizer: torch.optim.Optimizer, train_cfg: dict, epochs: int):
    """Return a per-epoch scheduler or None."""
    name = str(train_cfg.get("scheduler", "none")).lower()
    warmup_epochs = int(train_cfg.get("warmup_epochs", 0))

    if name == "none":
        main = None
    elif name == "cosine":
        main = CosineAnnealingLR(optimizer, T_max=max(epochs - warmup_epochs, 1))
    elif name == "step":
        main = StepLR(optimizer, step_size=int(train_cfg.get("lr_step_size", 5)),
                      gamma=float(train_cfg.get("lr_gamma", 0.1)))
    elif name == "poly":
        power = float(train_cfg.get("poly_power", 0.9))
        total = max(epochs - warmup_epochs, 1)
        main = LambdaLR(optimizer, lambda e: (1 - min(e, total) / total) ** power)
    else:
        raise ValueError(f"Unknown scheduler: {name}")

    if warmup_epochs > 0 and main is not None:
        warmup = LambdaLR(optimizer, lambda e: (e + 1) / warmup_epochs)
        return SequentialLR(optimizer, [warmup, main], milestones=[warmup_epochs])
    return main
