"""Optimizer construction from config."""
from __future__ import annotations

import torch


def build_optimizer(param_groups, train_cfg: dict) -> torch.optim.Optimizer:
    """param_groups: iterable of params or dicts with per-group 'lr'."""
    name = train_cfg.get("optimizer", "adamw").lower()
    lr = float(train_cfg.get("lr", 1e-3))
    weight_decay = float(train_cfg.get("weight_decay", 1e-4))

    if name == "adamw":
        return torch.optim.AdamW(param_groups, lr=lr, weight_decay=weight_decay)
    if name == "adam":
        return torch.optim.Adam(param_groups, lr=lr, weight_decay=weight_decay)
    if name == "sgd":
        return torch.optim.SGD(param_groups, lr=lr, momentum=float(train_cfg.get("momentum", 0.9)),
                               weight_decay=weight_decay, nesterov=True)
    raise ValueError(f"Unknown optimizer: {name}")
