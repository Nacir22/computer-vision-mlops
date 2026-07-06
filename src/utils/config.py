"""YAML configuration loading with dotted access and simple includes.

All scripts are config-driven: no hardcoded paths outside configs/.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml


class Config(dict):
    """Dict subclass allowing attribute-style access: cfg.model.lr."""

    def __getattr__(self, key: str) -> Any:
        try:
            value = self[key]
        except KeyError as exc:  # pragma: no cover - defensive
            raise AttributeError(key) from exc
        return Config(value) if isinstance(value, dict) else value

    def get_nested(self, dotted_key: str, default: Any = None) -> Any:
        """Fetch 'a.b.c' style keys with a default."""
        node: Any = self
        for part in dotted_key.split("."):
            if not isinstance(node, dict) or part not in node:
                return default
            node = node[part]
        return node


def load_config(path: str | Path) -> Config:
    """Load a YAML config file into a Config object.

    Environment variables of the form ${VAR:default} inside string values
    are expanded, so configs stay portable across machines.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    with path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    return Config(_expand_env(raw))


def _expand_env(node: Any) -> Any:
    if isinstance(node, dict):
        return {k: _expand_env(v) for k, v in node.items()}
    if isinstance(node, list):
        return [_expand_env(v) for v in node]
    if isinstance(node, str):
        return os.path.expandvars(node)
    return node


def load_task_config(task_config_path: str | Path) -> tuple[Config, Config]:
    """Load a task config plus the data config it references.

    Returns (task_cfg, data_cfg).
    """
    task_cfg = load_config(task_config_path)
    data_cfg_path = task_cfg.get_nested("data.config", "configs/data.yaml")
    data_cfg = load_config(data_cfg_path)
    # Task-level overrides for dataset (e.g. segmentation forces VOC2012)
    year_override = task_cfg.get_nested("data.year")
    if year_override:
        data_cfg["dataset"]["year"] = str(year_override)
    image_set_override = task_cfg.get_nested("data.image_set")
    if image_set_override:
        data_cfg["dataset"]["image_set"] = image_set_override
    return task_cfg, data_cfg
