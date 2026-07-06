"""Shared training machinery: early stopping, checkpointing, MLflow setup,
training-time estimation. Used by all three train_*.py scripts."""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import mlflow
import torch

from src.utils.config import Config, load_config
from src.utils.logger import get_logger

logger = get_logger("training")


@dataclass
class EarlyStopping:
    patience: int = 5
    mode: str = "max"
    best: float = field(init=False)
    counter: int = field(default=0, init=False)

    def __post_init__(self) -> None:
        self.best = -float("inf") if self.mode == "max" else float("inf")

    def step(self, value: float) -> bool:
        """Returns True if training should stop."""
        improved = value > self.best if self.mode == "max" else value < self.best
        if improved:
            self.best = value
            self.counter = 0
            return False
        self.counter += 1
        return self.counter >= self.patience

    @property
    def improved_last_step(self) -> bool:
        return self.counter == 0


def save_checkpoint(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    metrics: dict[str, float],
    path: str | Path,
    extra: dict[str, Any] | None = None,
) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "epoch": epoch,
        "metrics": metrics,
    }
    if extra:
        payload.update(extra)
    torch.save(payload, path)
    return path


def load_checkpoint(path: str | Path, model: torch.nn.Module,
                    map_location: str | torch.device = "cpu") -> dict[str, Any]:
    ckpt = torch.load(path, map_location=map_location, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    return ckpt


def setup_mlflow(mlflow_cfg_path: str, run_name: str) -> None:
    """Configure local file-based MLflow tracking and start a run."""
    cfg: Config = load_config(mlflow_cfg_path)
    mlflow.set_tracking_uri(cfg.tracking_uri)
    mlflow.set_experiment(cfg.experiment_name)
    mlflow.start_run(run_name=run_name)


def log_config_params(cfg: dict, prefix: str = "") -> None:
    """Flatten a nested config into MLflow params (skips long values)."""
    for key, value in cfg.items():
        name = f"{prefix}{key}"
        if isinstance(value, dict):
            log_config_params(value, prefix=f"{name}.")
        elif isinstance(value, (str, int, float, bool)) and len(str(value)) < 250:
            mlflow.log_param(name, value)


class EpochTimer:
    """Estimates total training time after the first epoch — the project's
    compute-budget guardrail (see README 'Realism constraints')."""

    def __init__(self, total_epochs: int) -> None:
        self.total_epochs = total_epochs
        self.start = time.perf_counter()
        self.epoch_times: list[float] = []
        self._epoch_start: float | None = None

    def epoch_begin(self) -> None:
        self._epoch_start = time.perf_counter()

    def epoch_end(self) -> None:
        assert self._epoch_start is not None
        self.epoch_times.append(time.perf_counter() - self._epoch_start)

    def report(self) -> str:
        if not self.epoch_times:
            return "no epochs timed yet"
        mean = sum(self.epoch_times) / len(self.epoch_times)
        remaining = (self.total_epochs - len(self.epoch_times)) * mean
        return (f"epoch {len(self.epoch_times)}/{self.total_epochs}: "
                f"{self.epoch_times[-1]:.1f}s (avg {mean:.1f}s) — "
                f"est. remaining {remaining / 60:.1f} min, "
                f"est. total {(len(self.epoch_times) * mean + remaining) / 60:.1f} min")

    def total_minutes(self) -> float:
        return (time.perf_counter() - self.start) / 60
