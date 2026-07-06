"""CUDA auto-detection with CPU fallback. Everything runs (slower) without a GPU."""
from __future__ import annotations

import torch


def get_device(prefer: str | None = None) -> torch.device:
    """Return the best available device.

    prefer: explicitly request 'cuda' or 'cpu'. Requesting 'cuda' without a
    GPU falls back to CPU with no error, per the project's realism constraints.
    """
    if prefer == "cpu":
        return torch.device("cpu")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(device)


def device_summary() -> str:
    """Human-readable device description for logs and benchmark reports."""
    if torch.cuda.is_available():
        name = torch.cuda.get_device_name(0)
        mem_gb = torch.cuda.get_device_properties(0).total_memory / 1024**3
        return f"GPU: {name} ({mem_gb:.1f} GB VRAM), CUDA {torch.version.cuda}"
    return f"CPU only ({torch.get_num_threads()} threads)"


def amp_enabled(requested: bool) -> bool:
    """Mixed precision only when CUDA is actually available."""
    return bool(requested) and torch.cuda.is_available()
