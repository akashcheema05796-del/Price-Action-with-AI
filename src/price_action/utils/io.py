"""Checkpoint save / load helpers."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn


def save_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    metrics: dict[str, float],
    path: str | Path,
) -> None:
    """Save a training checkpoint.

    Args:
        model: The model whose ``state_dict`` will be saved.
        optimizer: The optimizer whose ``state_dict`` will be saved.
        epoch: Current epoch number.
        metrics: Dict of metric-name → value at save time.
        path: Filepath for the checkpoint ``.pt`` file.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "metrics": metrics,
        },
        path,
    )


def load_checkpoint(
    path: str | Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
) -> dict[str, Any]:
    """Load a training checkpoint.

    Args:
        path: Path to the ``.pt`` file.
        model: Model to load ``state_dict`` into.
        optimizer: Optional optimizer to restore.

    Returns:
        The full checkpoint dict (contains ``epoch``, ``metrics``, etc.).
    """
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    if optimizer is not None:
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    return ckpt
