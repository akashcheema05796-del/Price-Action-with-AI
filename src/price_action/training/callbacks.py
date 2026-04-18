"""Early stopping and model checkpointing callbacks."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import torch.nn as nn

from price_action.utils.io import save_checkpoint


class EarlyStopping:
    """Stop training if val loss doesn't improve for *patience* epochs.

    Args:
        patience: Number of epochs to wait before stopping.
        min_delta: Minimum improvement to count as progress.
    """

    def __init__(self, patience: int = 5, min_delta: float = 1e-4) -> None:
        self.patience = patience
        self.min_delta = min_delta
        self.best_loss: float | None = None
        self.counter: int = 0
        self.should_stop: bool = False

    def __call__(self, val_loss: float) -> bool:
        """Update state and return True if training should stop.

        Args:
            val_loss: Current epoch's validation loss.

        Returns:
            True if patience has been exhausted.
        """
        if self.best_loss is None:
            self.best_loss = val_loss
            return False

        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True
                return True
        return False


class ModelCheckpoint:
    """Save the model whenever val loss improves.

    Args:
        save_dir: Directory for checkpoint files.
        filename_template: Template with ``{epoch}`` and ``{val_loss}``
            placeholders.
    """

    def __init__(
        self,
        save_dir: str | Path,
        filename_template: str = "best_model.pt",
    ) -> None:
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self.filename_template = filename_template
        self.best_loss: float | None = None
        self.best_path: Path | None = None

    def __call__(
        self,
        model: nn.Module,
        optimizer,
        epoch: int,
        val_loss: float,
        metrics: dict[str, float] | None = None,
    ) -> bool:
        """Save checkpoint if val_loss improved.

        Returns:
            True if a checkpoint was saved.
        """
        if self.best_loss is None or val_loss < self.best_loss:
            self.best_loss = val_loss
            path = self.save_dir / self.filename_template
            save_checkpoint(
                model, optimizer, epoch,
                {"val_loss": val_loss, **(metrics or {})},
                path,
            )
            self.best_path = path
            return True
        return False
