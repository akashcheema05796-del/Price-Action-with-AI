"""JSON + TensorBoard logging helpers."""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from torch.utils.tensorboard import SummaryWriter


def get_logger(name: str, level: int = logging.INFO) -> logging.Logger:
    """Return a stdlib logger with a sensible format.

    Args:
        name: Logger name (typically ``__name__``).
        level: Logging level.

    Returns:
        Configured :class:`logging.Logger`.
    """
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        fmt = logging.Formatter(
            "%(asctime)s | %(name)s | %(levelname)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(fmt)
        logger.addHandler(handler)
    logger.setLevel(level)
    return logger


class RunLogger:
    """Combined JSON-file and TensorBoard logger for a single training run.

    Args:
        log_dir: Directory to write ``history.json`` and TensorBoard events.
    """

    def __init__(self, log_dir: str | Path) -> None:
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.json_path = self.log_dir / "history.json"
        self.tb_writer = SummaryWriter(log_dir=str(self.log_dir))
        self.history: list[dict[str, Any]] = []

    def log_epoch(self, epoch: int, metrics: dict[str, float]) -> None:
        """Record metrics for one epoch.

        Args:
            epoch: 0-indexed epoch number.
            metrics: Dict of metric-name → value.
        """
        record = {"epoch": epoch, **metrics}
        self.history.append(record)

        # Write to TensorBoard
        for key, value in metrics.items():
            self.tb_writer.add_scalar(key, value, epoch)

        # Overwrite JSON atomically
        with open(self.json_path, "w") as f:
            json.dump(self.history, f, indent=2)

    def close(self) -> None:
        """Flush and close the TensorBoard writer."""
        self.tb_writer.close()
