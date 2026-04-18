"""Training / validation curve plots."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt


def plot_training_curves(
    history: list[dict[str, float]] | str | Path,
    title: str = "Training Curves",
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Plot loss and accuracy curves from a training history.

    Args:
        history: Either a list of epoch dicts or a path to ``history.json``.
        title: Plot title.
        save_path: If given, save the figure.

    Returns:
        The matplotlib Figure.
    """
    if isinstance(history, (str, Path)):
        with open(history, "r") as f:
            history = json.load(f)

    epochs = list(range(len(history)))
    train_loss = [h["train_loss"] for h in history]
    val_loss = [h["val_loss"] for h in history]
    train_acc = [h["train_acc"] for h in history]
    val_acc = [h["val_acc"] for h in history]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Loss
    ax1.plot(epochs, train_loss, label="Train Loss", color="#1f77b4")
    ax1.plot(epochs, val_loss, label="Val Loss", color="#ff7f0e")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.set_title("Loss")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Accuracy
    ax2.plot(epochs, train_acc, label="Train Acc", color="#1f77b4")
    ax2.plot(epochs, val_acc, label="Val Acc", color="#ff7f0e")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy")
    ax2.set_title("Accuracy")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.suptitle(title, fontsize=14)
    plt.tight_layout()

    if save_path:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")

    plt.close(fig)
    return fig
