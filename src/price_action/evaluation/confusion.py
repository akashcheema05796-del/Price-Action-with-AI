"""Confusion matrix plotting."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

from price_action.data.labeler import LABEL_NAMES


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    label_names: list[str] | None = None,
    title: str = "Confusion Matrix",
    save_path: str | Path | None = None,
    normalize: str | None = "true",
) -> plt.Figure:
    """Plot a confusion matrix.

    Args:
        y_true: Ground-truth labels.
        y_pred: Predicted labels.
        label_names: Class names.
        title: Plot title.
        save_path: If given, save the figure.
        normalize: ``"true"``, ``"pred"``, ``"all"``, or ``None``.

    Returns:
        The matplotlib Figure.
    """
    if label_names is None:
        label_names = LABEL_NAMES

    cm = confusion_matrix(y_true, y_pred, labels=range(len(label_names)),
                          normalize=normalize)

    fig, ax = plt.subplots(figsize=(8, 7))
    disp = ConfusionMatrixDisplay(cm, display_labels=label_names)
    disp.plot(ax=ax, cmap="Blues", values_format=".2f" if normalize else "d")
    ax.set_title(title, fontsize=14)
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()

    if save_path:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")

    plt.close(fig)
    return fig


def plot_confusion_grid(
    results: dict[str, tuple[np.ndarray, np.ndarray]],
    label_names: list[str] | None = None,
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Plot a 2×2 grid of confusion matrices for all conditions.

    Args:
        results: ``{condition_name: (y_true, y_pred)}`` mapping.
        label_names: Class names.
        save_path: If given, save the figure.

    Returns:
        The matplotlib Figure.
    """
    if label_names is None:
        label_names = LABEL_NAMES

    conditions = sorted(results.keys())
    fig, axes = plt.subplots(2, 2, figsize=(16, 14))

    for idx, (cond, ax) in enumerate(zip(conditions, axes.flat)):
        y_true, y_pred = results[cond]
        cm = confusion_matrix(y_true, y_pred, labels=range(len(label_names)),
                              normalize="true")
        disp = ConfusionMatrixDisplay(cm, display_labels=label_names)
        disp.plot(ax=ax, cmap="Blues", values_format=".2f")
        ax.set_title(cond, fontsize=12)

    # Hide unused axes
    for idx in range(len(conditions), 4):
        axes.flat[idx].set_visible(False)

    plt.suptitle("Confusion Matrices — All Conditions", fontsize=16)
    plt.tight_layout()

    if save_path:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")

    plt.close(fig)
    return fig
