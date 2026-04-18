"""Classification metrics: macro-F1, per-class precision/recall/F1, accuracy."""
from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    precision_recall_fscore_support,
)

from price_action.data.labeler import LABEL_NAMES


def predict(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device | str = "cpu",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run inference and collect predictions, true labels, and logits.

    Args:
        model: Trained model.
        loader: DataLoader with (inputs, labels) pairs.
        device: Compute device.

    Returns:
        ``(y_true, y_pred, logits)`` — numpy arrays.
    """
    device = torch.device(device) if isinstance(device, str) else device
    model = model.to(device)
    model.eval()

    all_preds = []
    all_targets = []
    all_logits = []

    with torch.no_grad():
        for inputs, targets in loader:
            inputs = inputs.to(device)
            logits = model(inputs)
            preds = logits.argmax(dim=1)
            all_preds.append(preds.cpu().numpy())
            all_targets.append(targets.numpy())
            all_logits.append(logits.cpu().numpy())

    return (
        np.concatenate(all_targets),
        np.concatenate(all_preds),
        np.concatenate(all_logits),
    )


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    label_names: list[str] | None = None,
) -> dict[str, Any]:
    """Compute macro-F1, accuracy, and per-class metrics.

    Args:
        y_true: Ground-truth labels.
        y_pred: Predicted labels.
        label_names: Class names for the report.

    Returns:
        Dict with ``"macro_f1"``, ``"accuracy"``, ``"per_class"``
        (precision, recall, f1, support per class), and ``"report"``
        (text classification report).
    """
    if label_names is None:
        label_names = LABEL_NAMES

    all_labels = list(range(len(label_names)))
    macro_f1 = f1_score(y_true, y_pred, average="macro", labels=all_labels, zero_division=0)
    accuracy = accuracy_score(y_true, y_pred)

    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=range(len(label_names)), zero_division=0,
    )

    per_class = {}
    for i, name in enumerate(label_names):
        per_class[name] = {
            "precision": float(precision[i]),
            "recall": float(recall[i]),
            "f1": float(f1[i]),
            "support": int(support[i]),
        }

    report = classification_report(
        y_true, y_pred,
        labels=all_labels,
        target_names=label_names,
        zero_division=0,
    )

    return {
        "macro_f1": float(macro_f1),
        "accuracy": float(accuracy),
        "per_class": per_class,
        "report": report,
    }


def aggregate_seed_results(
    seed_metrics: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compute mean ± std of metrics across seeds.

    Args:
        seed_metrics: List of metric dicts (one per seed), each from
            :func:`compute_metrics`.

    Returns:
        Dict with ``"macro_f1_mean"``, ``"macro_f1_std"``,
        ``"accuracy_mean"``, ``"accuracy_std"``.
    """
    f1s = [m["macro_f1"] for m in seed_metrics]
    accs = [m["accuracy"] for m in seed_metrics]

    return {
        "macro_f1_mean": float(np.mean(f1s)),
        "macro_f1_std": float(np.std(f1s)),
        "accuracy_mean": float(np.mean(accs)),
        "accuracy_std": float(np.std(accs)),
        "n_seeds": len(seed_metrics),
    }
