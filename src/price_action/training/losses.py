"""Weighted cross-entropy and optional focal loss."""
from __future__ import annotations

from collections import Counter
from typing import Sequence

import torch
import torch.nn as nn


def compute_class_weights(
    labels: Sequence[int],
    num_classes: int = 5,
) -> torch.Tensor:
    """Compute inverse-frequency class weights from training labels.

    Weight for class *c* = total_samples / (num_classes × count_c).

    Args:
        labels: Iterable of integer class labels.
        num_classes: Total number of classes.

    Returns:
        ``(num_classes,)`` float tensor of weights.
    """
    counts = Counter(labels)
    total = len(labels)
    weights = torch.zeros(num_classes, dtype=torch.float32)
    for cls in range(num_classes):
        c = counts.get(cls, 1)  # Avoid division by zero
        weights[cls] = total / (num_classes * c)
    return weights


def build_criterion(
    class_weights: torch.Tensor | None = None,
    device: torch.device | str = "cpu",
) -> nn.Module:
    """Build a weighted cross-entropy loss.

    Args:
        class_weights: Optional per-class weights (from :func:`compute_class_weights`).
        device: Device to move weights to.

    Returns:
        A :class:`nn.CrossEntropyLoss` instance.
    """
    if class_weights is not None:
        class_weights = class_weights.to(device)
    return nn.CrossEntropyLoss(weight=class_weights)
