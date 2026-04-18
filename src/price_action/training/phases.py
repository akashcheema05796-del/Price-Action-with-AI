"""Freeze / unfreeze logic for pretrained ResNet fine-tuning.

Phase 1: freeze backbone, train only the classification head.
Phase 2: unfreeze everything, train end-to-end with a lower LR.
"""
from __future__ import annotations

import torch.nn as nn


def freeze_backbone(model: nn.Module) -> None:
    """Freeze all parameters except the final ``fc`` layer.

    Args:
        model: A ResNet-like model with an ``fc`` attribute.
    """
    for name, param in model.named_parameters():
        if not name.startswith("fc"):
            param.requires_grad = False


def unfreeze_all(model: nn.Module) -> None:
    """Unfreeze every parameter in the model.

    Args:
        model: Any :class:`nn.Module`.
    """
    for param in model.parameters():
        param.requires_grad = True


def get_param_groups(
    model: nn.Module,
    backbone_lr: float,
    head_lr: float,
) -> list[dict]:
    """Return separate parameter groups for backbone and head.

    Useful after unfreezing so the backbone trains with a lower LR than
    the freshly-initialised head.

    Args:
        model: A ResNet-like model with an ``fc`` attribute.
        backbone_lr: Learning rate for backbone parameters.
        head_lr: Learning rate for ``fc`` parameters.

    Returns:
        List of two dicts suitable for :class:`torch.optim.Optimizer`.
    """
    backbone_params = []
    head_params = []
    for name, param in model.named_parameters():
        if name.startswith("fc"):
            head_params.append(param)
        else:
            backbone_params.append(param)

    return [
        {"params": backbone_params, "lr": backbone_lr},
        {"params": head_params, "lr": head_lr},
    ]
