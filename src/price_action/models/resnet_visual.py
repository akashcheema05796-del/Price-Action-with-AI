"""ResNet-50 for 3-channel visual chart images (V·P condition)."""
from __future__ import annotations

import torch.nn as nn
from torchvision import models


def build_resnet_visual(
    num_classes: int = 5,
    pretrained: bool = True,
) -> nn.Module:
    """Build a ResNet-50 for 224×224 RGB chart classification.

    The final fully-connected layer is replaced with a new head that
    maps to *num_classes*.  When *pretrained* is True, ImageNet weights
    are loaded.

    Args:
        num_classes: Number of output classes.
        pretrained: Whether to initialise from ImageNet weights.

    Returns:
        A :class:`nn.Module` ready for training.
    """
    weights = models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
    resnet = models.resnet50(weights=weights)

    # Replace the classification head
    in_features = resnet.fc.in_features
    resnet.fc = nn.Sequential(
        nn.Dropout(p=0.3),
        nn.Linear(in_features, 256),
        nn.ReLU(inplace=True),
        nn.Dropout(p=0.2),
        nn.Linear(256, num_classes),
    )

    return resnet
