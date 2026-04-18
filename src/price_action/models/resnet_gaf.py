"""ResNet-50 adapted for 4-channel GAF input (G·P condition).

The first convolutional layer is modified from 3→4 input channels.
The fourth channel is initialised from the mean of the RGB weights
to preserve pretrained feature detectors.
"""
from __future__ import annotations

import torch
import torch.nn as nn
from torchvision import models


def adapt_resnet_for_multichannel(
    resnet: nn.Module,
    in_channels: int = 4,
) -> nn.Module:
    """Replace conv1 with a *in_channels*-input version.

    The extra channels are initialised from the mean of the original
    3-channel weights — this preserves feature-detector quality better
    than random initialisation.

    Args:
        resnet: A ResNet model with a ``conv1`` attribute.
        in_channels: Desired number of input channels.

    Returns:
        The modified model (in-place).
    """
    old_conv = resnet.conv1
    new_conv = nn.Conv2d(
        in_channels, 64,
        kernel_size=7, stride=2, padding=3, bias=False,
    )

    with torch.no_grad():
        # Copy existing 3-channel weights
        new_conv.weight[:, :3] = old_conv.weight
        # Extra channels get the mean of the RGB weights
        mean_weight = old_conv.weight.mean(dim=1, keepdim=True)
        for ch in range(3, in_channels):
            new_conv.weight[:, ch:ch+1] = mean_weight

    resnet.conv1 = new_conv
    return resnet


def build_resnet_gaf(
    num_classes: int = 5,
    pretrained: bool = True,
    in_channels: int = 4,
) -> nn.Module:
    """Build a ResNet-50 for multi-channel GAF classification.

    Args:
        num_classes: Number of output classes.
        pretrained: Whether to start from ImageNet weights.
        in_channels: Number of GAF channels (default 4 for OHLC).

    Returns:
        A modified ResNet-50 with *in_channels* input and a fresh head.
    """
    weights = models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
    resnet = models.resnet50(weights=weights)

    # Adapt input layer for extra channels
    if in_channels != 3:
        resnet = adapt_resnet_for_multichannel(resnet, in_channels)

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
