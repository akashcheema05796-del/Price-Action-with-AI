"""Custom CNN for 60×60 4-channel GAF images (G·S condition).

A compact architecture (~500K parameters) trained from scratch,
designed for the smaller 60×60 spatial resolution of GAF encodings.
"""
from __future__ import annotations

import torch.nn as nn


class CustomCNNGAF(nn.Module):
    """4-block CNN for 60×60×4 GAF tensors.

    Architecture:
        4→32→64→128→128 with batch norm, max pool, and dropout.
        Global average pooling → 128-d → num_classes.

    Args:
        num_classes: Number of output classes.
        in_channels: Number of input channels (default 4 for OHLC GAF).
    """

    def __init__(self, num_classes: int = 5, in_channels: int = 4) -> None:
        super().__init__()
        self.features = nn.Sequential(
            # Block 1: 60→30
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            # Block 2: 30→15
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            # Block 3: 15→7
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            # Block 4: 7→3
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )

        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(p=0.4),
            nn.Linear(128, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.3),
            nn.Linear(64, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x


def build_custom_cnn_gaf(
    num_classes: int = 5,
    in_channels: int = 4,
) -> nn.Module:
    """Factory function for the G·S model.

    Args:
        num_classes: Number of output classes.
        in_channels: Number of GAF channels.

    Returns:
        A :class:`CustomCNNGAF` instance.
    """
    return CustomCNNGAF(num_classes=num_classes, in_channels=in_channels)
