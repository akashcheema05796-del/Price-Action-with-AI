"""Custom CNN for 224×224 RGB visual charts (V·S condition).

A lightweight architecture (~2M parameters) trained from scratch.
"""
from __future__ import annotations

import torch.nn as nn


class CustomCNNVisual(nn.Module):
    """5-block CNN for 224×224×3 chart images.

    Architecture:
        3→32→64→128→256→256 with batch norm, max pool, and dropout.
        Global average pooling → 256-d → num_classes.

    Args:
        num_classes: Number of output classes.
        in_channels: Number of input channels (default 3).
    """

    def __init__(self, num_classes: int = 5, in_channels: int = 3) -> None:
        super().__init__()
        self.features = nn.Sequential(
            # Block 1: 224→112
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            # Block 2: 112→56
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            # Block 3: 56→28
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            # Block 4: 28→14
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            # Block 5: 14→7
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )

        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(p=0.4),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.3),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x


def build_custom_cnn_visual(num_classes: int = 5) -> nn.Module:
    """Factory function for the V·S model.

    Args:
        num_classes: Number of output classes.

    Returns:
        A :class:`CustomCNNVisual` instance.
    """
    return CustomCNNVisual(num_classes=num_classes)
