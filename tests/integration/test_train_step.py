"""Integration test: single training step for all 4 models.

Builds a small loader from synthetic data, performs one forward+backward
pass, and verifies loss is finite and parameters changed.
Also includes the overfitting test: each model must reach >95% train
accuracy on 50 synthetic samples within 50 epochs.
"""
from __future__ import annotations

import numpy as np
import pytest
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

from price_action.models.resnet_visual import build_resnet_visual
from price_action.models.resnet_gaf import build_resnet_gaf
from price_action.models.custom_cnn_visual import build_custom_cnn_visual
from price_action.models.custom_cnn_gaf import build_custom_cnn_gaf

NUM_CLASSES = 5
BATCH = 10
N_SAMPLES = 50


def _make_visual_loader(n: int = N_SAMPLES):
    """Create a small DataLoader with random 224×224 RGB images."""
    torch.manual_seed(42)
    x = torch.randn(n, 3, 224, 224)
    y = torch.randint(0, NUM_CLASSES, (n,))
    return DataLoader(TensorDataset(x, y), batch_size=BATCH)


def _make_gaf_loader(n: int = N_SAMPLES):
    """Create a small DataLoader with random 60×60 4-channel tensors."""
    torch.manual_seed(42)
    x = torch.randn(n, 4, 60, 60)
    y = torch.randint(0, NUM_CLASSES, (n,))
    return DataLoader(TensorDataset(x, y), batch_size=BATCH)


class TestTrainStep:
    @pytest.mark.parametrize("build_fn,loader_fn", [
        (lambda: build_resnet_visual(NUM_CLASSES, pretrained=False), _make_visual_loader),
        (lambda: build_resnet_gaf(NUM_CLASSES, pretrained=False, in_channels=4), _make_gaf_loader),
        (lambda: build_custom_cnn_visual(NUM_CLASSES), _make_visual_loader),
        (lambda: build_custom_cnn_gaf(NUM_CLASSES, in_channels=4), _make_gaf_loader),
    ])
    def test_single_step(self, build_fn, loader_fn):
        """One forward+backward step: loss is finite and parameters change."""
        model = build_fn()
        loader = loader_fn()
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

        # Save initial params
        initial_params = {n: p.clone() for n, p in model.named_parameters() if p.requires_grad}

        model.train()
        for x, y in loader:
            out = model(x)
            loss = criterion(out, y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            break  # One step only

        assert torch.isfinite(torch.tensor(loss.item()))

        # At least some parameters should have changed
        changed = False
        for n, p in model.named_parameters():
            if n in initial_params and not torch.equal(p, initial_params[n]):
                changed = True
                break
        assert changed, "No parameters changed after one training step"


class TestOverfitting:
    """The overfitting test: on 50 synthetic samples, a correct model+loop
    must reach >95% training accuracy in <50 epochs."""

    def _overfit(self, model, loader, max_epochs=50):
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        model.train()

        for epoch in range(max_epochs):
            correct = 0
            total = 0
            for x, y in loader:
                out = model(x)
                loss = criterion(out, y)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                _, preds = out.max(1)
                correct += preds.eq(y).sum().item()
                total += y.size(0)
            acc = correct / total
            if acc > 0.95:
                return acc, epoch
        return correct / total, max_epochs

    def test_overfit_custom_cnn_visual(self):
        model = build_custom_cnn_visual(NUM_CLASSES)
        loader = _make_visual_loader()
        acc, epoch = self._overfit(model, loader)
        assert acc > 0.95, f"Failed to overfit: acc={acc:.2f} at epoch {epoch}"

    def test_overfit_custom_cnn_gaf(self):
        model = build_custom_cnn_gaf(NUM_CLASSES, in_channels=4)
        loader = _make_gaf_loader()
        acc, epoch = self._overfit(model, loader)
        assert acc > 0.95, f"Failed to overfit: acc={acc:.2f} at epoch {epoch}"
