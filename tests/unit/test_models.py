"""Unit tests for all 4 model architectures.

Tests: forward pass shape, gradient flow, parameter count sanity.
"""
from __future__ import annotations

import pytest
import torch

from price_action.models.resnet_visual import build_resnet_visual
from price_action.models.resnet_gaf import build_resnet_gaf
from price_action.models.custom_cnn_visual import build_custom_cnn_visual
from price_action.models.custom_cnn_gaf import build_custom_cnn_gaf

NUM_CLASSES = 5
BATCH = 2


class TestResNetVisual:
    def test_forward_shape(self):
        model = build_resnet_visual(NUM_CLASSES, pretrained=False)
        x = torch.randn(BATCH, 3, 224, 224)
        out = model(x)
        assert out.shape == (BATCH, NUM_CLASSES)

    def test_gradient_flow(self):
        model = build_resnet_visual(NUM_CLASSES, pretrained=False)
        x = torch.randn(BATCH, 3, 224, 224)
        out = model(x)
        loss = out.sum()
        loss.backward()
        for name, p in model.named_parameters():
            if p.requires_grad:
                assert p.grad is not None, f"No grad for {name}"
                assert p.grad.abs().sum() > 0, f"Zero grad for {name}"

    def test_parameter_count(self):
        model = build_resnet_visual(NUM_CLASSES, pretrained=False)
        n_params = sum(p.numel() for p in model.parameters())
        assert 20_000_000 < n_params < 30_000_000  # ~24M


class TestResNetGAF:
    def test_forward_shape(self):
        model = build_resnet_gaf(NUM_CLASSES, pretrained=False, in_channels=4)
        x = torch.randn(BATCH, 4, 224, 224)
        out = model(x)
        assert out.shape == (BATCH, NUM_CLASSES)

    def test_no_nan_with_4ch(self):
        """4-channel input should not produce NaNs."""
        model = build_resnet_gaf(NUM_CLASSES, pretrained=False, in_channels=4)
        x = torch.randn(BATCH, 4, 224, 224)
        out = model(x)
        assert not torch.isnan(out).any()

    def test_gradient_flow(self):
        model = build_resnet_gaf(NUM_CLASSES, pretrained=False, in_channels=4)
        x = torch.randn(BATCH, 4, 224, 224)
        out = model(x)
        loss = out.sum()
        loss.backward()
        for name, p in model.named_parameters():
            if p.requires_grad:
                assert p.grad is not None


class TestCustomCNNVisual:
    def test_forward_shape(self):
        model = build_custom_cnn_visual(NUM_CLASSES)
        x = torch.randn(BATCH, 3, 224, 224)
        out = model(x)
        assert out.shape == (BATCH, NUM_CLASSES)

    def test_gradient_flow(self):
        model = build_custom_cnn_visual(NUM_CLASSES)
        x = torch.randn(BATCH, 3, 224, 224)
        out = model(x)
        loss = out.sum()
        loss.backward()
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        assert len(grads) > 0

    def test_parameter_count(self):
        model = build_custom_cnn_visual(NUM_CLASSES)
        n_params = sum(p.numel() for p in model.parameters())
        assert 500_000 < n_params < 5_000_000  # ~2M


class TestCustomCNNGAF:
    def test_forward_shape(self):
        model = build_custom_cnn_gaf(NUM_CLASSES, in_channels=4)
        x = torch.randn(BATCH, 4, 60, 60)
        out = model(x)
        assert out.shape == (BATCH, NUM_CLASSES)

    def test_gradient_flow(self):
        model = build_custom_cnn_gaf(NUM_CLASSES, in_channels=4)
        x = torch.randn(BATCH, 4, 60, 60)
        out = model(x)
        loss = out.sum()
        loss.backward()
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        assert len(grads) > 0

    def test_parameter_count(self):
        model = build_custom_cnn_gaf(NUM_CLASSES, in_channels=4)
        n_params = sum(p.numel() for p in model.parameters())
        assert 100_000 < n_params < 2_000_000  # ~500K
