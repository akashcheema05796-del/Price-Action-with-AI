"""Smoke test: full pipeline with minimal data.

Uses synthetic data (no network calls) to verify the entire pipeline
from data → encode → train → evaluate works end-to-end.
"""
from __future__ import annotations

import numpy as np
import pytest
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

from price_action.models.custom_cnn_visual import build_custom_cnn_visual
from price_action.models.custom_cnn_gaf import build_custom_cnn_gaf
from price_action.training.loop import fit
from price_action.training.losses import compute_class_weights, build_criterion
from price_action.evaluation.metrics import predict, compute_metrics

NUM_CLASSES = 5
N_SAMPLES = 30
BATCH = 10


class TestFullPipeline:
    def _run_condition(self, model, input_shape):
        """Run a minimal train → evaluate cycle."""
        torch.manual_seed(42)
        x_train = torch.randn(N_SAMPLES, *input_shape)
        y_train = torch.randint(0, NUM_CLASSES, (N_SAMPLES,))
        x_val = torch.randn(10, *input_shape)
        y_val = torch.randint(0, NUM_CLASSES, (10,))

        train_loader = DataLoader(TensorDataset(x_train, y_train), batch_size=BATCH)
        val_loader = DataLoader(TensorDataset(x_val, y_val), batch_size=BATCH)

        weights = compute_class_weights(y_train.tolist(), NUM_CLASSES)
        criterion = build_criterion(weights)

        result = fit(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            criterion=criterion,
            epochs=2,
            learning_rate=1e-3,
            patience=5,
        )

        assert "best_val_loss" in result
        assert result["best_val_loss"] > 0

        # Evaluate
        y_true, y_pred, _ = predict(model, val_loader)
        metrics = compute_metrics(y_true, y_pred)
        assert "macro_f1" in metrics
        assert 0 <= metrics["macro_f1"] <= 1.0

    def test_visual_scratch(self):
        model = build_custom_cnn_visual(NUM_CLASSES)
        self._run_condition(model, (3, 224, 224))

    def test_gaf_scratch(self):
        model = build_custom_cnn_gaf(NUM_CLASSES, in_channels=4)
        self._run_condition(model, (4, 60, 60))
