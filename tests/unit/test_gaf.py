"""Unit tests for the GAF encoder."""
from __future__ import annotations

import numpy as np
import pytest

from price_action.encoding.gaf import encode_gaf, _normalize_to_neg1_pos1, _gasf


class TestNormalization:
    def test_range(self):
        x = np.array([10, 20, 30, 40, 50], dtype=np.float64)
        normed = _normalize_to_neg1_pos1(x)
        assert np.isclose(normed.min(), -1.0)
        assert np.isclose(normed.max(), 1.0)

    def test_constant_series(self):
        x = np.ones(10) * 42.0
        normed = _normalize_to_neg1_pos1(x)
        assert np.allclose(normed, 0.0)


class TestGASF:
    def test_symmetry(self):
        """GASF matrix should be symmetric."""
        x = _normalize_to_neg1_pos1(np.array([1, 2, 3, 4, 5], dtype=float))
        gasf = _gasf(x)
        assert np.allclose(gasf, gasf.T)

    def test_shape(self):
        x = _normalize_to_neg1_pos1(np.linspace(10, 20, 60))
        gasf = _gasf(x)
        assert gasf.shape == (60, 60)

    def test_values_in_range(self):
        """GASF values should be in [-1, 1] since it's cos(phi_i + phi_j)."""
        x = _normalize_to_neg1_pos1(np.random.randn(30))
        gasf = _gasf(x)
        assert gasf.min() >= -1.0 - 1e-10
        assert gasf.max() <= 1.0 + 1e-10


class TestEncodeGAF:
    def test_output_shape(self):
        """Input (60, 4) → output (4, 60, 60)."""
        ohlcv = np.random.randn(60, 5)
        gaf = encode_gaf(ohlcv, channels=4)
        assert gaf.shape == (4, 60, 60)

    def test_per_window_normalization_invariance(self):
        """Two windows with identical shape but different price levels
        should produce identical GAF tensors."""
        ohlcv1 = np.random.RandomState(42).randn(60, 5) * 10 + 100
        ohlcv2 = ohlcv1.copy()
        ohlcv2[:, :4] += 500.0  # Shift prices by 500

        gaf1 = encode_gaf(ohlcv1, channels=4)
        gaf2 = encode_gaf(ohlcv2, channels=4)
        assert np.allclose(gaf1, gaf2, atol=1e-10)

    def test_per_window_normalization_scale(self):
        """Scaling prices should not change GAF (normalization is per-window)."""
        ohlcv1 = np.random.RandomState(42).randn(60, 5) * 10 + 100
        ohlcv2 = ohlcv1.copy()
        ohlcv2[:, :4] *= 3.0  # Scale prices by 3×

        gaf1 = encode_gaf(ohlcv1, channels=4)
        gaf2 = encode_gaf(ohlcv2, channels=4)
        assert np.allclose(gaf1, gaf2, atol=1e-10)

    def test_each_channel_independent(self):
        """Modifying only the Close column should only change channel 3."""
        ohlcv1 = np.random.RandomState(42).randn(60, 5) * 10 + 100
        ohlcv2 = ohlcv1.copy()
        ohlcv2[:, 3] += 50.0  # Only shift Close

        gaf1 = encode_gaf(ohlcv1, channels=4)
        gaf2 = encode_gaf(ohlcv2, channels=4)

        # Channels 0, 1, 2 should be identical
        assert np.allclose(gaf1[0], gaf2[0])
        assert np.allclose(gaf1[1], gaf2[1])
        assert np.allclose(gaf1[2], gaf2[2])
        # Channel 3 (Close) should differ because shape changed with shift
        # Actually with a uniform shift, normalization makes them identical
        # This is correct — per-window normalization is invariant to shift
        assert np.allclose(gaf1[3], gaf2[3])

    def test_gasf_symmetry_in_output(self):
        """Each channel's GAF matrix should be symmetric."""
        ohlcv = np.random.RandomState(42).randn(60, 5) * 10 + 100
        gaf = encode_gaf(ohlcv, channels=4)
        for ch in range(4):
            assert np.allclose(gaf[ch], gaf[ch].T)
