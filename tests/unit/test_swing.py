"""Unit tests for the swing detector."""
from __future__ import annotations

import numpy as np
import pytest

from price_action.data.swing import detect_swings, detect_swings_ohlc


class TestDetectSwings:
    def test_sine_wave_peaks_and_troughs(self):
        """A sine wave should produce swings at peaks and troughs."""
        x = np.sin(np.linspace(0, 4 * np.pi, 200))
        highs, lows = detect_swings(x, prominence=0.01)
        # Should find ~2 peaks and ~2 troughs
        assert len(highs) >= 1
        assert len(lows) >= 1
        # Peaks should be near π/2 and 5π/2
        for h in highs:
            assert x[h] > 0.5  # Near peak value

    def test_flat_series_no_swings(self):
        """A constant series should produce zero swings."""
        x = np.ones(100) * 50.0
        highs, lows = detect_swings(x, prominence=0.02)
        assert len(highs) == 0
        assert len(lows) == 0

    def test_monotonic_rising(self):
        """A monotonically rising series has no internal swings."""
        x = np.linspace(100, 200, 100)
        highs, lows = detect_swings(x, prominence=0.02)
        # May find endpoints but no internal swings
        assert len(highs) == 0
        assert len(lows) == 0

    def test_monotonic_falling(self):
        """A monotonically falling series has no internal swings."""
        x = np.linspace(200, 100, 100)
        highs, lows = detect_swings(x, prominence=0.02)
        assert len(highs) == 0
        assert len(lows) == 0

    def test_v_shape(self):
        """A V-shape should detect one swing low."""
        x = np.concatenate([np.linspace(100, 80, 30), np.linspace(80, 100, 30)])
        highs, lows = detect_swings(x, prominence=0.01)
        assert len(lows) >= 1


class TestDetectSwingsOHLC:
    def test_basic_shape(self):
        """Should return index arrays for a simple OHLCV array."""
        rng = np.random.RandomState(42)
        n = 60
        close = 100 + np.cumsum(rng.randn(n) * 0.5)
        ohlcv = np.column_stack([
            close - rng.rand(n) * 0.3,
            close + rng.rand(n) * 0.5,
            close - rng.rand(n) * 0.5,
            close,
            rng.randint(1000, 10000, n),
        ])
        highs, lows = detect_swings_ohlc(ohlcv, prominence=0.02)
        assert highs.ndim == 1
        assert lows.ndim == 1
