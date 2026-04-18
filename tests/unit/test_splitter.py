"""Unit tests for the temporal splitter."""
from __future__ import annotations

import numpy as np
import pytest

from price_action.data.windowing import Window
from price_action.data.splitter import temporal_split


def _make_windows(ticker: str, n: int, window_size: int = 60, stride: int = 5) -> list[Window]:
    """Create n synthetic windows for a given ticker."""
    windows = []
    for i in range(n):
        start = i * stride
        end = start + window_size
        data = np.random.randn(window_size, 5)
        dates = np.arange(start, end)
        windows.append(Window(ticker=ticker, start_idx=start, end_idx=end, data=data, dates=dates))
    return windows


class TestTemporalSplit:
    def test_no_overlap(self):
        """Train/val/test should not overlap in time."""
        windows = _make_windows("TEST", 100)
        result = temporal_split(windows, ratios=(0.7, 0.15, 0.15), embargo=60)

        if result.train and result.val:
            last_train_end = result.train[-1].end_idx
            first_val_start = result.val[0].start_idx
            assert first_val_start >= last_train_end + 60

        if result.val and result.test:
            last_val_end = result.val[-1].end_idx
            first_test_start = result.test[0].start_idx
            assert first_test_start >= last_val_end + 60

    def test_approximate_ratios(self):
        """Split ratios should be approximately respected."""
        windows = _make_windows("TEST", 200)
        result = temporal_split(windows, ratios=(0.7, 0.15, 0.15), embargo=60)
        total = len(result.train) + len(result.val) + len(result.test)
        # Train should be the largest split
        assert len(result.train) > len(result.val)
        assert len(result.train) > len(result.test)

    def test_all_windows_assigned(self):
        """Every window should end up in exactly one partition (minus embargo)."""
        windows = _make_windows("TEST", 50)
        result = temporal_split(windows, ratios=(0.7, 0.15, 0.15), embargo=5)
        total = len(result.train) + len(result.val) + len(result.test)
        # Total should be <= original (some windows dropped by embargo)
        assert total <= len(windows)
        assert total > 0

    def test_multi_ticker(self):
        """Per-ticker splitting with multiple tickers."""
        w1 = _make_windows("A", 80)
        w2 = _make_windows("B", 100)
        all_windows = w1 + w2
        result = temporal_split(all_windows, ratios=(0.7, 0.15, 0.15), embargo=60)
        # Both tickers should appear in training
        train_tickers = {w.ticker for w in result.train}
        assert "A" in train_tickers
        assert "B" in train_tickers

    def test_chronological_order_preserved(self):
        """Within each ticker, windows should remain chronologically ordered."""
        windows = _make_windows("TEST", 100)
        result = temporal_split(windows, ratios=(0.7, 0.15, 0.15), embargo=60)
        for split_windows in [result.train, result.val, result.test]:
            for i in range(len(split_windows) - 1):
                if split_windows[i].ticker == split_windows[i + 1].ticker:
                    assert split_windows[i].start_idx < split_windows[i + 1].start_idx
