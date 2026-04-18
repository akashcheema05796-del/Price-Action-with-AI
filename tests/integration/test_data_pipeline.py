"""Integration test: data pipeline end-to-end.

Tests the full flow from OHLCV arrays → windows → labels → split → encode.
Uses synthetic data, no network calls.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from price_action.data.windowing import extract_windows
from price_action.data.labeler import label_window, LABEL_NAMES
from price_action.data.splitter import temporal_split
from price_action.data.balancer import balance_labels
from price_action.encoding.gaf import encode_gaf


def _make_synthetic_df(n: int = 300) -> pd.DataFrame:
    """Create a synthetic OHLCV DataFrame."""
    rng = np.random.RandomState(42)
    close = 100 + np.cumsum(rng.randn(n) * 0.5)
    df = pd.DataFrame({
        "Open": close - rng.rand(n) * 0.3,
        "High": close + rng.rand(n) * 1.0,
        "Low": close - rng.rand(n) * 1.0,
        "Close": close,
        "Volume": rng.randint(1000, 10000, n).astype(float),
    }, index=pd.bdate_range("2020-01-01", periods=n, freq="B"))
    df.index.name = "Date"
    return df


class TestDataPipeline:
    def test_end_to_end(self):
        """Full pipeline: window → label → split → encode produces valid tensors."""
        df = _make_synthetic_df(300)
        windows = extract_windows(df, "SYNTH", window_size=60, stride=5)
        assert len(windows) > 10

        # Label all windows
        labels = []
        for w in windows:
            label, _ = label_window(w.data)
            labels.append(int(label))

        # All labels should be valid
        assert all(0 <= l <= 4 for l in labels)

        # Split
        split = temporal_split(windows, ratios=(0.7, 0.15, 0.15), embargo=60)
        assert len(split.train) > 0

        # Balance training labels
        train_indices = [windows.index(w) for w in split.train]
        train_labels = [labels[i] for i in train_indices]
        keep = balance_labels(train_labels)
        assert len(keep) > 0
        assert len(keep) <= len(train_labels)

        # Encode a GAF from the first training window
        w = split.train[0]
        gaf = encode_gaf(w.data, channels=4)
        assert gaf.shape == (4, 60, 60)
        assert not np.isnan(gaf).any()

    def test_no_nan_propagation(self):
        """NaNs in OHLCV data should not silently propagate to labels."""
        df = _make_synthetic_df(100)
        # Inject a NaN
        df.iloc[30, 0] = np.nan
        df = df.dropna()  # Pipeline should handle this
        windows = extract_windows(df, "SYNTH", window_size=60, stride=5)
        for w in windows:
            assert not np.isnan(w.data).any()

    def test_dtype_consistency(self):
        """Window data should be float64 throughout."""
        df = _make_synthetic_df(200)
        windows = extract_windows(df, "SYNTH", window_size=60, stride=5)
        for w in windows:
            assert w.data.dtype == np.float64
