"""Unit tests for the windowing module."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from price_action.data.windowing import extract_windows, extract_windows_multi


def _make_ohlcv_df(n: int = 100) -> pd.DataFrame:
    """Create a synthetic OHLCV DataFrame with n rows."""
    rng = np.random.RandomState(42)
    close = 100 + np.cumsum(rng.randn(n) * 0.5)
    df = pd.DataFrame({
        "Open": close - rng.rand(n) * 0.5,
        "High": close + rng.rand(n) * 1.0,
        "Low": close - rng.rand(n) * 1.0,
        "Close": close,
        "Volume": rng.randint(1000, 10000, n),
    }, index=pd.bdate_range("2020-01-01", periods=n, freq="B"))
    df.index.name = "Date"
    return df


class TestExtractWindows:
    def test_basic_count(self):
        df = _make_ohlcv_df(100)
        windows = extract_windows(df, "TEST", window_size=60, stride=5)
        expected = (100 - 60) // 5 + 1  # 9
        assert len(windows) == expected

    def test_window_shape(self):
        df = _make_ohlcv_df(100)
        windows = extract_windows(df, "TEST", window_size=60, stride=5)
        for w in windows:
            assert w.data.shape == (60, 5)
            assert w.dates.shape == (60,)

    def test_chronological_order(self):
        df = _make_ohlcv_df(200)
        windows = extract_windows(df, "TEST", window_size=60, stride=5)
        for i in range(len(windows) - 1):
            assert windows[i].start_idx < windows[i + 1].start_idx

    def test_ticker_stored(self):
        df = _make_ohlcv_df(100)
        windows = extract_windows(df, "AAPL", window_size=60, stride=5)
        assert all(w.ticker == "AAPL" for w in windows)

    def test_too_few_rows_raises(self):
        df = _make_ohlcv_df(30)
        with pytest.raises(ValueError, match="only 30 rows"):
            extract_windows(df, "TEST", window_size=60)

    def test_stride_1(self):
        df = _make_ohlcv_df(65)
        windows = extract_windows(df, "TEST", window_size=60, stride=1)
        assert len(windows) == 6  # 65 - 60 + 1 = 6

    def test_multi_ticker(self):
        df1 = _make_ohlcv_df(100)
        df2 = _make_ohlcv_df(120)
        dataframes = {"A": df1, "B": df2}
        windows = extract_windows_multi(dataframes, window_size=60, stride=5)
        tickers = {w.ticker for w in windows}
        assert tickers == {"A", "B"}
