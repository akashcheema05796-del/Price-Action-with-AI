"""Sliding-window extraction from OHLCV DataFrames."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd


@dataclass
class Window:
    """A single price window extracted from a ticker's OHLCV history.

    Attributes:
        ticker: Source ticker symbol.
        start_idx: Integer iloc start in the original DataFrame.
        end_idx: Integer iloc end (exclusive) in the original DataFrame.
        data: ``(window_size, 5)`` array of [Open, High, Low, Close, Volume].
        dates: Array of datetime values for each candle in the window.
    """
    ticker: str
    start_idx: int
    end_idx: int
    data: np.ndarray       # shape (window_size, 5)
    dates: np.ndarray      # shape (window_size,)


def extract_windows(
    df: pd.DataFrame,
    ticker: str,
    window_size: int = 60,
    stride: int = 5,
) -> list[Window]:
    """Extract overlapping fixed-size windows from an OHLCV DataFrame.

    Args:
        df: DataFrame with columns ``[Open, High, Low, Close, Volume]``
            and a ``DatetimeIndex``.
        ticker: Ticker symbol (stored in each :class:`Window`).
        window_size: Number of candles per window.
        stride: Step between successive window starts.

    Returns:
        List of :class:`Window` objects in chronological order.

    Raises:
        ValueError: If the DataFrame has fewer rows than *window_size*.
    """
    n = len(df)
    if n < window_size:
        raise ValueError(
            f"{ticker}: only {n} rows, need at least {window_size}"
        )

    ohlcv_cols = ["Open", "High", "Low", "Close", "Volume"]
    values = df[ohlcv_cols].values.astype(np.float64)
    dates = df.index.values

    windows: list[Window] = []
    for start in range(0, n - window_size + 1, stride):
        end = start + window_size
        windows.append(
            Window(
                ticker=ticker,
                start_idx=start,
                end_idx=end,
                data=values[start:end].copy(),
                dates=dates[start:end].copy(),
            )
        )
    return windows


def extract_windows_multi(
    dataframes: dict[str, pd.DataFrame],
    window_size: int = 60,
    stride: int = 5,
) -> list[Window]:
    """Extract windows from multiple tickers.

    Args:
        dataframes: ``{ticker: DataFrame}`` mapping.
        window_size: Number of candles per window.
        stride: Step between successive window starts.

    Returns:
        Flat list of :class:`Window` objects, grouped by ticker then time.
    """
    all_windows: list[Window] = []
    for ticker in sorted(dataframes.keys()):
        df = dataframes[ticker]
        all_windows.extend(
            extract_windows(df, ticker, window_size=window_size, stride=stride)
        )
    return all_windows
