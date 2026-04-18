"""Strict per-ticker temporal split with embargo."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from price_action.data.windowing import Window


@dataclass
class SplitResult:
    """The three partitions of windows.

    Attributes:
        train: Training windows.
        val: Validation windows.
        test: Test windows.
    """
    train: list[Window]
    val: list[Window]
    test: list[Window]


def temporal_split(
    windows: list[Window],
    ratios: tuple[float, float, float] = (0.70, 0.15, 0.15),
    embargo: int = 60,
) -> SplitResult:
    """Split windows per-ticker chronologically with an embargo gap.

    Within each ticker's windows (already in chronological order):
      - First ``ratios[0]`` fraction → train
      - Drop *embargo* candles worth of windows at the boundary
      - Next ``ratios[1]`` fraction → val
      - Drop *embargo* candles worth of windows at the boundary
      - Last ``ratios[2]`` fraction → test

    Args:
        windows: All windows, potentially from multiple tickers.
        ratios: ``(train_frac, val_frac, test_frac)``, must sum to ~1.
        embargo: Number of candles to drop at each split boundary.

    Returns:
        A :class:`SplitResult` with train, val, and test partitions.
    """
    # Group by ticker, preserving order
    by_ticker: dict[str, list[Window]] = {}
    for w in windows:
        by_ticker.setdefault(w.ticker, []).append(w)

    train_all: list[Window] = []
    val_all: list[Window] = []
    test_all: list[Window] = []

    for ticker in sorted(by_ticker.keys()):
        tw = by_ticker[ticker]
        n = len(tw)

        # Compute split indices
        n_train = int(n * ratios[0])
        n_val = int(n * ratios[1])
        # test gets the remainder

        # How many windows to drop at each boundary?
        # Each window starts at start_idx.  The embargo means we skip
        # windows whose start_idx is within `embargo` candles of the
        # previous partition's last window's end_idx.
        train_windows = tw[:n_train]

        # Embargo after train: skip windows overlapping with last train window
        val_start = n_train
        if train_windows:
            train_end_candle = train_windows[-1].end_idx
            while val_start < n and tw[val_start].start_idx < train_end_candle + embargo:
                val_start += 1

        val_end = val_start + n_val
        val_windows = tw[val_start:val_end]

        # Embargo after val
        test_start = val_end
        if val_windows:
            val_end_candle = val_windows[-1].end_idx
            while test_start < n and tw[test_start].start_idx < val_end_candle + embargo:
                test_start += 1

        test_windows = tw[test_start:]

        train_all.extend(train_windows)
        val_all.extend(val_windows)
        test_all.extend(test_windows)

    return SplitResult(train=train_all, val=val_all, test=test_all)
