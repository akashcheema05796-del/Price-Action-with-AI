"""Swing high / low detection via prominence-based peak finding."""
from __future__ import annotations

import numpy as np
from scipy.signal import find_peaks


def detect_swings(
    prices: np.ndarray,
    prominence: float = 0.02,
) -> tuple[np.ndarray, np.ndarray]:
    """Detect swing highs and swing lows in a 1-D price series.

    A *swing high* is a local maximum whose prominence exceeds
    ``prominence * (max - min)`` of the series.  Swing lows are detected
    analogously on the negated series.

    Args:
        prices: 1-D array of prices (typically Close or High/Low).
        prominence: Minimum prominence as a fraction of the price range.

    Returns:
        ``(swing_high_indices, swing_low_indices)`` — each a 1-D integer
        array of indices into *prices*.
    """
    prices = np.asarray(prices, dtype=np.float64)
    price_range = prices.max() - prices.min()

    if price_range == 0:
        # Flat series — no swings
        return np.array([], dtype=int), np.array([], dtype=int)

    abs_prominence = prominence * price_range

    # Swing highs
    high_idx, _ = find_peaks(prices, prominence=abs_prominence)

    # Swing lows (peaks of the negated series)
    low_idx, _ = find_peaks(-prices, prominence=abs_prominence)

    return high_idx, low_idx


def detect_swings_ohlc(
    ohlcv: np.ndarray,
    prominence: float = 0.02,
) -> tuple[np.ndarray, np.ndarray]:
    """Detect swing highs from the High column and swing lows from the Low.

    Args:
        ohlcv: ``(N, 5)`` array with columns ``[O, H, L, C, V]``.
        prominence: Minimum prominence fraction.

    Returns:
        ``(swing_high_indices, swing_low_indices)``.
    """
    highs = ohlcv[:, 1]   # High column
    lows = ohlcv[:, 2]    # Low column

    high_idx, _ = detect_swings(highs, prominence)
    _, low_idx = detect_swings(lows, prominence)

    return high_idx, low_idx
