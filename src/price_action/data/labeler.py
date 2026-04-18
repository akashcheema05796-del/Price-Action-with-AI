"""Rule-based pattern labeler: swing detection → trendline fitting → geometric classification."""
from __future__ import annotations

from enum import IntEnum
from typing import Any

import numpy as np

from price_action.data.swing import detect_swings_ohlc
from price_action.data.trendline import fit_upper_lower_trendlines, Trendline


class PatternLabel(IntEnum):
    """Mutually exclusive pattern classes."""
    ASCENDING_TRIANGLE = 0
    DESCENDING_TRIANGLE = 1
    SYMMETRIC_TRIANGLE = 2
    HORIZONTAL_RANGE = 3
    NONE = 4


LABEL_NAMES: list[str] = [
    "ascending_triangle",
    "descending_triangle",
    "symmetric_triangle",
    "horizontal_range",
    "none",
]


def _is_flat(slope: float, epsilon: float) -> bool:
    """Return True if the absolute normalised slope is below *epsilon*."""
    return abs(slope) < epsilon


def _is_rising(slope: float, epsilon: float) -> bool:
    """Return True if the slope is positive and not flat."""
    return slope >= epsilon


def _is_falling(slope: float, epsilon: float) -> bool:
    """Return True if the slope is negative and not flat."""
    return slope <= -epsilon


def label_window(
    ohlcv: np.ndarray,
    swing_prominence: float = 0.02,
    min_touches: int = 3,
    flat_slope_epsilon: float = 0.001,
    min_r_squared: float = 0.7,
    touch_tol: float = 0.015,
) -> tuple[PatternLabel, dict[str, Any]]:
    """Classify a single OHLCV window into one of the five pattern classes.

    The labeling pipeline is:
      1. Detect swing highs (from High column) and swing lows (from Low column).
      2. Fit upper trendline through swing highs, lower through swing lows.
      3. Apply geometric rules to the two trendlines.

    Args:
        ohlcv: ``(window_size, 5)`` array ``[O, H, L, C, V]``.
        swing_prominence: Prominence fraction for swing detection.
        min_touches: Minimum touches each trendline must have.
        flat_slope_epsilon: Threshold for "flat" normalised slope.
        min_r_squared: Minimum R² for each trendline to be valid.
        touch_tol: Touch tolerance for trendline fitting.

    Returns:
        ``(label, metadata)`` where *metadata* contains the fitted
        trendlines and swing points for debugging / visualisation.
    """
    ohlcv = np.asarray(ohlcv, dtype=np.float64)
    assert ohlcv.ndim == 2 and ohlcv.shape[1] >= 4, (
        f"Expected (N, >=4) array, got {ohlcv.shape}"
    )

    meta: dict[str, Any] = {}

    # 1. Swing detection
    swing_high_idx, swing_low_idx = detect_swings_ohlc(ohlcv, prominence=swing_prominence)
    meta["swing_high_idx"] = swing_high_idx
    meta["swing_low_idx"] = swing_low_idx

    # Need at least 2 swing highs and 2 swing lows to fit trendlines
    if len(swing_high_idx) < 2 or len(swing_low_idx) < 2:
        meta["reason"] = "insufficient_swings"
        return PatternLabel.NONE, meta

    swing_high_vals = ohlcv[swing_high_idx, 1]  # High column
    swing_low_vals = ohlcv[swing_low_idx, 2]    # Low column

    # 2. Fit trendlines
    upper, lower = fit_upper_lower_trendlines(
        swing_high_idx, swing_high_vals,
        swing_low_idx, swing_low_vals,
        touch_tol=touch_tol,
    )
    meta["upper_trendline"] = upper
    meta["lower_trendline"] = lower

    if upper is None or lower is None:
        meta["reason"] = "trendline_fit_failed"
        return PatternLabel.NONE, meta

    # 3. Quality gates
    if upper.r_squared < min_r_squared or lower.r_squared < min_r_squared:
        meta["reason"] = f"low_r_squared (upper={upper.r_squared:.3f}, lower={lower.r_squared:.3f})"
        return PatternLabel.NONE, meta

    if upper.n_touches < min_touches or lower.n_touches < min_touches:
        meta["reason"] = f"insufficient_touches (upper={upper.n_touches}, lower={lower.n_touches})"
        return PatternLabel.NONE, meta

    # 4. Geometric classification
    upper_flat = _is_flat(upper.slope, flat_slope_epsilon)
    lower_flat = _is_flat(lower.slope, flat_slope_epsilon)
    upper_falling = _is_falling(upper.slope, flat_slope_epsilon)
    lower_rising = _is_rising(lower.slope, flat_slope_epsilon)

    # Ascending triangle: flat upper + rising lower
    if upper_flat and lower_rising:
        meta["reason"] = "ascending_triangle"
        return PatternLabel.ASCENDING_TRIANGLE, meta

    # Descending triangle: falling upper + flat lower
    if upper_falling and lower_flat:
        meta["reason"] = "descending_triangle"
        return PatternLabel.DESCENDING_TRIANGLE, meta

    # Symmetric triangle: falling upper + rising lower (converging)
    if upper_falling and lower_rising:
        meta["reason"] = "symmetric_triangle"
        return PatternLabel.SYMMETRIC_TRIANGLE, meta

    # Horizontal range: both flat
    if upper_flat and lower_flat:
        meta["reason"] = "horizontal_range"
        return PatternLabel.HORIZONTAL_RANGE, meta

    meta["reason"] = "no_pattern_match"
    return PatternLabel.NONE, meta


def label_windows(
    windows_data: list[np.ndarray],
    **kwargs: Any,
) -> tuple[list[PatternLabel], list[dict[str, Any]]]:
    """Label a batch of windows.

    Args:
        windows_data: List of ``(window_size, 5)`` OHLCV arrays.
        **kwargs: Passed through to :func:`label_window`.

    Returns:
        ``(labels, metadatas)`` — parallel lists.
    """
    labels = []
    metas = []
    for ohlcv in windows_data:
        label, meta = label_window(ohlcv, **kwargs)
        labels.append(label)
        metas.append(meta)
    return labels, metas
