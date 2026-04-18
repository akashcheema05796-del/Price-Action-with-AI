"""Linear-regression trendline fitting on swing points."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Trendline:
    """A fitted trendline through a set of swing points.

    Attributes:
        slope: Normalised slope (price-change-per-index / price-range).
        intercept: Y-intercept of the unnormalised regression.
        r_squared: Coefficient of determination.
        indices: The x-coordinates (bar indices) used for the fit.
        values: The y-coordinates (prices) used for the fit.
        n_touches: Number of points within *touch_tol* of the line.
    """
    slope: float
    intercept: float
    r_squared: float
    indices: np.ndarray
    values: np.ndarray
    n_touches: int


def fit_trendline(
    indices: np.ndarray,
    values: np.ndarray,
    touch_tol: float = 0.01,
) -> Trendline | None:
    """Fit a least-squares line through *(indices, values)*.

    Args:
        indices: 1-D integer array of bar positions.
        values: 1-D float array of prices at those positions.
        touch_tol: A point "touches" the line if its residual is within
            ``touch_tol * price_range``.

    Returns:
        A :class:`Trendline`, or ``None`` if fewer than 2 points are given.
    """
    indices = np.asarray(indices, dtype=np.float64)
    values = np.asarray(values, dtype=np.float64)

    if len(indices) < 2:
        return None

    # Ordinary least squares
    coeffs = np.polyfit(indices, values, 1)
    slope_raw, intercept = coeffs[0], coeffs[1]

    # R²
    predicted = np.polyval(coeffs, indices)
    ss_res = np.sum((values - predicted) ** 2)
    ss_tot = np.sum((values - values.mean()) ** 2)
    # If ss_tot == 0, all values are identical → perfect fit to a constant
    r_squared = 1.0 - ss_res / ss_tot if ss_tot > 0 else 1.0

    # Normalise slope by price range of the *window* (caller should pass
    # the full-window range, but here we normalise by the swing-point range
    # as a fallback).
    price_range = values.max() - values.min()
    if price_range > 0:
        norm_slope = slope_raw / price_range
    else:
        norm_slope = 0.0

    # Count touches
    residuals = np.abs(values - predicted)
    tol = touch_tol * price_range if price_range > 0 else 1e-9
    n_touches = int(np.sum(residuals <= tol))

    return Trendline(
        slope=norm_slope,
        intercept=intercept,
        r_squared=r_squared,
        indices=indices.astype(int),
        values=values,
        n_touches=n_touches,
    )


def fit_upper_lower_trendlines(
    swing_high_idx: np.ndarray,
    swing_high_vals: np.ndarray,
    swing_low_idx: np.ndarray,
    swing_low_vals: np.ndarray,
    touch_tol: float = 0.01,
) -> tuple[Trendline | None, Trendline | None]:
    """Fit upper (resistance) and lower (support) trendlines.

    Args:
        swing_high_idx: Indices of swing highs.
        swing_high_vals: Prices at swing highs.
        swing_low_idx: Indices of swing lows.
        swing_low_vals: Prices at swing lows.
        touch_tol: Touch tolerance (see :func:`fit_trendline`).

    Returns:
        ``(upper_trendline, lower_trendline)`` — either may be ``None``
        if there are fewer than 2 swing points.
    """
    upper = fit_trendline(swing_high_idx, swing_high_vals, touch_tol)
    lower = fit_trendline(swing_low_idx, swing_low_vals, touch_tol)
    return upper, lower
