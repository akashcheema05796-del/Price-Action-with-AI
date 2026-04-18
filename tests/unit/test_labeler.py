"""Unit tests for the labeler — the most important tests in the project.

Strategy: We construct OHLCV arrays where the High column oscillates with
peaks at a constant value (flat resistance) and the Low column oscillates
with troughs following a specific trendline. This produces clear swing
points that the swing detector reliably finds, and trendlines with the
correct slopes and R² values.
"""
from __future__ import annotations

import numpy as np
import pytest

from price_action.data.labeler import label_window, PatternLabel


LABELER_KWARGS = dict(
    swing_prominence=0.005,
    min_touches=2,
    flat_slope_epsilon=0.003,
    min_r_squared=0.5,
    touch_tol=0.05,
)


def _build_pattern(n, upper_line, lower_line, n_cycles=5, seed=1):
    """Build synthetic OHLCV that produces a specific trendline pattern.

    The key insight: we use |sin| in the offset so that High peaks and
    Low troughs align with the target trendlines regardless of where
    the swing detector finds them.

    At swing-high indices (osc near +1): High ≈ upper_line + const
    At swing-low indices (osc near -1): Low ≈ lower_line - const
    """
    t = np.arange(n, dtype=np.float64)
    upper = upper_line(t)
    lower = lower_line(t)

    osc = np.sin(2 * np.pi * n_cycles * t / n)
    mid = (upper + lower) / 2
    amp = (upper - lower) / 2
    close = mid + amp * osc

    # High/Low follow close but expand at extremes
    # |osc| peaks at both swing highs and lows, so the offset adds
    # a predictable amount at peak detection points
    K = 1.0
    high = close + np.abs(osc) * K + 0.3
    low = close - np.abs(osc) * K - 0.3

    rng = np.random.RandomState(seed)
    open_ = close + rng.randn(n) * 0.02
    volume = np.ones(n) * 1000

    return np.column_stack([open_, high, low, close, volume])


def _make_ascending_triangle(n=60):
    """Flat top, rising bottom."""
    return _build_pattern(
        n,
        upper_line=lambda t: np.full_like(t, 100.0),
        lower_line=lambda t: 88.0 + 10.0 * t / len(t),
        seed=1,
    )


def _make_descending_triangle(n=60):
    """Declining top, flat bottom."""
    return _build_pattern(
        n,
        upper_line=lambda t: 112.0 - 10.0 * t / len(t),
        lower_line=lambda t: np.full_like(t, 100.0),
        seed=2,
    )


def _make_symmetric_triangle(n=60):
    """Declining top + rising bottom (converging)."""
    return _build_pattern(
        n,
        upper_line=lambda t: 112.0 - 10.0 * t / len(t),
        lower_line=lambda t: 88.0 + 10.0 * t / len(t),
        seed=3,
    )


def _make_horizontal_range(n=60):
    """Flat top + flat bottom."""
    return _build_pattern(
        n,
        upper_line=lambda t: np.full_like(t, 105.0),
        lower_line=lambda t: np.full_like(t, 95.0),
        seed=4,
    )


def _make_noise(n=60):
    """Random walk — no clear pattern."""
    rng = np.random.RandomState(99)
    close = 100 + np.cumsum(rng.randn(n) * 2)
    high = close + rng.rand(n) * 2
    low = close - rng.rand(n) * 2
    open_ = close + rng.randn(n) * 0.5
    volume = rng.randint(1000, 10000, n).astype(float)
    return np.column_stack([open_, high, low, close, volume])


class TestLabeler:
    # --- Core pattern tests ---
    def test_ascending_triangle(self):
        label, meta = label_window(_make_ascending_triangle(), **LABELER_KWARGS)
        assert label == PatternLabel.ASCENDING_TRIANGLE, _diag(label, meta)

    def test_descending_triangle(self):
        label, meta = label_window(_make_descending_triangle(), **LABELER_KWARGS)
        assert label == PatternLabel.DESCENDING_TRIANGLE, _diag(label, meta)

    def test_symmetric_triangle(self):
        label, meta = label_window(_make_symmetric_triangle(), **LABELER_KWARGS)
        assert label == PatternLabel.SYMMETRIC_TRIANGLE, _diag(label, meta)

    def test_horizontal_range(self):
        label, meta = label_window(_make_horizontal_range(), **LABELER_KWARGS)
        assert label == PatternLabel.HORIZONTAL_RANGE, _diag(label, meta)

    def test_noise_is_none(self):
        label, _ = label_window(_make_noise(), **LABELER_KWARGS)
        assert label == PatternLabel.NONE

    # --- Invariance tests ---
    def test_deterministic(self):
        ohlcv = _make_ascending_triangle()
        l1, _ = label_window(ohlcv, **LABELER_KWARGS)
        l2, _ = label_window(ohlcv, **LABELER_KWARGS)
        assert l1 == l2

    def test_shift_invariance(self):
        ohlcv = _make_ascending_triangle()
        ohlcv[:, :4] += 500.0
        label, meta = label_window(ohlcv, **LABELER_KWARGS)
        assert label == PatternLabel.ASCENDING_TRIANGLE, _diag(label, meta)

    def test_scale_invariance(self):
        ohlcv = _make_ascending_triangle()
        ohlcv[:, :4] *= 10.0
        label, meta = label_window(ohlcv, **LABELER_KWARGS)
        assert label == PatternLabel.ASCENDING_TRIANGLE, _diag(label, meta)

    # --- Variant tests (different parameters) ---
    def test_ascending_v2(self):
        ohlcv = _build_pattern(60,
            lambda t: np.full_like(t, 120.0),
            lambda t: 100.0 + 15.0 * t / len(t),
            n_cycles=5, seed=10)
        label, meta = label_window(ohlcv, **LABELER_KWARGS)
        assert label == PatternLabel.ASCENDING_TRIANGLE, _diag(label, meta)

    def test_descending_v2(self):
        ohlcv = _build_pattern(60,
            lambda t: 220.0 - 15.0 * t / len(t),
            lambda t: np.full_like(t, 200.0),
            n_cycles=5, seed=11)
        label, meta = label_window(ohlcv, **LABELER_KWARGS)
        assert label == PatternLabel.DESCENDING_TRIANGLE, _diag(label, meta)

    def test_symmetric_v2(self):
        ohlcv = _build_pattern(60,
            lambda t: 55.0 - 5.0 * t / len(t),
            lambda t: 45.0 + 5.0 * t / len(t),
            n_cycles=6, seed=12)
        label, meta = label_window(ohlcv, **LABELER_KWARGS)
        assert label == PatternLabel.SYMMETRIC_TRIANGLE, _diag(label, meta)

    def test_range_v2(self):
        ohlcv = _build_pattern(60,
            lambda t: np.full_like(t, 200.0),
            lambda t: np.full_like(t, 180.0),
            n_cycles=4, seed=13)
        label, meta = label_window(ohlcv, **LABELER_KWARGS)
        assert label == PatternLabel.HORIZONTAL_RANGE, _diag(label, meta)


def _diag(label, meta):
    parts = [f"Got {label.name}: {meta.get('reason')}"]
    parts.append(f"SH={len(meta.get('swing_high_idx', []))}")
    parts.append(f"SL={len(meta.get('swing_low_idx', []))}")
    u = meta.get("upper_trendline")
    l = meta.get("lower_trendline")
    if u: parts.append(f"U(s={u.slope:.6f},r2={u.r_squared:.3f},t={u.n_touches})")
    if l: parts.append(f"L(s={l.slope:.6f},r2={l.r_squared:.3f},t={l.n_touches})")
    return "; ".join(parts)
