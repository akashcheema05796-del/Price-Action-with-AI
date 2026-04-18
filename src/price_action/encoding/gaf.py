"""4-channel Gramian Angular Field (GAF) encoder for OHLC data.

Each OHLC column is independently normalised to [-1, 1] *within the window*,
then encoded as a Gramian Angular Summation Field (GASF).  The output is a
(4, W, W) tensor where W = window_size.
"""
from __future__ import annotations

import numpy as np


def _normalize_to_neg1_pos1(x: np.ndarray) -> np.ndarray:
    """Min-max normalise a 1-D array to the range [-1, 1].

    If the array is constant (max == min), returns all zeros.
    """
    x = np.asarray(x, dtype=np.float64)
    x_min, x_max = x.min(), x.max()
    if x_max - x_min < 1e-12:
        return np.zeros_like(x)
    return 2.0 * (x - x_min) / (x_max - x_min) - 1.0


def _gasf(x_norm: np.ndarray) -> np.ndarray:
    """Compute the Gramian Angular Summation Field.

    Given normalised values in [-1, 1]:
      φ_i = arccos(x_i)
      GASF[i, j] = cos(φ_i + φ_j)

    This is equivalent to the outer product formula:
      GASF = X·X^T - sqrt(1-X^2)·sqrt(1-X^2)^T

    Args:
        x_norm: 1-D array in [-1, 1].

    Returns:
        ``(N, N)`` GASF matrix.
    """
    # Clip to handle floating-point overshoot
    x_norm = np.clip(x_norm, -1.0, 1.0)
    phi = np.arccos(x_norm)
    gasf = np.cos(np.add.outer(phi, phi))
    return gasf


def encode_gaf(
    ohlcv: np.ndarray,
    channels: int = 4,
) -> np.ndarray:
    """Encode an OHLCV window as a multi-channel GASF tensor.

    Each of the first *channels* columns (O, H, L, C) is independently
    normalised to [-1, 1] within the window and then transformed into a
    GASF.  Volume is excluded by default.

    **Invariant:** Two windows with identical shape but different absolute
    price levels produce identical GAF tensors (per-window normalisation).

    Args:
        ohlcv: ``(window_size, >=4)`` array ``[O, H, L, C, ...]``.
        channels: Number of OHLC columns to encode (default 4).

    Returns:
        ``(channels, window_size, window_size)`` float64 array.
    """
    ohlcv = np.asarray(ohlcv, dtype=np.float64)
    assert ohlcv.ndim == 2 and ohlcv.shape[1] >= channels, (
        f"Expected (N, >={channels}) array, got {ohlcv.shape}"
    )
    W = ohlcv.shape[0]
    result = np.empty((channels, W, W), dtype=np.float64)

    for ch in range(channels):
        col = ohlcv[:, ch]
        col_norm = _normalize_to_neg1_pos1(col)
        result[ch] = _gasf(col_norm)

    return result


def encode_gaf_batch(
    windows_data: list[np.ndarray],
    channels: int = 4,
) -> np.ndarray:
    """Encode a batch of windows as GAF tensors.

    Args:
        windows_data: List of ``(W, >=4)`` OHLCV arrays.
        channels: Number of channels to encode.

    Returns:
        ``(batch, channels, W, W)`` float64 array.
    """
    tensors = [encode_gaf(w, channels) for w in windows_data]
    return np.stack(tensors, axis=0)
