"""Generate 224×224 RGB candlestick chart images using mplfinance."""
from __future__ import annotations

import hashlib
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend

import matplotlib.pyplot as plt
import mplfinance as mpf
import numpy as np
import pandas as pd


def _window_hash(ohlcv: np.ndarray) -> str:
    """Compute a stable hash of a window's OHLCV data for cache keying."""
    return hashlib.sha256(ohlcv.tobytes()).hexdigest()[:16]


def render_chart(
    ohlcv: np.ndarray,
    dates: np.ndarray | None = None,
    size: int = 224,
    style: str = "yahoo",
    save_path: str | Path | None = None,
) -> np.ndarray:
    """Render a candlestick chart as a ``(3, size, size)`` uint8 array.

    Args:
        ohlcv: ``(N, 5)`` array ``[Open, High, Low, Close, Volume]``.
        dates: Optional datetime array for the x-axis; if *None*, a
            synthetic daily date range is used.
        size: Output image size in pixels (square).
        style: mplfinance style name.
        save_path: If given, also save the chart as a PNG file.

    Returns:
        ``(3, size, size)`` numpy array (channels-first, uint8).
    """
    ohlcv = np.asarray(ohlcv, dtype=np.float64)
    n = ohlcv.shape[0]

    if dates is None:
        dates = pd.bdate_range(start="2020-01-01", periods=n, freq="B")
    else:
        dates = pd.to_datetime(dates)

    df = pd.DataFrame(
        ohlcv[:, :4],
        columns=["Open", "High", "Low", "Close"],
        index=dates[:n],
    )
    df["Volume"] = ohlcv[:, 4]

    # Compute figure size in inches to produce the desired pixel size
    dpi = 100
    fig_inches = size / dpi

    fig, axes = mpf.plot(
        df,
        type="candle",
        style=style,
        volume=False,
        figsize=(fig_inches, fig_inches),
        returnfig=True,
        tight_layout=True,
        axisoff=True,
    )

    fig.canvas.draw()
    buf = fig.canvas.buffer_rgba()
    img = np.asarray(buf)[:, :, :3]  # Drop alpha channel
    plt.close(fig)

    # Resize to exact target (mplfinance can produce slightly different sizes)
    from PIL import Image
    pil_img = Image.fromarray(img).resize((size, size), Image.LANCZOS)
    img = np.array(pil_img)

    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        pil_img.save(save_path)

    # Channels-first for PyTorch
    return img.transpose(2, 0, 1)


def render_charts_cached(
    windows_data: list[np.ndarray],
    windows_dates: list[np.ndarray | None],
    cache_dir: str | Path,
    size: int = 224,
    style: str = "yahoo",
) -> list[Path]:
    """Render charts for many windows, using disk cache.

    Args:
        windows_data: List of ``(N, 5)`` OHLCV arrays.
        windows_dates: Parallel list of date arrays (or None).
        cache_dir: Directory for cached PNG files.
        size: Image size.
        style: mplfinance style.

    Returns:
        List of Paths to the rendered PNG files.
    """
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []

    for ohlcv, dates in zip(windows_data, windows_dates):
        h = _window_hash(ohlcv)
        png_path = cache_dir / f"{h}.png"
        if not png_path.exists():
            render_chart(ohlcv, dates, size=size, style=style, save_path=png_path)
        paths.append(png_path)

    return paths
