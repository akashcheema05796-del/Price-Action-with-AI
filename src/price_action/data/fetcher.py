"""Fetch OHLCV data via yfinance and cache to CSV."""
from __future__ import annotations

from pathlib import Path
from typing import Sequence

import pandas as pd
import yfinance as yf

from price_action.utils.logging import get_logger

logger = get_logger(__name__)


def fetch_ticker(
    ticker: str,
    period: str = "5y",
    data_dir: str | Path = "data/raw",
) -> pd.DataFrame:
    """Download daily OHLCV for *ticker* and cache as CSV.

    If the CSV already exists and is non-empty the download is skipped
    (idempotent).

    Args:
        ticker: Yahoo Finance ticker symbol (e.g. ``"AAPL"``).
        period: Look-back period string accepted by yfinance.
        data_dir: Directory to store ``{ticker}.csv``.

    Returns:
        DataFrame with columns ``[Open, High, Low, Close, Volume]`` and a
        ``DatetimeIndex`` named ``Date``.

    Raises:
        ValueError: If the download returns no data.
    """
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    csv_path = data_dir / f"{ticker}.csv"

    if csv_path.exists() and csv_path.stat().st_size > 0:
        logger.info("Cache hit for %s → %s", ticker, csv_path)
        df = pd.read_csv(csv_path, index_col="Date", parse_dates=True)
        return df

    logger.info("Downloading %s (period=%s) …", ticker, period)
    df = yf.download(ticker, period=period, auto_adjust=True, progress=False)

    if df.empty:
        raise ValueError(f"yfinance returned no data for {ticker}")

    # Flatten multi-level columns if present (yfinance sometimes returns them)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    # Keep only OHLCV
    df = df[["Open", "High", "Low", "Close", "Volume"]].copy()
    df.index.name = "Date"

    # Drop rows with any NaN in OHLCV
    df.dropna(subset=["Open", "High", "Low", "Close", "Volume"], inplace=True)

    # Verify monotonic dates
    assert df.index.is_monotonic_increasing, f"{ticker}: dates are not sorted"

    df.to_csv(csv_path)
    logger.info("Saved %s → %s (%d rows)", ticker, csv_path, len(df))
    return df


def fetch_all(
    tickers: Sequence[str],
    period: str = "5y",
    data_dir: str | Path = "data/raw",
) -> dict[str, pd.DataFrame]:
    """Download and cache OHLCV for every ticker in *tickers*.

    Args:
        tickers: Iterable of ticker symbols.
        period: Look-back period.
        data_dir: Cache directory.

    Returns:
        ``{ticker: DataFrame}`` mapping.
    """
    results: dict[str, pd.DataFrame] = {}
    for t in tickers:
        try:
            results[t] = fetch_ticker(t, period=period, data_dir=data_dir)
        except Exception as exc:
            logger.error("Failed to fetch %s: %s", t, exc)
    return results
