"""01_fetch_data.py — Download and cache OHLCV data for all tickers.

Usage:
    python scripts/01_fetch_data.py
"""
from __future__ import annotations

import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from price_action.config import load_config
from price_action.data.fetcher import fetch_all
from price_action.utils.seed import set_seeds
from price_action.utils.logging import get_logger

logger = get_logger(__name__)


def main() -> None:
    set_seeds(42)
    cfg = load_config()

    tickers = cfg["data"]["tickers"]
    period = cfg["data"]["period"]
    data_dir = Path(cfg["paths"]["data_dir"]) / "raw"

    logger.info("Fetching %d tickers (period=%s) → %s", len(tickers), period, data_dir)
    results = fetch_all(tickers, period=period, data_dir=str(data_dir))

    logger.info("Successfully fetched %d / %d tickers", len(results), len(tickers))
    for ticker, df in sorted(results.items()):
        logger.info("  %s: %d rows, %s → %s", ticker, len(df),
                     df.index[0].date(), df.index[-1].date())


if __name__ == "__main__":
    main()
