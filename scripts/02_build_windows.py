"""02_build_windows.py — Extract windows, label, split, balance, and save as Parquet.

Usage:
    python scripts/02_build_windows.py
"""
from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from price_action.config import load_config
from price_action.data.fetcher import fetch_all
from price_action.data.windowing import extract_windows_multi
from price_action.data.labeler import label_window, LABEL_NAMES, PatternLabel
from price_action.data.splitter import temporal_split
from price_action.data.balancer import balance_labels
from price_action.utils.seed import set_seeds
from price_action.utils.logging import get_logger

logger = get_logger(__name__)


def main() -> None:
    set_seeds(42)
    cfg = load_config()

    data_dir = Path(cfg["paths"]["data_dir"])
    raw_dir = data_dir / "raw"
    windows_dir = data_dir / "windows"
    windows_dir.mkdir(parents=True, exist_ok=True)

    # Load cached data
    tickers = cfg["data"]["tickers"]
    period = cfg["data"]["period"]
    dataframes = fetch_all(tickers, period=period, data_dir=str(raw_dir))

    # Extract windows
    window_size = cfg["data"]["window_size"]
    stride = cfg["data"]["stride"]
    windows = extract_windows_multi(dataframes, window_size=window_size, stride=stride)
    logger.info("Extracted %d windows (size=%d, stride=%d)", len(windows), window_size, stride)

    # Label windows
    lab_cfg = cfg["labeling"]
    labels = []
    metas = []
    for w in windows:
        label, meta = label_window(
            w.data,
            swing_prominence=lab_cfg["swing_prominence"],
            min_touches=lab_cfg["min_touches_per_trendline"],
            flat_slope_epsilon=lab_cfg["flat_slope_epsilon"],
            min_r_squared=lab_cfg["min_r_squared"],
        )
        labels.append(int(label))
        metas.append(meta)

    # Report class distribution
    counts = Counter(labels)
    logger.info("Class distribution (pre-split):")
    for cls_idx, name in enumerate(LABEL_NAMES):
        logger.info("  %s: %d", name, counts.get(cls_idx, 0))

    # Temporal split
    split_ratios = tuple(cfg["data"]["split"])
    embargo = cfg["data"]["embargo"]
    split = temporal_split(windows, ratios=split_ratios, embargo=embargo)

    # Build DataFrames for each split
    for split_name, split_windows in [("train", split.train), ("val", split.val), ("test", split.test)]:
        if not split_windows:
            logger.warning("Split '%s' is empty!", split_name)
            continue

        # Get labels for this split
        split_indices = [windows.index(w) for w in split_windows]
        split_labels = [labels[i] for i in split_indices]

        # Balance (only training set)
        if split_name == "train":
            keep_idx = balance_labels(
                split_labels,
                neutral_cap_ratio=cfg["data"]["neutral_cap_ratio"],
                seed=42,
            )
            split_windows = [split_windows[i] for i in keep_idx]
            split_labels = [split_labels[i] for i in keep_idx]

        # Build DataFrame
        records = []
        for w, label in zip(split_windows, split_labels):
            records.append({
                "ticker": w.ticker,
                "start_idx": w.start_idx,
                "end_idx": w.end_idx,
                "label": label,
                "label_name": LABEL_NAMES[label],
            })
            # Also save the raw window data
        df = pd.DataFrame(records)

        # Save parquet
        parquet_path = windows_dir / f"{split_name}.parquet"
        df.to_parquet(parquet_path, index=False)

        # Save raw window data as numpy
        np_dir = windows_dir / f"{split_name}_data"
        np_dir.mkdir(parents=True, exist_ok=True)
        for idx, w in enumerate(split_windows):
            np.save(np_dir / f"{idx}.npy", w.data)

        split_counts = Counter(split_labels)
        logger.info("Split '%s': %d windows", split_name, len(split_windows))
        for cls_idx, name in enumerate(LABEL_NAMES):
            logger.info("  %s: %d", name, split_counts.get(cls_idx, 0))


if __name__ == "__main__":
    main()
