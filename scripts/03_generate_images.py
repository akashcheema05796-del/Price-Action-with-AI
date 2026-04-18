"""03_generate_images.py — Generate visual chart PNGs and cached GAF arrays.

Usage:
    python scripts/03_generate_images.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from price_action.config import load_config
from price_action.encoding.visual import render_chart
from price_action.encoding.gaf import encode_gaf
from price_action.utils.seed import set_seeds
from price_action.utils.logging import get_logger

logger = get_logger(__name__)


def main() -> None:
    set_seeds(42)
    cfg = load_config()

    data_dir = Path(cfg["paths"]["data_dir"])
    windows_dir = data_dir / "windows"
    visual_dir = data_dir / "visual"
    gaf_dir = data_dir / "gaf"
    visual_dir.mkdir(parents=True, exist_ok=True)
    gaf_dir.mkdir(parents=True, exist_ok=True)

    visual_size = cfg["images"]["visual"]["size"]
    visual_style = cfg["images"]["visual"]["mpf_style"]
    gaf_channels = cfg["images"]["gaf"]["channels"]

    for split_name in ["train", "val", "test"]:
        split_visual_dir = visual_dir / split_name
        split_gaf_dir = gaf_dir / split_name
        split_visual_dir.mkdir(parents=True, exist_ok=True)
        split_gaf_dir.mkdir(parents=True, exist_ok=True)

        # Load window data
        np_dir = windows_dir / f"{split_name}_data"
        if not np_dir.exists():
            logger.warning("No data for split '%s', skipping", split_name)
            continue

        npy_files = sorted(np_dir.glob("*.npy"), key=lambda p: int(p.stem))
        logger.info("Generating images for split '%s': %d windows", split_name, len(npy_files))

        for npy_path in tqdm(npy_files, desc=f"{split_name}"):
            idx = npy_path.stem
            ohlcv = np.load(npy_path)

            # Visual chart
            visual_path = split_visual_dir / f"{idx}.png"
            if not visual_path.exists():
                render_chart(
                    ohlcv, size=visual_size, style=visual_style,
                    save_path=visual_path,
                )

            # GAF
            gaf_path = split_gaf_dir / f"{idx}.npy"
            if not gaf_path.exists():
                gaf = encode_gaf(ohlcv, channels=gaf_channels)
                np.save(gaf_path, gaf)

    logger.info("Image generation complete.")


if __name__ == "__main__":
    main()
