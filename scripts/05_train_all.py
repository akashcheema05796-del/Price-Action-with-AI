"""05_train_all.py — Orchestrate all 4 conditions × 3 seeds = 12 runs.

Idempotent: skips runs whose checkpoint already exists.

Usage:
    python scripts/05_train_all.py
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from price_action.config import load_config
from price_action.utils.logging import get_logger

logger = get_logger(__name__)

CONDITIONS = ["V_P", "V_S", "G_P", "G_S"]


def main() -> None:
    cfg = load_config()
    seeds = cfg["data"]["seeds"]
    checkpoint_base = Path(cfg["paths"]["checkpoint_dir"])

    script_path = Path(__file__).parent / "04_train_condition.py"

    total = len(CONDITIONS) * len(seeds)
    completed = 0

    for condition in CONDITIONS:
        for seed in seeds:
            run_name = f"{condition}_seed{seed}"
            ckpt_path = checkpoint_base / run_name / "best_model.pt"

            if ckpt_path.exists():
                logger.info("SKIP %s — checkpoint exists", run_name)
                completed += 1
                continue

            logger.info("STARTING %s (%d/%d)", run_name, completed + 1, total)
            cmd = [
                sys.executable, str(script_path),
                "--condition", condition,
                "--seed", str(seed),
            ]

            result = subprocess.run(cmd, capture_output=False)
            if result.returncode != 0:
                logger.error("FAILED %s (exit code %d)", run_name, result.returncode)
            else:
                completed += 1
                logger.info("COMPLETED %s (%d/%d)", run_name, completed, total)

    logger.info("All done: %d/%d runs completed", completed, total)


if __name__ == "__main__":
    main()
