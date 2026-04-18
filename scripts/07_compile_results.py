"""07_compile_results.py — Compile final results tables and JSON.

Usage:
    python scripts/07_compile_results.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from price_action.config import load_config
from price_action.utils.logging import get_logger

logger = get_logger(__name__)

CONDITIONS = ["V_P", "V_S", "G_P", "G_S"]


def main() -> None:
    cfg = load_config()
    results_dir = Path(cfg["paths"]["results_dir"])
    metrics_path = results_dir / "metrics.json"

    if not metrics_path.exists():
        logger.error("metrics.json not found. Run 06_evaluate_all.py first.")
        return

    with open(metrics_path) as f:
        metrics = json.load(f)

    # Print comparison table
    print("\n" + "=" * 80)
    print("FINAL RESULTS — Price Action Pattern Recognition")
    print("=" * 80)
    print(f"{'Condition':<12} {'Macro-F1':>18} {'Accuracy':>18} {'Seeds':>6}")
    print("-" * 60)

    for cond in CONDITIONS:
        if cond in metrics:
            m = metrics[cond]
            f1_str = f"{m['macro_f1_mean']:.4f} ± {m['macro_f1_std']:.4f}"
            acc_str = f"{m['accuracy_mean']:.4f} ± {m['accuracy_std']:.4f}"
            print(f"{cond:<12} {f1_str:>18} {acc_str:>18} {m['n_seeds']:>6}")
        else:
            print(f"{cond:<12} {'N/A':>18} {'N/A':>18} {'0':>6}")

    print("=" * 80 + "\n")

    # Save as markdown
    md_path = results_dir / "results_table.md"
    with open(md_path, "w") as f:
        f.write("# Results\n\n")
        f.write("| Condition | Macro-F1 (mean ± std) | Accuracy (mean ± std) | Seeds |\n")
        f.write("|---|---|---|---|\n")
        for cond in CONDITIONS:
            if cond in metrics:
                m = metrics[cond]
                f.write(f"| {cond} | {m['macro_f1_mean']:.4f} ± {m['macro_f1_std']:.4f} | ")
                f.write(f"{m['accuracy_mean']:.4f} ± {m['accuracy_std']:.4f} | {m['n_seeds']} |\n")
    logger.info("Results table saved to %s", md_path)


if __name__ == "__main__":
    main()
