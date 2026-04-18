"""Load and merge YAML configuration files."""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml


_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_CONFIGS_DIR = _PROJECT_ROOT / "configs"


def _deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge *override* into a copy of *base*.

    Scalar values in *override* replace those in *base*; dicts are merged
    recursively; all other types are replaced wholesale.
    """
    merged = copy.deepcopy(base)
    for key, value in override.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(value, dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def load_config(condition: str | None = None) -> dict[str, Any]:
    """Load the default config, optionally merging a condition overlay.

    Args:
        condition: One of ``"V_P"``, ``"V_S"``, ``"G_P"``, ``"G_S"``, or
            ``None`` for the base config only.

    Returns:
        Fully merged configuration dictionary.
    """
    default_path = _CONFIGS_DIR / "default.yaml"
    with open(default_path, "r") as f:
        cfg = yaml.safe_load(f)

    if condition is not None:
        cond_path = _CONFIGS_DIR / "conditions" / f"{condition}.yaml"
        if not cond_path.exists():
            raise FileNotFoundError(f"Condition config not found: {cond_path}")
        with open(cond_path, "r") as f:
            override = yaml.safe_load(f)
        cfg = _deep_merge(cfg, override)

    # Inject convenience paths
    cfg.setdefault("paths", {})
    cfg["paths"]["project_root"] = str(_PROJECT_ROOT)
    cfg["paths"]["data_dir"] = str(_PROJECT_ROOT / "data")
    cfg["paths"]["checkpoint_dir"] = str(_PROJECT_ROOT / "checkpoints")
    cfg["paths"]["results_dir"] = str(_PROJECT_ROOT / "results")

    return cfg
