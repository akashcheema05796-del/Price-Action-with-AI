"""Per-split class balancing (cap the majority class)."""
from __future__ import annotations

import random
from collections import Counter
from typing import Sequence

import numpy as np

from price_action.data.labeler import PatternLabel


def balance_labels(
    labels: Sequence[int],
    neutral_cap_ratio: float = 2.0,
    seed: int = 42,
) -> list[int]:
    """Return indices to keep after capping the NONE class.

    The ``none`` class is capped at ``neutral_cap_ratio`` times the count
    of the next-largest class.  All other classes are kept in full.

    Args:
        labels: Sequence of integer labels (one per window).
        neutral_cap_ratio: Maximum ratio of ``none`` to next-largest class.
        seed: RNG seed for reproducible downsampling.

    Returns:
        Sorted list of indices to keep.
    """
    rng = random.Random(seed)
    labels = list(labels)
    counts = Counter(labels)

    # Find the next-largest class (excluding NONE)
    non_none_counts = {k: v for k, v in counts.items() if k != PatternLabel.NONE}
    if not non_none_counts:
        # All labels are NONE — keep them all
        return list(range(len(labels)))

    max_non_none = max(non_none_counts.values())
    none_cap = int(neutral_cap_ratio * max_non_none)

    # Collect indices by class
    indices_by_class: dict[int, list[int]] = {}
    for i, label in enumerate(labels):
        indices_by_class.setdefault(label, []).append(i)

    keep: list[int] = []
    for cls, idx_list in indices_by_class.items():
        if cls == PatternLabel.NONE and len(idx_list) > none_cap:
            # Downsample NONE class
            sampled = rng.sample(idx_list, none_cap)
            keep.extend(sampled)
        else:
            keep.extend(idx_list)

    return sorted(keep)
