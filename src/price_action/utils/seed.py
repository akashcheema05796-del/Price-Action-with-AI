"""Global seed setter for full reproducibility."""
from __future__ import annotations

import os
import random

import numpy as np
import torch


def set_seeds(seed: int = 42) -> None:
    """Set RNG seeds for Python, NumPy, and PyTorch globally.

    Also configures cuDNN for deterministic behaviour at the cost of
    some speed.  Call this at the very top of every script.

    Args:
        seed: Integer seed value.
    """
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def worker_init_fn(worker_id: int) -> None:
    """Seed each DataLoader worker deterministically.

    Pass this as ``worker_init_fn`` to :class:`torch.utils.data.DataLoader`
    so that multi-process data loading is reproducible.

    Args:
        worker_id: Worker index provided by the DataLoader.
    """
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)
