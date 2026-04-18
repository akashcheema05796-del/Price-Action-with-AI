"""PyTorch Dataset and DataLoader factories for both encodings."""
from __future__ import annotations

from pathlib import Path
from typing import Literal

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image

from price_action.encoding.gaf import encode_gaf
from price_action.utils.seed import worker_init_fn


class VisualDataset(Dataset):
    """Dataset that loads pre-rendered candlestick chart PNGs.

    Args:
        image_paths: List of paths to 224×224 RGB PNGs.
        labels: Parallel list of integer labels.
        transform: Optional torchvision transform to apply.
    """

    def __init__(
        self,
        image_paths: list[Path | str],
        labels: list[int],
        transform=None,
    ) -> None:
        assert len(image_paths) == len(labels)
        self.image_paths = [Path(p) for p in image_paths]
        self.labels = labels
        self.transform = transform

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        img = Image.open(self.image_paths[idx]).convert("RGB")
        img_np = np.array(img, dtype=np.float32) / 255.0  # [0, 1]

        if self.transform is not None:
            img_tensor = self.transform(img_np)
        else:
            # Channels-first
            img_tensor = torch.from_numpy(img_np.transpose(2, 0, 1))

        return img_tensor, self.labels[idx]


class GAFDataset(Dataset):
    """Dataset that encodes OHLCV windows as GAF tensors on-the-fly.

    For large datasets, prefer pre-computing GAFs and loading from disk.
    This class supports both on-the-fly encoding and pre-computed loading.

    Args:
        windows_data: List of ``(W, 5)`` OHLCV arrays.
        labels: Parallel list of integer labels.
        channels: Number of GAF channels (default 4).
        precomputed_dir: If given, load cached ``.npy`` files instead of
            computing GAFs on the fly.
    """

    def __init__(
        self,
        windows_data: list[np.ndarray],
        labels: list[int],
        channels: int = 4,
        precomputed_dir: Path | str | None = None,
    ) -> None:
        assert len(windows_data) == len(labels)
        self.windows_data = windows_data
        self.labels = labels
        self.channels = channels
        self.precomputed_dir = Path(precomputed_dir) if precomputed_dir else None

    def __len__(self) -> int:
        return len(self.windows_data)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        if self.precomputed_dir is not None:
            npy_path = self.precomputed_dir / f"{idx}.npy"
            gaf = np.load(npy_path)
        else:
            gaf = encode_gaf(self.windows_data[idx], channels=self.channels)

        gaf_tensor = torch.from_numpy(gaf.astype(np.float32))
        return gaf_tensor, self.labels[idx]


def build_dataloader(
    dataset: Dataset,
    batch_size: int = 32,
    shuffle: bool = True,
    num_workers: int = 0,
    seed: int = 42,
) -> DataLoader:
    """Build a DataLoader with deterministic worker seeding.

    Args:
        dataset: A PyTorch Dataset.
        batch_size: Batch size.
        shuffle: Whether to shuffle.
        num_workers: Number of data-loading workers.
        seed: Seed for the generator (used when shuffle=True).

    Returns:
        A :class:`DataLoader`.
    """
    generator = torch.Generator()
    generator.manual_seed(seed)

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        worker_init_fn=worker_init_fn,
        generator=generator,
        drop_last=False,
    )
