"""04_train_condition.py — Train a single (condition, seed) pair.

Usage:
    python scripts/04_train_condition.py --condition V_P --seed 42
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from price_action.config import load_config
from price_action.encoding.dataset import (
    VisualDataset, GAFDataset, build_dataloader,
)
from price_action.models.resnet_visual import build_resnet_visual
from price_action.models.resnet_gaf import build_resnet_gaf
from price_action.models.custom_cnn_visual import build_custom_cnn_visual
from price_action.models.custom_cnn_gaf import build_custom_cnn_gaf
from price_action.training.loop import fit
from price_action.training.losses import compute_class_weights, build_criterion
from price_action.utils.seed import set_seeds
from price_action.utils.logging import get_logger

logger = get_logger(__name__)

MODEL_BUILDERS = {
    "resnet_visual": build_resnet_visual,
    "resnet_gaf": build_resnet_gaf,
    "custom_cnn_visual": build_custom_cnn_visual,
    "custom_cnn_gaf": build_custom_cnn_gaf,
}


def _build_datasets(cfg: dict, condition: str):
    """Build train and val datasets based on encoding type."""
    data_dir = Path(cfg["paths"]["data_dir"])
    windows_dir = data_dir / "windows"
    model_type = cfg["model"]["type"]

    datasets = {}
    for split in ["train", "val"]:
        meta_df = pd.read_parquet(windows_dir / f"{split}.parquet")
        labels = meta_df["label"].tolist()

        if "visual" in model_type:
            visual_dir = data_dir / "visual" / split
            image_paths = [visual_dir / f"{i}.png" for i in range(len(labels))]
            datasets[split] = VisualDataset(image_paths, labels)
        else:
            # GAF
            np_dir = windows_dir / f"{split}_data"
            windows_data = []
            for i in range(len(labels)):
                windows_data.append(np.load(np_dir / f"{i}.npy"))
            gaf_dir = data_dir / "gaf" / split
            datasets[split] = GAFDataset(
                windows_data, labels,
                channels=cfg["images"]["gaf"]["channels"],
                precomputed_dir=gaf_dir,
            )

    return datasets["train"], datasets["val"]


def main() -> None:
    parser = argparse.ArgumentParser(description="Train one condition+seed")
    parser.add_argument("--condition", required=True, choices=["V_P", "V_S", "G_P", "G_S"])
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()

    set_seeds(args.seed)
    cfg = load_config(args.condition)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Training %s with seed %d on %s", args.condition, args.seed, device)

    # Build datasets
    train_ds, val_ds = _build_datasets(cfg, args.condition)

    # Build loaders
    batch_size = cfg["training"]["batch_size"]
    train_loader = build_dataloader(train_ds, batch_size=batch_size, shuffle=True, seed=args.seed)
    val_loader = build_dataloader(val_ds, batch_size=batch_size, shuffle=False, seed=args.seed)

    # Class weights from training labels
    train_labels = [train_ds[i][1] for i in range(len(train_ds))]
    class_weights = compute_class_weights(train_labels, num_classes=5)
    criterion = build_criterion(class_weights, device=device)

    # Build model
    model_type = cfg["model"]["type"]
    builder = MODEL_BUILDERS[model_type]
    pretrained = cfg["model"].get("pretrained", False)

    if model_type == "resnet_visual":
        model = builder(num_classes=5, pretrained=pretrained)
    elif model_type == "resnet_gaf":
        model = builder(num_classes=5, pretrained=pretrained,
                        in_channels=cfg["images"]["gaf"]["channels"])
    elif model_type == "custom_cnn_visual":
        model = builder(num_classes=5)
    elif model_type == "custom_cnn_gaf":
        model = builder(num_classes=5, in_channels=cfg["images"]["gaf"]["channels"])
    else:
        raise ValueError(f"Unknown model type: {model_type}")

    # Training config
    run_name = f"{args.condition}_seed{args.seed}"
    checkpoint_dir = Path(cfg["paths"]["checkpoint_dir"]) / run_name
    log_dir = Path(cfg["paths"]["results_dir"]) / "logs" / run_name

    result = fit(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion=criterion,
        device=device,
        epochs=cfg["training"]["epochs"],
        learning_rate=cfg["training"]["learning_rate"],
        patience=cfg["training"]["patience"],
        scheduler_factor=cfg["training"]["scheduler"]["factor"],
        scheduler_patience=cfg["training"]["scheduler"]["patience"],
        checkpoint_dir=str(checkpoint_dir),
        log_dir=str(log_dir),
        pretrained=pretrained,
        phase1_epochs=cfg["training"].get("phase1_epochs", 5),
    )

    logger.info(
        "Done: %s | best_val_loss=%.4f at epoch %d | checkpoint=%s",
        run_name, result["best_val_loss"], result["best_epoch"],
        result["checkpoint_path"],
    )


if __name__ == "__main__":
    main()
