"""06_evaluate_all.py — Evaluate all checkpoints and generate figures.

Usage:
    python scripts/06_evaluate_all.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from price_action.config import load_config
from price_action.encoding.dataset import VisualDataset, GAFDataset, build_dataloader
from price_action.models.resnet_visual import build_resnet_visual
from price_action.models.resnet_gaf import build_resnet_gaf
from price_action.models.custom_cnn_visual import build_custom_cnn_visual
from price_action.models.custom_cnn_gaf import build_custom_cnn_gaf
from price_action.evaluation.metrics import predict, compute_metrics, aggregate_seed_results
from price_action.evaluation.confusion import plot_confusion_matrix, plot_confusion_grid
from price_action.evaluation.curves import plot_training_curves
from price_action.evaluation.embeddings import extract_embeddings, plot_tsne_grid
from price_action.utils.io import load_checkpoint
from price_action.utils.seed import set_seeds
from price_action.utils.logging import get_logger

logger = get_logger(__name__)
CONDITIONS = ["V_P", "V_S", "G_P", "G_S"]
MODEL_BUILDERS = {
    "resnet_visual": build_resnet_visual,
    "resnet_gaf": build_resnet_gaf,
    "custom_cnn_visual": build_custom_cnn_visual,
    "custom_cnn_gaf": build_custom_cnn_gaf,
}


def _build_model(cfg):
    mt = cfg["model"]["type"]
    b = MODEL_BUILDERS[mt]
    if mt == "resnet_visual":
        return b(num_classes=5, pretrained=False)
    elif mt == "resnet_gaf":
        return b(num_classes=5, pretrained=False, in_channels=cfg["images"]["gaf"]["channels"])
    elif mt == "custom_cnn_visual":
        return b(num_classes=5)
    else:
        return b(num_classes=5, in_channels=cfg["images"]["gaf"]["channels"])


def _build_test_loader(cfg):
    data_dir = Path(cfg["paths"]["data_dir"])
    windows_dir = data_dir / "windows"
    mt = cfg["model"]["type"]
    meta_df = pd.read_parquet(windows_dir / "test.parquet")
    labels = meta_df["label"].tolist()
    if "visual" in mt:
        vd = data_dir / "visual" / "test"
        paths = [vd / f"{i}.png" for i in range(len(labels))]
        ds = VisualDataset(paths, labels)
    else:
        nd = windows_dir / "test_data"
        wd = [np.load(nd / f"{i}.npy") for i in range(len(labels))]
        gd = data_dir / "gaf" / "test"
        ds = GAFDataset(wd, labels, channels=cfg["images"]["gaf"]["channels"], precomputed_dir=gd)
    return build_dataloader(ds, batch_size=32, shuffle=False)


def main():
    set_seeds(42)
    base_cfg = load_config()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    results_dir = Path(base_cfg["paths"]["results_dir"])
    figures_dir = results_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    seeds = base_cfg["data"]["seeds"]
    all_results = {}
    grid_cm = {}
    grid_embed = {}

    for cond in CONDITIONS:
        cfg = load_config(cond)
        seed_metrics = []
        for seed in seeds:
            rn = f"{cond}_seed{seed}"
            cp = Path(base_cfg["paths"]["checkpoint_dir"]) / rn / "best_model.pt"
            if not cp.exists():
                logger.warning("Missing: %s", cp)
                continue
            model = _build_model(cfg)
            load_checkpoint(cp, model)
            tl = _build_test_loader(cfg)
            yt, yp, _ = predict(model, tl, device)
            m = compute_metrics(yt, yp)
            seed_metrics.append(m)
            logger.info("%s | f1=%.4f acc=%.4f", rn, m["macro_f1"], m["accuracy"])
            plot_confusion_matrix(yt, yp, title=rn, save_path=figures_dir / f"cm_{rn}.png")
            hp = results_dir / "logs" / rn / "history.json"
            if hp.exists():
                plot_training_curves(str(hp), title=rn, save_path=figures_dir / f"curves_{rn}.png")

        if seed_metrics:
            agg = aggregate_seed_results(seed_metrics)
            all_results[cond] = agg
            # Use first seed for grid plots
            rn = f"{cond}_seed{seeds[0]}"
            cp = Path(base_cfg["paths"]["checkpoint_dir"]) / rn / "best_model.pt"
            if cp.exists():
                model = _build_model(cfg)
                load_checkpoint(cp, model)
                tl = _build_test_loader(cfg)
                yt, yp, _ = predict(model, tl, device)
                grid_cm[cond] = (yt, yp)
                try:
                    emb, el = extract_embeddings(model, tl, device)
                    grid_embed[cond] = (emb, el)
                except RuntimeError:
                    pass

    if len(grid_cm) >= 2:
        plot_confusion_grid(grid_cm, save_path=figures_dir / "confusion_grid.png")
    if len(grid_embed) >= 2:
        plot_tsne_grid(grid_embed, save_path=figures_dir / "tsne_grid.png")

    mp = results_dir / "metrics.json"
    with open(mp, "w") as f:
        json.dump(all_results, f, indent=2)
    logger.info("Saved %s", mp)


if __name__ == "__main__":
    main()
