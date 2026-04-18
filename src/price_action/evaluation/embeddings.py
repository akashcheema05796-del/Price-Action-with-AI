"""Penultimate-layer embedding extraction and t-SNE visualization."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.manifold import TSNE
from torch.utils.data import DataLoader

from price_action.data.labeler import LABEL_NAMES


def extract_embeddings(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device | str = "cpu",
) -> tuple[np.ndarray, np.ndarray]:
    """Extract penultimate-layer embeddings from a model.

    For ResNet models, this hooks into the ``avgpool`` layer.
    For custom CNNs, it hooks into the layer before the final linear.

    Args:
        model: Trained model.
        loader: DataLoader.
        device: Compute device.

    Returns:
        ``(embeddings, labels)`` — numpy arrays.
    """
    device = torch.device(device) if isinstance(device, str) else device
    model = model.to(device)
    model.eval()

    embeddings_list = []
    labels_list = []
    activations = {}

    def hook_fn(module, input, output):
        # For AdaptiveAvgPool2d, output is (B, C, 1, 1)
        activations["embed"] = output.detach()

    # Find the right layer to hook
    hook = None
    if hasattr(model, "avgpool"):
        # ResNet models
        hook = model.avgpool.register_forward_hook(hook_fn)
    elif hasattr(model, "features"):
        # Custom CNN models — hook the last feature layer
        # The classifier starts with AdaptiveAvgPool2d
        for module in model.classifier.children():
            if isinstance(module, nn.AdaptiveAvgPool2d):
                hook = module.register_forward_hook(hook_fn)
                break

    if hook is None:
        raise RuntimeError("Could not find a suitable layer to hook")

    with torch.no_grad():
        for inputs, targets in loader:
            inputs = inputs.to(device)
            _ = model(inputs)
            embed = activations["embed"]
            embed = embed.view(embed.size(0), -1).cpu().numpy()
            embeddings_list.append(embed)
            labels_list.append(targets.numpy())

    hook.remove()

    return np.concatenate(embeddings_list), np.concatenate(labels_list)


def plot_tsne(
    embeddings: np.ndarray,
    labels: np.ndarray,
    label_names: list[str] | None = None,
    title: str = "t-SNE Embeddings",
    save_path: str | Path | None = None,
    perplexity: float = 30.0,
    seed: int = 42,
) -> plt.Figure:
    """Compute t-SNE and plot colored by class.

    Args:
        embeddings: ``(N, D)`` embedding array.
        labels: ``(N,)`` integer labels.
        label_names: Class names for the legend.
        title: Plot title.
        save_path: If given, save the figure.
        perplexity: t-SNE perplexity.
        seed: Random seed for t-SNE.

    Returns:
        The matplotlib Figure.
    """
    if label_names is None:
        label_names = LABEL_NAMES

    tsne = TSNE(n_components=2, perplexity=perplexity, random_state=seed, n_iter=1000)
    coords = tsne.fit_transform(embeddings)

    fig, ax = plt.subplots(figsize=(10, 8))
    colors = plt.cm.tab10(np.linspace(0, 1, len(label_names)))

    for cls_idx, name in enumerate(label_names):
        mask = labels == cls_idx
        if mask.sum() > 0:
            ax.scatter(
                coords[mask, 0], coords[mask, 1],
                c=[colors[cls_idx]], label=name, alpha=0.6, s=20,
            )

    ax.legend(fontsize=10, markerscale=2)
    ax.set_title(title, fontsize=14)
    ax.set_xlabel("t-SNE 1")
    ax.set_ylabel("t-SNE 2")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    if save_path:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")

    plt.close(fig)
    return fig


def plot_tsne_grid(
    all_embeddings: dict[str, tuple[np.ndarray, np.ndarray]],
    label_names: list[str] | None = None,
    save_path: str | Path | None = None,
    seed: int = 42,
) -> plt.Figure:
    """Plot a 2×2 t-SNE grid for all conditions.

    Args:
        all_embeddings: ``{condition: (embeddings, labels)}``.
        label_names: Class names.
        save_path: If given, save the figure.
        seed: Random seed.

    Returns:
        The matplotlib Figure.
    """
    if label_names is None:
        label_names = LABEL_NAMES

    conditions = sorted(all_embeddings.keys())
    fig, axes = plt.subplots(2, 2, figsize=(16, 14))
    colors = plt.cm.tab10(np.linspace(0, 1, len(label_names)))

    for idx, (cond, ax) in enumerate(zip(conditions, axes.flat)):
        embeddings, labels = all_embeddings[cond]
        tsne = TSNE(n_components=2, perplexity=30, random_state=seed)
        coords = tsne.fit_transform(embeddings)

        for cls_idx, name in enumerate(label_names):
            mask = labels == cls_idx
            if mask.sum() > 0:
                ax.scatter(
                    coords[mask, 0], coords[mask, 1],
                    c=[colors[cls_idx]], label=name, alpha=0.6, s=15,
                )
        ax.set_title(cond, fontsize=12)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    for idx in range(len(conditions), 4):
        axes.flat[idx].set_visible(False)

    plt.suptitle("t-SNE Embeddings — All Conditions", fontsize=16)
    plt.tight_layout()

    if save_path:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")

    plt.close(fig)
    return fig
