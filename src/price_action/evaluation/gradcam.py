"""Grad-CAM visualization for visual (RGB) models.

Only meaningful for visual chart models (V·P and V·S). GAF Grad-CAM
is not human-interpretable.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class GradCAM:
    """Grad-CAM for a target convolutional layer.

    Args:
        model: The CNN model.
        target_layer: The convolutional layer to extract activations from.
    """

    def __init__(self, model: nn.Module, target_layer: nn.Module) -> None:
        self.model = model
        self.target_layer = target_layer
        self.gradients: torch.Tensor | None = None
        self.activations: torch.Tensor | None = None

        # Register hooks
        self._fwd_hook = target_layer.register_forward_hook(self._save_activation)
        self._bwd_hook = target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, module, input, output):
        self.activations = output.detach()

    def _save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()

    def __call__(
        self,
        input_tensor: torch.Tensor,
        target_class: int | None = None,
    ) -> np.ndarray:
        """Generate a Grad-CAM heatmap.

        Args:
            input_tensor: ``(1, C, H, W)`` input image tensor.
            target_class: Class index to explain. If None, uses the
                predicted class.

        Returns:
            ``(H, W)`` heatmap in [0, 1].
        """
        self.model.eval()
        output = self.model(input_tensor)

        if target_class is None:
            target_class = output.argmax(dim=1).item()

        self.model.zero_grad()
        output[0, target_class].backward()

        # Global average pooling of gradients
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)  # (1, C, 1, 1)

        # Weighted combination of activations
        cam = (weights * self.activations).sum(dim=1, keepdim=True)  # (1, 1, H, W)
        cam = F.relu(cam)

        # Normalise to [0, 1]
        cam = cam.squeeze().cpu().numpy()
        cam = cam - cam.min()
        if cam.max() > 0:
            cam = cam / cam.max()

        return cam

    def remove_hooks(self) -> None:
        """Remove the registered hooks."""
        self._fwd_hook.remove()
        self._bwd_hook.remove()


def plot_gradcam(
    image: np.ndarray,
    heatmap: np.ndarray,
    title: str = "Grad-CAM",
    save_path: str | Path | None = None,
    alpha: float = 0.4,
) -> plt.Figure:
    """Overlay a Grad-CAM heatmap on an image.

    Args:
        image: ``(H, W, 3)`` RGB image in [0, 1].
        heatmap: ``(h, w)`` heatmap in [0, 1] (will be resized).
        title: Plot title.
        save_path: If given, save the figure.
        alpha: Heatmap overlay transparency.

    Returns:
        The matplotlib Figure.
    """
    from PIL import Image as PILImage

    # Resize heatmap to image size
    h, w = image.shape[:2]
    heatmap_resized = np.array(
        PILImage.fromarray((heatmap * 255).astype(np.uint8)).resize(
            (w, h), PILImage.LANCZOS
        )
    ) / 255.0

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15, 5))

    ax1.imshow(image)
    ax1.set_title("Original")
    ax1.axis("off")

    ax2.imshow(heatmap_resized, cmap="jet")
    ax2.set_title("Grad-CAM Heatmap")
    ax2.axis("off")

    # Overlay
    ax3.imshow(image)
    ax3.imshow(heatmap_resized, cmap="jet", alpha=alpha)
    ax3.set_title("Overlay")
    ax3.axis("off")

    plt.suptitle(title, fontsize=14)
    plt.tight_layout()

    if save_path:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")

    plt.close(fig)
    return fig
