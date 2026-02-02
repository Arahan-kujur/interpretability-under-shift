"""
Helper functions to save attribution heatmaps.
"""

import os
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def attribution_to_heatmap(attr):
    """
    Convert attribution (C, H, W) to a single-channel heatmap (H, W).
    Sum over channels and take absolute value, then normalize for display.
    """
    if isinstance(attr, torch.Tensor):
        attr = attr.detach().cpu().numpy()
    # Sum over channels, then take absolute value (IG can be positive/negative)
    heatmap = np.sum(attr, axis=0)
    heatmap = np.abs(heatmap)
    # Normalize to [0, 1] for visualization
    if heatmap.max() > heatmap.min():
        heatmap = (heatmap - heatmap.min()) / (heatmap.max() - heatmap.min())
    return heatmap


def save_attribution_heatmap(attr, save_path, cmap="hot", dpi=100):
    """
    Save attribution as a heatmap image.
    Args:
        attr: Attribution tensor/array (C, H, W) or (1, C, H, W).
        save_path: Path to save the image.
        cmap: Matplotlib colormap name.
        dpi: DPI for saved figure.
    """
    if attr.ndim == 4:
        attr = attr.squeeze(0)
    heatmap = attribution_to_heatmap(attr)
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    fig, ax = plt.subplots(1, 1, figsize=(4, 4))
    ax.imshow(heatmap, cmap=cmap)
    ax.axis("off")
    plt.tight_layout()
    plt.savefig(save_path, bbox_inches="tight", dpi=dpi)
    plt.close(fig)
