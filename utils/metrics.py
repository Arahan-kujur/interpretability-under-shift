"""
Similarity metrics for attribution maps: cosine similarity and pixel-wise correlation.
"""

import numpy as np


def flatten_attribution(attr):
    """Flatten attribution to 1D (e.g. for cosine similarity)."""
    if isinstance(attr, np.ndarray):
        return attr.flatten()
    return attr.detach().cpu().flatten().numpy()


def cosine_similarity(attr1, attr2):
    """
    Cosine similarity between two attribution maps (flattened).
    Args:
        attr1, attr2: Tensors or arrays of same shape (e.g. C, H, W).
    Returns:
        Scalar in [-1, 1].
    """
    a1 = flatten_attribution(attr1).astype(np.float64)
    a2 = flatten_attribution(attr2).astype(np.float64)
    norm1 = np.linalg.norm(a1)
    norm2 = np.linalg.norm(a2)
    if norm1 == 0 or norm2 == 0:
        return 0.0
    return float(np.dot(a1, a2) / (norm1 * norm2))


def pixel_correlation(attr1, attr2):
    """
    Pearson correlation between two attribution maps (flattened).
    Args:
        attr1, attr2: Tensors or arrays of same shape.
    Returns:
        Scalar in [-1, 1].
    """
    a1 = flatten_attribution(attr1).astype(np.float64)
    a2 = flatten_attribution(attr2).astype(np.float64)
    if a1.size != a2.size:
        raise ValueError("Attributions must have the same number of elements.")
    if np.std(a1) == 0 or np.std(a2) == 0:
        return 0.0
    return float(np.corrcoef(a1, a2)[0, 1])
