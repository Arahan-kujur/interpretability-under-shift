"""
Integrated Gradients attribution using Captum.
Computes attributions w.r.t. input for a given target class.
"""

from captum.attr import IntegratedGradients


def get_integrated_gradients(model, baseline=None):
    """
    Create an IntegratedGradients attributor for the model.
    Args:
        model: PyTorch model (callable, returns logits).
        baseline: Baseline input (same shape as input). If None, use zeros.
    Returns:
        IntegratedGradients instance.
    """
    return IntegratedGradients(model, baseline=baseline)


def compute_attribution(attributor, input_tensor, target_class, baseline=None, n_steps=50):
    """
    Compute Integrated Gradients attribution for a single input w.r.t. target class.
    Args:
        attributor: IntegratedGradients instance from get_integrated_gradients.
        input_tensor: Input image (1, C, H, W).
        target_class: Scalar integer class index.
        baseline: Optional baseline (1, C, H, W). If None, attributor's baseline is used.
        n_steps: Steps for approximation (used in attribute()).
    Returns:
        attribution: Tensor (1, C, H, W), same shape as input.
    """
    # Captum expects target as int or tensor; for single sample we pass scalar
    target = target_class if isinstance(target_class, int) else int(target_class.item())
    attr = attributor.attribute(
        input_tensor,
        target=target,
        baselines=baseline,
        n_steps=n_steps,
    )
    return attr
