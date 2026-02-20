"""Cosine similarity and layer comparison tools.

Measures how activation representations change across layers,
including pairwise layer similarity and per-layer norms.
"""

import numpy as np
import torch


def cosine_similarity_matrix(
    activations: dict[str, torch.Tensor | list[str]],
    component: str = "residual_post",
) -> np.ndarray:
    """Compute cosine similarity between all pairs of layers.

    Uses mean-pooled activations across token positions, then computes
    the cosine similarity between each layer pair.

    Args:
        activations: Output from extract() for a single prompt.
        component: Which component to compare across layers.

    Returns:
        Array of shape [n_layers, n_layers] with cosine similarities.
    """
    tensor = activations[component]  # [n_layers, seq_len, d_model]
    n_layers = tensor.shape[0]

    # Mean-pool across tokens: [n_layers, d_model]
    pooled = tensor.float().mean(dim=1)

    # Normalize
    norms = pooled.norm(dim=1, keepdim=True).clamp(min=1e-8)
    normalized = pooled / norms

    # Cosine similarity: dot product of normalized vectors
    sim_matrix = (normalized @ normalized.T).cpu().numpy()
    return sim_matrix


def consecutive_layer_similarity(
    activations: dict[str, torch.Tensor | list[str]],
    component: str = "residual_post",
) -> np.ndarray:
    """Compute cosine similarity between consecutive layers.

    Args:
        activations: Output from extract() for a single prompt.
        component: Which component to compare.

    Returns:
        Array of shape [n_layers - 1] with similarity between layer i and i+1.
    """
    tensor = activations[component]  # [n_layers, seq_len, d_model]
    n_layers = tensor.shape[0]

    pooled = tensor.float().mean(dim=1)  # [n_layers, d_model]
    norms = pooled.norm(dim=1, keepdim=True).clamp(min=1e-8)
    normalized = pooled / norms

    similarities = []
    for i in range(n_layers - 1):
        sim = (normalized[i] @ normalized[i + 1]).item()
        similarities.append(sim)

    return np.array(similarities)


def activation_norms(
    activations: dict[str, torch.Tensor | list[str]],
    component: str = "residual_post",
) -> np.ndarray:
    """Compute L2 norm of mean-pooled activations at each layer.

    Args:
        activations: Output from extract() for a single prompt.
        component: Which component to measure.

    Returns:
        Array of shape [n_layers] with activation magnitudes.
    """
    tensor = activations[component]  # [n_layers, seq_len, d_model]
    pooled = tensor.float().mean(dim=1)  # [n_layers, d_model]
    norms = pooled.norm(dim=1).cpu().numpy()
    return norms


def per_token_norms(
    activations: dict[str, torch.Tensor | list[str]],
    component: str = "residual_post",
) -> np.ndarray:
    """Compute L2 norm per token per layer.

    Args:
        activations: Output from extract() for a single prompt.
        component: Which component to measure.

    Returns:
        Array of shape [n_layers, seq_len].
    """
    tensor = activations[component]  # [n_layers, seq_len, d_model]
    norms = tensor.float().norm(dim=-1).cpu().numpy()
    return norms


def layer_delta_norms(
    activations: dict[str, torch.Tensor | list[str]],
    component: str = "residual_post",
) -> np.ndarray:
    """Compute the L2 norm of the change between consecutive layers.

    Measures how much the representation changes at each step.

    Args:
        activations: Output from extract() for a single prompt.
        component: Which component to compare.

    Returns:
        Array of shape [n_layers - 1] with delta magnitudes.
    """
    tensor = activations[component].float()  # [n_layers, seq_len, d_model]
    pooled = tensor.mean(dim=1)  # [n_layers, d_model]

    deltas = []
    for i in range(pooled.shape[0] - 1):
        delta = (pooled[i + 1] - pooled[i]).norm().item()
        deltas.append(delta)

    return np.array(deltas)
