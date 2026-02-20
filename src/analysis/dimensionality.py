"""Dimensionality reduction for activation vectors.

Supports PCA, UMAP, and t-SNE projections from high-dimensional
activation space to 2D/3D for visualization.
"""

from typing import Literal

import numpy as np
import torch


def mean_pool(activations: torch.Tensor) -> np.ndarray:
    """Mean-pool activations across token positions.

    Args:
        activations: Tensor of shape [seq_len, d_model].

    Returns:
        1D numpy array of shape [d_model].
    """
    return activations.float().mean(dim=0).cpu().numpy()


def prepare_activation_matrix(
    all_activations: list[dict[str, torch.Tensor | list[str]]],
    layer_idx: int,
    component: str = "residual_post",
) -> np.ndarray:
    """Build a matrix of mean-pooled activations from multiple prompts.

    Args:
        all_activations: List of extraction results (one per prompt).
        layer_idx: Which layer to extract from.
        component: Which component to use.

    Returns:
        Array of shape [n_prompts, d_model].
    """
    vectors = []
    for act in all_activations:
        layer_act = act[component][layer_idx]  # [seq_len, d_model]
        vectors.append(mean_pool(layer_act))
    return np.stack(vectors)


def reduce_pca(
    matrix: np.ndarray,
    n_components: int = 3,
) -> tuple[np.ndarray, np.ndarray]:
    """Reduce dimensionality using PCA.

    Args:
        matrix: Input array of shape [n_samples, n_features].
        n_components: Number of output dimensions (2 or 3).

    Returns:
        Tuple of (projected array [n_samples, n_components],
                  explained_variance_ratio [n_components]).
    """
    from sklearn.decomposition import PCA

    # Clamp n_components to what the data supports
    max_components = min(matrix.shape[0], matrix.shape[1])
    effective = min(n_components, max_components)

    pca = PCA(n_components=effective)
    projected = pca.fit_transform(matrix)

    # Pad with zeros if we had to reduce n_components
    if effective < n_components:
        pad = np.zeros((projected.shape[0], n_components - effective))
        projected = np.hstack([projected, pad])
        var = np.concatenate([pca.explained_variance_ratio_, np.zeros(n_components - effective)])
    else:
        var = pca.explained_variance_ratio_

    return projected, var


def reduce_umap(
    matrix: np.ndarray,
    n_components: int = 3,
    n_neighbors: int = 15,
    min_dist: float = 0.1,
    random_state: int = 42,
) -> np.ndarray:
    """Reduce dimensionality using UMAP.

    Args:
        matrix: Input array of shape [n_samples, n_features].
        n_components: Number of output dimensions (2 or 3).
        n_neighbors: UMAP n_neighbors parameter.
        min_dist: UMAP min_dist parameter.
        random_state: Random seed for reproducibility.

    Returns:
        Projected array of shape [n_samples, n_components].
    """
    try:
        from umap import UMAP
    except ImportError:
        raise ImportError(
            "umap-learn is required for UMAP reduction. "
            "Install it with: pip install umap-learn"
        )

    reducer = UMAP(
        n_components=n_components,
        n_neighbors=min(n_neighbors, matrix.shape[0] - 1),
        min_dist=min_dist,
        random_state=random_state,
    )
    return reducer.fit_transform(matrix)


def reduce_tsne(
    matrix: np.ndarray,
    n_components: int = 3,
    perplexity: float = 30.0,
    random_state: int = 42,
) -> np.ndarray:
    """Reduce dimensionality using t-SNE.

    Args:
        matrix: Input array of shape [n_samples, n_features].
        n_components: Number of output dimensions (2 or 3).
        perplexity: t-SNE perplexity (auto-adjusted if > n_samples).
        random_state: Random seed for reproducibility.

    Returns:
        Projected array of shape [n_samples, n_components].
    """
    from sklearn.manifold import TSNE

    effective_perplexity = min(perplexity, matrix.shape[0] - 1)
    tsne = TSNE(
        n_components=n_components,
        perplexity=effective_perplexity,
        random_state=random_state,
    )
    return tsne.fit_transform(matrix)


def reduce(
    matrix: np.ndarray,
    method: Literal["pca", "umap", "tsne"] = "pca",
    n_components: int = 3,
    **kwargs,
) -> np.ndarray:
    """Reduce dimensionality using the specified method.

    Args:
        matrix: Input array of shape [n_samples, n_features].
        method: Reduction method ("pca", "umap", or "tsne").
        n_components: Number of output dimensions.
        **kwargs: Additional arguments passed to the specific reducer.

    Returns:
        Projected array of shape [n_samples, n_components].
    """
    if method == "pca":
        projected, _ = reduce_pca(matrix, n_components=n_components)
        return projected
    elif method == "umap":
        return reduce_umap(matrix, n_components=n_components, **kwargs)
    elif method == "tsne":
        return reduce_tsne(matrix, n_components=n_components, **kwargs)
    else:
        raise ValueError(f"Unknown reduction method '{method}'. Use 'pca', 'umap', or 'tsne'.")


def reduce_all_layers(
    all_activations: list[dict[str, torch.Tensor | list[str]]],
    n_layers: int,
    component: str = "residual_post",
    method: Literal["pca", "umap", "tsne"] = "pca",
    n_components: int = 3,
    **kwargs,
) -> list[np.ndarray]:
    """Reduce activations for every layer.

    Args:
        all_activations: List of extraction results (one per prompt).
        n_layers: Total number of layers.
        component: Which component to use.
        method: Reduction method.
        n_components: Number of output dimensions.

    Returns:
        List of arrays, one per layer, each [n_prompts, n_components].
    """
    results = []
    for layer_idx in range(n_layers):
        matrix = prepare_activation_matrix(all_activations, layer_idx, component)
        projected = reduce(matrix, method=method, n_components=n_components, **kwargs)
        results.append(projected)
    return results
