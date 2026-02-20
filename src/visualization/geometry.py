"""2D/3D scatter plots of activation geometry.

Each point represents a prompt's activation (mean-pooled across tokens),
colored by semantic category, with interactive layer selection.
"""

from typing import Optional

import numpy as np
import plotly.graph_objects as go


# Category color palette
CATEGORY_COLORS = {
    "math": "#e74c3c",
    "emotion": "#3498db",
    "code": "#2ecc71",
    "facts": "#f39c12",
    "narrative": "#9b59b6",
}


def make_3d_scatter(
    projected: np.ndarray,
    labels: list[str],
    categories: list[str],
    layer_idx: int,
    method: str = "pca",
    colors: Optional[dict[str, str]] = None,
) -> go.Figure:
    """Create an interactive 3D scatter plot for a single layer.

    Args:
        projected: Array of shape [n_prompts, 3].
        labels: Prompt text for each point (hover labels).
        categories: Category name for each point.
        layer_idx: Layer index (for title).
        method: Reduction method name (for title).
        colors: Optional category -> color mapping.

    Returns:
        Plotly Figure with 3D scatter.
    """
    colors = colors or CATEGORY_COLORS
    unique_cats = sorted(set(categories))

    fig = go.Figure()

    for cat in unique_cats:
        mask = [i for i, c in enumerate(categories) if c == cat]
        fig.add_trace(
            go.Scatter3d(
                x=projected[mask, 0],
                y=projected[mask, 1],
                z=projected[mask, 2],
                mode="markers",
                name=cat,
                text=[labels[i] for i in mask],
                hovertemplate="%{text}<br>%{x:.3f}, %{y:.3f}, %{z:.3f}<extra>%{fullData.name}</extra>",
                marker=dict(
                    size=6,
                    color=colors.get(cat, "#95a5a6"),
                    opacity=0.85,
                ),
            )
        )

    fig.update_layout(
        title=f"Activation Geometry — Layer {layer_idx} ({method.upper()})",
        scene=dict(
            xaxis_title=f"{method.upper()} 1",
            yaxis_title=f"{method.upper()} 2",
            zaxis_title=f"{method.upper()} 3",
        ),
        height=700,
        legend=dict(title="Category"),
    )

    return fig


def make_2d_scatter(
    projected: np.ndarray,
    labels: list[str],
    categories: list[str],
    layer_idx: int,
    method: str = "pca",
    colors: Optional[dict[str, str]] = None,
) -> go.Figure:
    """Create an interactive 2D scatter plot for a single layer.

    Args:
        projected: Array of shape [n_prompts, 2].
        labels: Prompt text for each point.
        categories: Category name for each point.
        layer_idx: Layer index (for title).
        method: Reduction method name.
        colors: Optional category -> color mapping.

    Returns:
        Plotly Figure with 2D scatter.
    """
    colors = colors or CATEGORY_COLORS
    unique_cats = sorted(set(categories))

    fig = go.Figure()

    for cat in unique_cats:
        mask = [i for i, c in enumerate(categories) if c == cat]
        fig.add_trace(
            go.Scatter(
                x=projected[mask, 0],
                y=projected[mask, 1],
                mode="markers",
                name=cat,
                text=[labels[i] for i in mask],
                hovertemplate="%{text}<br>%{x:.3f}, %{y:.3f}<extra>%{fullData.name}</extra>",
                marker=dict(
                    size=10,
                    color=colors.get(cat, "#95a5a6"),
                    opacity=0.85,
                ),
            )
        )

    fig.update_layout(
        title=f"Activation Geometry — Layer {layer_idx} ({method.upper()})",
        xaxis_title=f"{method.upper()} 1",
        yaxis_title=f"{method.upper()} 2",
        height=600,
        legend=dict(title="Category"),
    )

    return fig


def make_layer_slider_figure(
    all_projected: list[np.ndarray],
    labels: list[str],
    categories: list[str],
    method: str = "pca",
    colors: Optional[dict[str, str]] = None,
) -> go.Figure:
    """Create a 3D scatter plot with a slider to switch between layers.

    Args:
        all_projected: List of arrays [n_prompts, 3], one per layer.
        labels: Prompt text for each point.
        categories: Category name for each point.
        method: Reduction method name.
        colors: Optional category -> color mapping.

    Returns:
        Plotly Figure with layer slider.
    """
    colors = colors or CATEGORY_COLORS
    unique_cats = sorted(set(categories))
    n_layers = len(all_projected)
    traces_per_layer = len(unique_cats)

    fig = go.Figure()

    # Add all traces (only first layer visible initially)
    for layer_idx, projected in enumerate(all_projected):
        for cat in unique_cats:
            mask = [i for i, c in enumerate(categories) if c == cat]
            fig.add_trace(
                go.Scatter3d(
                    x=projected[mask, 0],
                    y=projected[mask, 1],
                    z=projected[mask, 2],
                    mode="markers",
                    name=cat,
                    text=[labels[i] for i in mask],
                    hovertemplate="%{text}<br>%{x:.3f}, %{y:.3f}, %{z:.3f}<extra>%{fullData.name}</extra>",
                    marker=dict(
                        size=6,
                        color=colors.get(cat, "#95a5a6"),
                        opacity=0.85,
                    ),
                    visible=(layer_idx == 0),
                    showlegend=(layer_idx == 0),
                )
            )

    # Build slider steps
    steps = []
    for layer_idx in range(n_layers):
        visibility = [False] * (n_layers * traces_per_layer)
        for j in range(traces_per_layer):
            visibility[layer_idx * traces_per_layer + j] = True

        # Show legend only for the active layer
        showlegend = [False] * (n_layers * traces_per_layer)
        for j in range(traces_per_layer):
            showlegend[layer_idx * traces_per_layer + j] = True

        step = dict(
            method="update",
            args=[
                {"visible": visibility, "showlegend": showlegend},
                {"title": f"Activation Geometry — Layer {layer_idx} ({method.upper()})"},
            ],
            label=str(layer_idx),
        )
        steps.append(step)

    fig.update_layout(
        title=f"Activation Geometry — Layer 0 ({method.upper()})",
        scene=dict(
            xaxis_title=f"{method.upper()} 1",
            yaxis_title=f"{method.upper()} 2",
            zaxis_title=f"{method.upper()} 3",
        ),
        height=750,
        legend=dict(title="Category"),
        sliders=[
            dict(
                active=0,
                currentvalue=dict(prefix="Layer: "),
                pad=dict(t=50),
                steps=steps,
            )
        ],
    )

    return fig
