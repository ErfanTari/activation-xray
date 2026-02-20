"""Visualizations for how activations evolve across layers.

Includes:
- Activation trajectory: path through reduced space layer by layer
- Layer similarity matrix: heatmap of cosine similarity between all layer pairs
- Activation norm progression: line chart of magnitude per layer
"""

from typing import Optional

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots


def make_similarity_heatmap(
    sim_matrix: np.ndarray,
    title: str = "Layer Similarity Matrix",
    colorscale: str = "RdBu",
) -> go.Figure:
    """Create a heatmap of cosine similarity between all layer pairs.

    Args:
        sim_matrix: Array of shape [n_layers, n_layers].
        title: Plot title.
        colorscale: Plotly colorscale name.

    Returns:
        Plotly Figure.
    """
    n_layers = sim_matrix.shape[0]
    labels = [f"Layer {i}" for i in range(n_layers)]

    fig = go.Figure(
        data=go.Heatmap(
            z=sim_matrix,
            x=labels,
            y=labels,
            colorscale=colorscale,
            zmin=-1,
            zmax=1,
            hovertemplate="%{y} vs %{x}<br>Cosine similarity: %{z:.4f}<extra></extra>",
        )
    )

    fig.update_layout(
        title=title,
        xaxis_title="Layer",
        yaxis_title="Layer",
        height=600,
        width=650,
    )

    return fig


def make_norm_progression(
    norms: np.ndarray,
    title: str = "Activation Norm Progression",
    delta_norms: Optional[np.ndarray] = None,
) -> go.Figure:
    """Create a line chart showing activation magnitude per layer.

    Args:
        norms: Array of shape [n_layers] with L2 norms.
        title: Plot title.
        delta_norms: Optional array [n_layers-1] of inter-layer delta norms.

    Returns:
        Plotly Figure.
    """
    n_layers = len(norms)
    layers = list(range(n_layers))

    if delta_norms is not None:
        fig = make_subplots(
            rows=2, cols=1,
            subplot_titles=["Activation L2 Norm", "Inter-Layer Delta Norm"],
            vertical_spacing=0.15,
        )

        fig.add_trace(
            go.Scatter(
                x=layers,
                y=norms,
                mode="lines+markers",
                name="L2 Norm",
                marker=dict(size=8, color="#3498db"),
                line=dict(width=2),
                hovertemplate="Layer %{x}<br>Norm: %{y:.4f}<extra></extra>",
            ),
            row=1, col=1,
        )

        fig.add_trace(
            go.Scatter(
                x=list(range(n_layers - 1)),
                y=delta_norms,
                mode="lines+markers",
                name="Delta Norm",
                marker=dict(size=8, color="#e74c3c"),
                line=dict(width=2),
                hovertemplate="Layers %{x}<br>Delta: %{y:.4f}<extra></extra>",
            ),
            row=2, col=1,
        )

        fig.update_xaxes(title_text="Layer", row=2, col=1)
        fig.update_yaxes(title_text="L2 Norm", row=1, col=1)
        fig.update_yaxes(title_text="Delta Norm", row=2, col=1)
        fig.update_layout(title=title, height=700, showlegend=False)
    else:
        fig = go.Figure(
            data=go.Scatter(
                x=layers,
                y=norms,
                mode="lines+markers",
                marker=dict(size=8, color="#3498db"),
                line=dict(width=2),
                hovertemplate="Layer %{x}<br>Norm: %{y:.4f}<extra></extra>",
            )
        )

        fig.update_layout(
            title=title,
            xaxis_title="Layer",
            yaxis_title="L2 Norm",
            height=450,
        )

    return fig


def make_consecutive_similarity(
    similarities: np.ndarray,
    title: str = "Consecutive Layer Similarity",
) -> go.Figure:
    """Create a line chart of cosine similarity between adjacent layers.

    Args:
        similarities: Array of shape [n_layers - 1].
        title: Plot title.

    Returns:
        Plotly Figure.
    """
    n = len(similarities)
    x_labels = [f"{i}→{i+1}" for i in range(n)]

    fig = go.Figure(
        data=go.Scatter(
            x=x_labels,
            y=similarities,
            mode="lines+markers",
            marker=dict(size=8, color="#2ecc71"),
            line=dict(width=2),
            hovertemplate="Layers %{x}<br>Cosine similarity: %{y:.4f}<extra></extra>",
        )
    )

    fig.update_layout(
        title=title,
        xaxis_title="Layer Transition",
        yaxis_title="Cosine Similarity",
        height=400,
        yaxis=dict(range=[0, 1.05]),
    )

    return fig


def make_activation_trajectory_3d(
    layer_points: np.ndarray,
    prompt: str,
    method: str = "pca",
) -> go.Figure:
    """Plot the activation trajectory through reduced space, one point per layer.

    Args:
        layer_points: Array of shape [n_layers, 3] — the prompt's position
                      in reduced space at each layer.
        prompt: The prompt text (for title).
        method: Reduction method name.

    Returns:
        Plotly Figure with a connected path and layer-colored markers.
    """
    n_layers = layer_points.shape[0]
    layer_labels = [f"Layer {i}" for i in range(n_layers)]

    # Color gradient from early (blue) to late (red)
    denom = max(n_layers - 1, 1)
    colors = [
        f"rgb({int(255 * i / denom)}, {int(80 + 100 * (1 - i / denom))}, {int(255 * (1 - i / denom))})"
        for i in range(n_layers)
    ]

    fig = go.Figure()

    # Line connecting all points
    fig.add_trace(
        go.Scatter3d(
            x=layer_points[:, 0],
            y=layer_points[:, 1],
            z=layer_points[:, 2],
            mode="lines",
            line=dict(color="rgba(150, 150, 150, 0.5)", width=3),
            showlegend=False,
            hoverinfo="skip",
        )
    )

    # Individual layer markers
    fig.add_trace(
        go.Scatter3d(
            x=layer_points[:, 0],
            y=layer_points[:, 1],
            z=layer_points[:, 2],
            mode="markers+text",
            marker=dict(size=8, color=colors, opacity=0.9),
            text=layer_labels,
            textposition="top center",
            textfont=dict(size=9),
            hovertemplate="%{text}<br>%{x:.3f}, %{y:.3f}, %{z:.3f}<extra></extra>",
            showlegend=False,
        )
    )

    # Highlight start and end
    fig.add_trace(
        go.Scatter3d(
            x=[layer_points[0, 0]],
            y=[layer_points[0, 1]],
            z=[layer_points[0, 2]],
            mode="markers",
            marker=dict(size=12, color="blue", symbol="diamond"),
            name="Start (Layer 0)",
            hovertemplate="Layer 0 (Start)<br>%{x:.3f}, %{y:.3f}, %{z:.3f}<extra></extra>",
        )
    )

    fig.add_trace(
        go.Scatter3d(
            x=[layer_points[-1, 0]],
            y=[layer_points[-1, 1]],
            z=[layer_points[-1, 2]],
            mode="markers",
            marker=dict(size=12, color="red", symbol="diamond"),
            name=f"End (Layer {n_layers - 1})",
            hovertemplate=f"Layer {n_layers - 1} (End)<br>" + "%{x:.3f}, %{y:.3f}, %{z:.3f}<extra></extra>",
        )
    )

    short_prompt = prompt[:50] + "..." if len(prompt) > 50 else prompt
    fig.update_layout(
        title=f"Activation Trajectory: \"{short_prompt}\" ({method.upper()})",
        scene=dict(
            xaxis_title=f"{method.upper()} 1",
            yaxis_title=f"{method.upper()} 2",
            zaxis_title=f"{method.upper()} 3",
        ),
        height=700,
    )

    return fig


def make_activation_trajectory_2d(
    layer_points: np.ndarray,
    prompt: str,
    method: str = "pca",
) -> go.Figure:
    """Plot the activation trajectory in 2D with arrows between layers.

    Args:
        layer_points: Array of shape [n_layers, 2].
        prompt: The prompt text.
        method: Reduction method name.

    Returns:
        Plotly Figure.
    """
    n_layers = layer_points.shape[0]

    denom = max(n_layers - 1, 1)
    colors = [
        f"rgb({int(255 * i / denom)}, {int(80 + 100 * (1 - i / denom))}, {int(255 * (1 - i / denom))})"
        for i in range(n_layers)
    ]

    fig = go.Figure()

    # Line path
    fig.add_trace(
        go.Scatter(
            x=layer_points[:, 0],
            y=layer_points[:, 1],
            mode="lines",
            line=dict(color="rgba(150, 150, 150, 0.5)", width=2),
            showlegend=False,
            hoverinfo="skip",
        )
    )

    # Layer markers
    fig.add_trace(
        go.Scatter(
            x=layer_points[:, 0],
            y=layer_points[:, 1],
            mode="markers+text",
            marker=dict(size=12, color=colors, opacity=0.9),
            text=[f"L{i}" for i in range(n_layers)],
            textposition="top center",
            hovertemplate="Layer %{text}<br>%{x:.3f}, %{y:.3f}<extra></extra>",
            showlegend=False,
        )
    )

    short_prompt = prompt[:50] + "..." if len(prompt) > 50 else prompt
    fig.update_layout(
        title=f"Activation Trajectory: \"{short_prompt}\" ({method.upper()})",
        xaxis_title=f"{method.upper()} 1",
        yaxis_title=f"{method.upper()} 2",
        height=600,
    )

    return fig


def make_multi_prompt_trajectory(
    all_layer_points: dict[str, np.ndarray],
    method: str = "pca",
    colors: Optional[dict[str, str]] = None,
) -> go.Figure:
    """Plot multiple prompts' trajectories in the same 3D space.

    Args:
        all_layer_points: Dict mapping prompt text -> array [n_layers, 3].
        method: Reduction method name.
        colors: Optional prompt -> color mapping.

    Returns:
        Plotly Figure.
    """
    default_palette = [
        "#e74c3c", "#3498db", "#2ecc71", "#f39c12", "#9b59b6",
        "#1abc9c", "#e67e22", "#34495e",
    ]

    fig = go.Figure()

    for idx, (prompt, points) in enumerate(all_layer_points.items()):
        n_layers = points.shape[0]
        color = (colors or {}).get(prompt, default_palette[idx % len(default_palette)])
        short = prompt[:30] + "..." if len(prompt) > 30 else prompt

        # Line
        fig.add_trace(
            go.Scatter3d(
                x=points[:, 0],
                y=points[:, 1],
                z=points[:, 2],
                mode="lines+markers",
                line=dict(color=color, width=3),
                marker=dict(size=4, color=color),
                name=short,
                hovertemplate=short + "<br>Layer %{text}<br>%{x:.3f}, %{y:.3f}, %{z:.3f}<extra></extra>",
                text=[str(i) for i in range(n_layers)],
            )
        )

    fig.update_layout(
        title=f"Multi-Prompt Activation Trajectories ({method.upper()})",
        scene=dict(
            xaxis_title=f"{method.upper()} 1",
            yaxis_title=f"{method.upper()} 2",
            zaxis_title=f"{method.upper()} 3",
        ),
        height=750,
    )

    return fig
