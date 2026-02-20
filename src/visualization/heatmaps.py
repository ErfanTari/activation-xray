"""Generate interactive Plotly heatmaps of layer activations.

Each heatmap shows:
    X-axis: token position
    Y-axis: activation dimension (or top-N principal components)
    Color: activation magnitude
"""

from pathlib import Path

import plotly.graph_objects as go
from plotly.subplots import make_subplots
import torch


def make_layer_heatmap(
    activations: torch.Tensor,
    tokens: list[str],
    layer_idx: int,
    component: str = "residual_post",
    max_dims: int = 64,
    colorscale: str = "viridis",
) -> go.Figure:
    """Create an interactive heatmap for a single layer.

    Args:
        activations: Tensor of shape [seq_len, d_model].
        tokens: List of token strings for x-axis labels.
        layer_idx: Layer index (for title).
        component: Name of the component being visualized.
        max_dims: Maximum number of dimensions to show on y-axis.
        colorscale: Plotly colorscale name.

    Returns:
        Plotly Figure object.
    """
    data = activations.cpu().float().numpy()

    # Truncate dimensions if needed
    if data.shape[1] > max_dims:
        data = data[:, :max_dims]

    fig = go.Figure(
        data=go.Heatmap(
            z=data.T,
            x=[f"{i}: {t}" for i, t in enumerate(tokens)],
            y=[f"d_{j}" for j in range(data.shape[1])],
            colorscale=colorscale,
            hovertemplate="Token: %{x}<br>Dim: %{y}<br>Value: %{z:.4f}<extra></extra>",
        )
    )

    fig.update_layout(
        title=f"Layer {layer_idx} - {component}",
        xaxis_title="Token Position",
        yaxis_title=f"Activation Dimension (first {data.shape[1]})",
        height=400,
        margin=dict(l=80, r=20, t=40, b=60),
    )

    return fig


def make_all_layer_heatmaps(
    activations: dict[str, torch.Tensor | list[str]],
    component: str = "residual_post",
    max_dims: int = 64,
    colorscale: str = "viridis",
) -> go.Figure:
    """Create a vertical stack of heatmaps, one per layer.

    Args:
        activations: Output from extract(), containing tensors and tokens.
        component: Which component to visualize.
        max_dims: Maximum dimensions per heatmap.
        colorscale: Plotly colorscale name.

    Returns:
        Single Plotly Figure with subplots for all layers.
    """
    if component not in activations:
        available = [k for k in activations if k != "tokens"]
        raise ValueError(
            f"Component '{component}' not found in activations. "
            f"Available: {available}"
        )

    tensor = activations[component]  # [n_layers, seq_len, d_model]
    tokens = activations["tokens"]
    n_layers = tensor.shape[0]

    fig = make_subplots(
        rows=n_layers,
        cols=1,
        subplot_titles=[f"Layer {i}" for i in range(n_layers)],
        vertical_spacing=0.02,
    )

    for layer_idx in range(n_layers):
        layer_data = tensor[layer_idx].cpu().float().numpy()

        if layer_data.shape[1] > max_dims:
            layer_data = layer_data[:, :max_dims]

        token_labels = [f"{i}: {t}" for i, t in enumerate(tokens)]

        fig.add_trace(
            go.Heatmap(
                z=layer_data.T,
                x=token_labels,
                y=[f"d_{j}" for j in range(layer_data.shape[1])],
                colorscale=colorscale,
                showscale=(layer_idx == 0),
                hovertemplate=f"Layer {layer_idx}<br>"
                "Token: %{x}<br>Dim: %{y}<br>Value: %{z:.4f}<extra></extra>",
            ),
            row=layer_idx + 1,
            col=1,
        )

    fig.update_layout(
        title=f"Activation Heatmaps - {component} (all layers)",
        height=300 * n_layers,
        showlegend=False,
    )

    return fig


def make_activation_magnitude_heatmap(
    activations: dict[str, torch.Tensor | list[str]],
    component: str = "residual_post",
    colorscale: str = "viridis",
) -> go.Figure:
    """Create a summary heatmap showing mean activation magnitude per layer and token.

    Args:
        activations: Output from extract().
        component: Which component to visualize.
        colorscale: Plotly colorscale name.

    Returns:
        Plotly Figure with layers on y-axis, tokens on x-axis, mean magnitude as color.
    """
    tensor = activations[component]  # [n_layers, seq_len, d_model]
    tokens = activations["tokens"]

    # Mean absolute activation per layer per token
    magnitudes = tensor.abs().mean(dim=-1).cpu().float().numpy()  # [n_layers, seq_len]

    fig = go.Figure(
        data=go.Heatmap(
            z=magnitudes,
            x=[f"{i}: {t}" for i, t in enumerate(tokens)],
            y=[f"Layer {i}" for i in range(magnitudes.shape[0])],
            colorscale=colorscale,
            hovertemplate="Token: %{x}<br>%{y}<br>Mean |activation|: %{z:.4f}<extra></extra>",
        )
    )

    fig.update_layout(
        title=f"Mean Activation Magnitude - {component}",
        xaxis_title="Token Position",
        yaxis_title="Layer",
        height=500,
        margin=dict(l=80, r=20, t=40, b=60),
    )

    return fig


def save_figures(
    activations: dict[str, torch.Tensor | list[str]],
    save_dir: str = "outputs",
    component: str = "residual_post",
    max_dims: int = 64,
    colorscale: str = "viridis",
) -> list[Path]:
    """Generate and save all heatmap visualizations.

    Args:
        activations: Output from extract().
        save_dir: Directory to save HTML files.
        component: Which component to visualize.
        max_dims: Maximum dimensions per heatmap.
        colorscale: Plotly colorscale name.

    Returns:
        List of saved file paths.
    """
    out_dir = Path(save_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    saved = []

    # All layers stacked
    fig_all = make_all_layer_heatmaps(activations, component, max_dims, colorscale)
    path_all = out_dir / f"heatmaps_all_layers_{component}.html"
    fig_all.write_html(str(path_all))
    saved.append(path_all)

    # Summary magnitude heatmap
    fig_mag = make_activation_magnitude_heatmap(activations, component, colorscale)
    path_mag = out_dir / f"heatmap_magnitude_{component}.html"
    fig_mag.write_html(str(path_mag))
    saved.append(path_mag)

    return saved
