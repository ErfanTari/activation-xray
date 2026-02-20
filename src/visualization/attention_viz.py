"""Attention head visualizations.

Shows which tokens attend to which at each layer and head.
"""

import plotly.graph_objects as go
from plotly.subplots import make_subplots
import torch


def make_attention_heatmap(
    attn_patterns: torch.Tensor,
    tokens: list[str],
    layer_idx: int,
    head_idx: int,
    colorscale: str = "Blues",
) -> go.Figure:
    """Create a heatmap for a single attention head.

    Args:
        attn_patterns: Tensor [n_heads, seq_len, seq_len] for one layer.
        tokens: Token labels.
        layer_idx: Layer index (for title).
        head_idx: Head index.
        colorscale: Plotly colorscale.

    Returns:
        Plotly Figure.
    """
    pattern = attn_patterns[head_idx].cpu().float().numpy()  # [seq_len, seq_len]
    token_labels = [f"{i}: {t}" for i, t in enumerate(tokens)]

    fig = go.Figure(
        data=go.Heatmap(
            z=pattern,
            x=token_labels,
            y=token_labels,
            colorscale=colorscale,
            zmin=0,
            zmax=1,
            hovertemplate="From: %{y}<br>To: %{x}<br>Weight: %{z:.4f}<extra></extra>",
        )
    )

    fig.update_layout(
        title=f"Attention Pattern — Layer {layer_idx}, Head {head_idx}",
        xaxis_title="Key (attending to)",
        yaxis_title="Query (attending from)",
        height=500,
        width=550,
    )

    return fig


def make_attention_grid(
    attn_patterns: torch.Tensor,
    tokens: list[str],
    layer_idx: int,
    colorscale: str = "Blues",
) -> go.Figure:
    """Create a grid of all attention heads for one layer.

    Args:
        attn_patterns: Tensor [n_heads, seq_len, seq_len].
        tokens: Token labels.
        layer_idx: Layer index.
        colorscale: Plotly colorscale.

    Returns:
        Plotly Figure with subplots for each head.
    """
    n_heads = attn_patterns.shape[0]
    cols = 4
    rows = (n_heads + cols - 1) // cols
    token_labels = [f"{i}: {t}" for i, t in enumerate(tokens)]

    fig = make_subplots(
        rows=rows,
        cols=cols,
        subplot_titles=[f"Head {h}" for h in range(n_heads)],
        vertical_spacing=0.05,
        horizontal_spacing=0.05,
    )

    for h in range(n_heads):
        pattern = attn_patterns[h].cpu().float().numpy()
        row = h // cols + 1
        col = h % cols + 1

        fig.add_trace(
            go.Heatmap(
                z=pattern,
                x=token_labels,
                y=token_labels,
                colorscale=colorscale,
                zmin=0,
                zmax=1,
                showscale=(h == 0),
                hovertemplate=f"Head {h}<br>From: %{{y}}<br>To: %{{x}}<br>Weight: %{{z:.4f}}<extra></extra>",
            ),
            row=row,
            col=col,
        )

    fig.update_layout(
        title=f"All Attention Heads — Layer {layer_idx}",
        height=300 * rows,
        showlegend=False,
    )

    return fig


def make_attention_layer_slider(
    all_attn_patterns: torch.Tensor,
    tokens: list[str],
    head_idx: int = 0,
    colorscale: str = "Blues",
) -> go.Figure:
    """Create an attention heatmap with a layer slider for a specific head.

    Args:
        all_attn_patterns: Tensor [n_layers, n_heads, seq_len, seq_len].
        tokens: Token labels.
        head_idx: Which head to show.
        colorscale: Plotly colorscale.

    Returns:
        Plotly Figure with layer slider.
    """
    n_layers = all_attn_patterns.shape[0]
    token_labels = [f"{i}: {t}" for i, t in enumerate(tokens)]

    fig = go.Figure()

    for layer_idx in range(n_layers):
        pattern = all_attn_patterns[layer_idx, head_idx].cpu().float().numpy()
        fig.add_trace(
            go.Heatmap(
                z=pattern,
                x=token_labels,
                y=token_labels,
                colorscale=colorscale,
                zmin=0,
                zmax=1,
                visible=(layer_idx == 0),
                hovertemplate=f"Layer {layer_idx}, Head {head_idx}<br>"
                "From: %{y}<br>To: %{x}<br>Weight: %{z:.4f}<extra></extra>",
            )
        )

    steps = []
    for layer_idx in range(n_layers):
        visibility = [False] * n_layers
        visibility[layer_idx] = True
        step = dict(
            method="update",
            args=[
                {"visible": visibility},
                {"title": f"Attention Pattern — Layer {layer_idx}, Head {head_idx}"},
            ],
            label=str(layer_idx),
        )
        steps.append(step)

    fig.update_layout(
        title=f"Attention Pattern — Layer 0, Head {head_idx}",
        xaxis_title="Key (attending to)",
        yaxis_title="Query (attending from)",
        height=550,
        width=600,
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


def make_mean_attention_heatmap(
    attn_patterns: torch.Tensor,
    tokens: list[str],
    layer_idx: int,
    colorscale: str = "Blues",
) -> go.Figure:
    """Create a heatmap of attention averaged across all heads.

    Args:
        attn_patterns: Tensor [n_heads, seq_len, seq_len].
        tokens: Token labels.
        layer_idx: Layer index.
        colorscale: Plotly colorscale.

    Returns:
        Plotly Figure.
    """
    mean_pattern = attn_patterns.float().mean(dim=0).cpu().numpy()
    token_labels = [f"{i}: {t}" for i, t in enumerate(tokens)]

    fig = go.Figure(
        data=go.Heatmap(
            z=mean_pattern,
            x=token_labels,
            y=token_labels,
            colorscale=colorscale,
            zmin=0,
            hovertemplate="From: %{y}<br>To: %{x}<br>Mean weight: %{z:.4f}<extra></extra>",
        )
    )

    fig.update_layout(
        title=f"Mean Attention (all heads) — Layer {layer_idx}",
        xaxis_title="Key (attending to)",
        yaxis_title="Query (attending from)",
        height=500,
        width=550,
    )

    return fig
