"""Activation X-Ray — Interactive Streamlit Dashboard.

Run with:
    streamlit run src/dashboard/app.py
"""

import sys
from pathlib import Path

import numpy as np
import streamlit as st
import torch
import yaml

# Ensure project root is on path
_project_root = Path(__file__).resolve().parents[2]
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

from src.backends import get_backend
from src.backends.base import ModelBackend
from src.extraction.activations import extract
from src.analysis.dimensionality import (
    prepare_activation_matrix,
    reduce_pca,
    reduce_all_layers,
)
from src.analysis.similarity import (
    cosine_similarity_matrix,
    consecutive_layer_similarity,
    activation_norms,
    layer_delta_norms,
)
from src.visualization.heatmaps import (
    make_layer_heatmap,
    make_activation_magnitude_heatmap,
)
from src.visualization.geometry import (
    make_3d_scatter,
    make_layer_slider_figure,
)
from src.visualization.layer_flow import (
    make_similarity_heatmap,
    make_norm_progression,
    make_consecutive_similarity,
    make_activation_trajectory_3d,
    make_activation_trajectory_2d,
)
from src.visualization.attention_viz import (
    make_attention_heatmap,
    make_attention_grid,
    make_mean_attention_heatmap,
)

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Activation X-Ray",
    page_icon="🔬",
    layout="wide",
)

# ---------------------------------------------------------------------------
# Cached helpers
# ---------------------------------------------------------------------------

@st.cache_resource(show_spinner="Loading model...")
def load_model(model_name: str, device: str) -> ModelBackend:
    backend = get_backend(model_name)
    backend.load_model(device=device)
    return backend


@st.cache_data(show_spinner="Extracting activations...")
def cached_extract(prompt: str, model_name: str, device: str) -> dict:
    """Extract activations (cached by prompt + model + device)."""
    backend = load_model(model_name, device)
    acts = extract(prompt, backend)
    # Move tensors to CPU for caching
    result = {}
    for k, v in acts.items():
        if isinstance(v, torch.Tensor):
            result[k] = v.cpu()
        else:
            result[k] = v
    return result


@st.cache_data
def load_prompts(path: str) -> dict[str, list[str]]:
    """Load prompt categories from YAML (cached)."""
    p = Path(path)
    if not p.exists():
        return {}
    with open(p) as f:
        data = yaml.safe_load(f)
    if data is None:
        return {}
    return data.get("categories", {})


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
st.sidebar.title("Activation X-Ray")
st.sidebar.markdown("Visualize transformer internals")

model_name = st.sidebar.selectbox("Model", ["gpt2"], index=0)
device = st.sidebar.selectbox("Device", ["auto", "cpu", "cuda", "mps"], index=0)

# Load model
backend = load_model(model_name, device)
info = backend.model_info
n_layers = info["n_layers"]
n_heads = info["n_heads"]

st.sidebar.markdown(f"**{info['name']}** — {n_layers} layers, d={info['d_model']}, {n_heads} heads")

st.sidebar.markdown("---")
prompt = st.sidebar.text_area(
    "Prompt",
    value="The cat sat on the mat",
    height=80,
)

component = st.sidebar.selectbox(
    "Component",
    ["residual_post", "mlp_out", "attn_out"],
    index=0,
)

# ---------------------------------------------------------------------------
# Main content — tabs
# ---------------------------------------------------------------------------
st.title("Activation X-Ray")

# Guard against empty prompt
if not prompt or not prompt.strip():
    st.warning("Enter a prompt in the sidebar to begin.")
    st.stop()

tab1, tab2, tab3, tab4 = st.tabs([
    "Layer Heatmaps",
    "Activation Geometry",
    "Layer Flow",
    "Attention Patterns",
])

# ---------------------------------------------------------------------------
# Extract activations for the current prompt
# ---------------------------------------------------------------------------
activations = cached_extract(prompt, model_name, device)
tokens = activations["tokens"]

# ===================== TAB 1: Layer Heatmaps ==============================
with tab1:
    st.header("Layer Activation Heatmaps")
    st.markdown(
        "Explore raw activation values across tokens and dimensions at each layer."
    )

    col1, col2 = st.columns(2)
    with col1:
        selected_layer = st.slider(
            "Layer", 0, n_layers - 1, 0, key="heatmap_layer"
        )
    with col2:
        max_dims = st.slider(
            "Max dimensions to show", 16, 256, 64, step=16, key="heatmap_dims"
        )

    if component in activations:
        layer_tensor = activations[component][selected_layer]
        fig_heatmap = make_layer_heatmap(
            layer_tensor, tokens, selected_layer,
            component=component, max_dims=max_dims,
        )
        st.plotly_chart(fig_heatmap, use_container_width=True)
    else:
        st.warning(f"Component '{component}' not available in activations.")

    st.markdown("---")
    st.subheader("Activation Magnitude Summary")
    st.markdown(
        "Mean absolute activation per layer and token — shows where the model is most active."
    )
    if component in activations:
        fig_mag = make_activation_magnitude_heatmap(activations, component=component)
        st.plotly_chart(fig_mag, use_container_width=True)

# ===================== TAB 2: Activation Geometry =========================
with tab2:
    st.header("Activation Geometry")
    st.markdown(
        "How does the model organize different types of prompts in activation space? "
        "Each point is one prompt, colored by semantic category."
    )

    prompts_path = _project_root / "prompts" / "sample_prompts.yaml"
    prompt_categories = load_prompts(str(prompts_path))

    if not prompt_categories:
        st.warning("No sample prompts found. Place prompts/sample_prompts.yaml in the project root.")
    else:
        geo_method = st.selectbox(
            "Reduction method", ["pca"], index=0, key="geo_method",
            help="PCA is fast and deterministic. UMAP/t-SNE are slower but may reveal non-linear structure."
        )

        geo_layer = st.slider(
            "Layer", 0, n_layers - 1, n_layers - 1, key="geo_layer"
        )

        # Collect prompts and categories
        all_prompts = []
        all_categories = []
        for cat, prompt_list in prompt_categories.items():
            for p in prompt_list:
                all_prompts.append(p)
                all_categories.append(cat)

        # Extract all prompts (cached individually)
        progress = st.progress(0, text="Extracting prompt activations...")
        all_acts = []
        for i, p in enumerate(all_prompts):
            acts = cached_extract(p, model_name, device)
            all_acts.append(acts)
            progress.progress((i + 1) / len(all_prompts), text=f"Extracted {i + 1}/{len(all_prompts)} prompts")
        progress.empty()

        # Reduce to 3D
        matrix = prepare_activation_matrix(all_acts, geo_layer, component)
        projected, var_ratio = reduce_pca(matrix, n_components=3)

        st.markdown(
            f"**PCA variance explained:** {var_ratio[0]:.1%}, {var_ratio[1]:.1%}, {var_ratio[2]:.1%} "
            f"(total: {var_ratio.sum():.1%})"
        )

        fig_geo = make_3d_scatter(
            projected, all_prompts, all_categories, geo_layer, method=geo_method,
        )
        st.plotly_chart(fig_geo, use_container_width=True)

        # Layer slider view — only compute when opened
        with st.expander("All Layers (slider view)", expanded=False):
            st.markdown("Scrub through layers to watch clusters form.")
            if st.button("Generate all-layer view", key="gen_slider"):
                with st.spinner("Reducing all layers..."):
                    all_projected = reduce_all_layers(
                        all_acts, n_layers=n_layers,
                        component=component, method="pca", n_components=3,
                    )
                    fig_slider = make_layer_slider_figure(
                        all_projected, all_prompts, all_categories, method="pca",
                    )
                    st.plotly_chart(fig_slider, use_container_width=True)

# ===================== TAB 3: Layer Flow ==================================
with tab3:
    st.header("Layer-by-Layer Flow")
    st.markdown(
        "Track how the model transforms the representation of your prompt layer by layer."
    )

    # Similarity matrix
    st.subheader("Layer Similarity Matrix")
    st.markdown("Cosine similarity between mean-pooled activations at every pair of layers.")
    if component in activations:
        sim_matrix = cosine_similarity_matrix(activations, component=component)
        fig_sim = make_similarity_heatmap(
            sim_matrix, title=f"Layer Similarity: '{prompt[:40]}'"
        )
        st.plotly_chart(fig_sim, use_container_width=True)

    # Consecutive similarity
    st.subheader("Consecutive Layer Similarity")
    st.markdown("How much does the representation change at each layer transition? A dip means a big transformation.")
    if component in activations:
        consec_sim = consecutive_layer_similarity(activations, component=component)
        fig_consec = make_consecutive_similarity(
            consec_sim, title=f"Consecutive Similarity: '{prompt[:40]}'"
        )
        st.plotly_chart(fig_consec, use_container_width=True)

    # Norm progression
    st.subheader("Activation Norm Progression")
    st.markdown("L2 norm of activations per layer — shows magnitude growth through the network.")
    if component in activations:
        norms = activation_norms(activations, component=component)
        deltas = layer_delta_norms(activations, component=component)
        fig_norms = make_norm_progression(
            norms, delta_norms=deltas, title=f"Norm Progression: '{prompt[:40]}'"
        )
        st.plotly_chart(fig_norms, use_container_width=True)

    # Activation trajectory
    st.subheader("Activation Trajectory")
    st.markdown(
        "The path your prompt's representation takes through activation space "
        "(PCA-reduced from d_model dimensions)."
    )
    if component in activations:
        tensor = activations[component]  # [n_layers, seq_len, d_model]
        layer_vectors = tensor.float().mean(dim=1).cpu().numpy()  # [n_layers, d_model]

        traj_col1, traj_col2 = st.columns(2)

        with traj_col1:
            trajectory_3d, var_3d = reduce_pca(layer_vectors, n_components=3)
            st.markdown(f"3D PCA variance: {var_3d.sum():.1%}")
            fig_traj3d = make_activation_trajectory_3d(trajectory_3d, prompt, method="pca")
            st.plotly_chart(fig_traj3d, use_container_width=True)

        with traj_col2:
            trajectory_2d, var_2d = reduce_pca(layer_vectors, n_components=2)
            st.markdown(f"2D PCA variance: {var_2d.sum():.1%}")
            fig_traj2d = make_activation_trajectory_2d(trajectory_2d, prompt, method="pca")
            st.plotly_chart(fig_traj2d, use_container_width=True)

# ===================== TAB 4: Attention Patterns ==========================
with tab4:
    st.header("Attention Patterns")
    st.markdown(
        "Visualize which tokens attend to which at each layer and head."
    )

    if "attn_patterns" not in activations:
        st.warning("Attention patterns not available in the current extraction.")
    else:
        attn = activations["attn_patterns"]  # [n_layers, n_heads, seq_len, seq_len]

        attn_col1, attn_col2 = st.columns(2)
        with attn_col1:
            attn_layer = st.slider("Layer", 0, n_layers - 1, 0, key="attn_layer")
        with attn_col2:
            attn_head = st.slider("Head", 0, n_heads - 1, 0, key="attn_head")

        # Single head heatmap
        st.subheader(f"Attention Head — Layer {attn_layer}, Head {attn_head}")
        fig_attn = make_attention_heatmap(
            attn[attn_layer], tokens, attn_layer, attn_head,
        )
        st.plotly_chart(fig_attn, use_container_width=True)

        # Mean attention
        st.subheader(f"Mean Attention (all heads) — Layer {attn_layer}")
        fig_mean = make_mean_attention_heatmap(
            attn[attn_layer], tokens, attn_layer,
        )
        st.plotly_chart(fig_mean, use_container_width=True)

        # All heads grid
        with st.expander("All Heads Grid", expanded=False):
            fig_grid = make_attention_grid(
                attn[attn_layer], tokens, attn_layer,
            )
            st.plotly_chart(fig_grid, use_container_width=True)
