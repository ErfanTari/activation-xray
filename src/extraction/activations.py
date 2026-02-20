"""Extract activations from any supported model backend.

Usage as CLI:
    python -m src.extraction.activations --prompt "The cat sat on the mat" --model gpt2
"""

import argparse
import sys
from pathlib import Path
from typing import Optional

import torch
import yaml

from src.backends import get_backend
from src.backends.base import ModelBackend


def load_config(config_path: str = "config.yaml") -> dict:
    """Load configuration from YAML file."""
    path = Path(config_path)
    if not path.exists():
        print(f"Warning: Config file '{config_path}' not found, using defaults.")
        return {
            "model": {"name": "gpt2", "device": "auto"},
            "extraction": {"layers": "all", "components": ["residual_post", "mlp_out", "attn_out", "attn_patterns"]},
            "output": {"save_dir": "outputs"},
        }
    with open(path) as f:
        return yaml.safe_load(f)


def extract(
    prompt: str,
    backend: ModelBackend,
    layers: Optional[list[int]] = None,
    components: Optional[list[str]] = None,
) -> dict[str, torch.Tensor | list[str]]:
    """Extract activations from a loaded model backend.

    Args:
        prompt: Input text to process.
        backend: A loaded ModelBackend instance.
        layers: Which layers to extract. None means all.
        components: Which components to extract. None means all.

    Returns:
        Dict with activation tensors and token list.
    """
    if not backend.is_loaded:
        raise RuntimeError("Backend model is not loaded. Call backend.load_model() first.")
    return backend.extract_activations(prompt, layers=layers, components=components)


def save_activations(
    activations: dict[str, torch.Tensor | list[str]],
    save_dir: str,
    prompt: str,
    model_name: str,
) -> Path:
    """Save extracted activations as a .pt file.

    Args:
        activations: Output from extract().
        save_dir: Directory to save into.
        prompt: The prompt used (for filename).
        model_name: Model identifier (for filename).

    Returns:
        Path to the saved file.
    """
    out_dir = Path(save_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Create a safe filename from prompt
    safe_prompt = prompt[:40].replace(" ", "_").replace("/", "_")
    safe_prompt = "".join(c for c in safe_prompt if c.isalnum() or c == "_")
    filename = f"{model_name}_{safe_prompt}.pt"
    filepath = out_dir / filename

    # Convert to saveable format (move tensors to CPU)
    save_data = {}
    for key, value in activations.items():
        if isinstance(value, torch.Tensor):
            save_data[key] = value.cpu()
        else:
            save_data[key] = value

    torch.save(save_data, filepath)
    return filepath


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract model activations")
    parser.add_argument("--prompt", type=str, required=True, help="Input prompt to analyze")
    parser.add_argument("--model", type=str, default=None, help="Model name (overrides config)")
    parser.add_argument("--device", type=str, default=None, help="Device (overrides config)")
    parser.add_argument("--config", type=str, default="config.yaml", help="Config file path")
    parser.add_argument("--save-dir", type=str, default=None, help="Output directory (overrides config)")
    args = parser.parse_args()

    config = load_config(args.config)

    model_name = args.model or config["model"]["name"]
    device = args.device or config["model"]["device"]
    save_dir = args.save_dir or config.get("output", {}).get("save_dir", "outputs")

    # Parse layer config
    layer_cfg = config.get("extraction", {}).get("layers", "all")
    layers = None if layer_cfg == "all" else layer_cfg

    components = config.get("extraction", {}).get("components")

    print(f"Model: {model_name}")
    print(f"Device: {device}")
    print(f"Prompt: '{args.prompt}'")
    print(f"Layers: {'all' if layers is None else layers}")
    print(f"Components: {components}")
    print()

    # Load backend
    print("Loading model...")
    backend = get_backend(model_name)
    backend.load_model(device=device)
    info = backend.model_info
    print(f"Loaded: {info['name']} ({info['n_layers']} layers, d_model={info['d_model']}, {info['n_heads']} heads)")
    print()

    # Extract
    print("Extracting activations...")
    activations = extract(args.prompt, backend, layers=layers, components=components)

    # Report shapes
    tokens = activations["tokens"]
    print(f"Tokens ({len(tokens)}): {tokens}")
    print()
    for key, value in activations.items():
        if isinstance(value, torch.Tensor):
            print(f"  {key}: {list(value.shape)}")

    # Save
    filepath = save_activations(activations, save_dir, args.prompt, model_name)
    print(f"\nSaved to: {filepath}")


if __name__ == "__main__":
    main()
