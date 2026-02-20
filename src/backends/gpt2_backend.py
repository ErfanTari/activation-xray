from typing import Optional

import torch

from src.backends.base import ModelBackend

# Component name -> TransformerLens cache key
_CACHE_KEYS = {
    "residual_post": "resid_post",
    "mlp_out": "mlp_out",
    "attn_out": "attn_out",
    "attn_patterns": "pattern",
}

ALL_COMPONENTS = list(_CACHE_KEYS.keys())


class GPT2Backend(ModelBackend):
    """GPT-2 Small adapter using TransformerLens HookedTransformer."""

    def __init__(self) -> None:
        self._model = None
        self._device: str = "cpu"

    def load_model(self, device: str = "auto") -> None:
        """Load GPT-2 Small onto the specified device.

        Args:
            device: One of "auto", "cpu", "cuda", "mps".
                    "auto" picks the best available device.
        """
        try:
            from transformer_lens import HookedTransformer
        except ImportError:
            raise ImportError(
                "transformer-lens is required for the GPT-2 backend. "
                "Install it with: pip install transformer-lens"
            )

        resolved_device = self._resolve_device(device)
        self._device = resolved_device

        self._model = HookedTransformer.from_pretrained(
            "gpt2",
            device=resolved_device,
        )

    def extract_activations(
        self,
        prompt: str,
        layers: Optional[list[int]] = None,
        components: Optional[list[str]] = None,
    ) -> dict[str, torch.Tensor | list[str]]:
        """Extract activations from GPT-2 for the given prompt.

        Args:
            prompt: Input text to process.
            layers: Which layers to extract. None means all 12 layers.
            components: Which components to extract. None means all.

        Returns:
            Dict mapping component names to tensors, plus "tokens" key.
        """
        if self._model is None:
            raise RuntimeError("Model not loaded. Call load_model() first.")

        components = components or ALL_COMPONENTS
        n_layers = self._model.cfg.n_layers
        layer_indices = layers if layers is not None else list(range(n_layers))

        for idx in layer_indices:
            if idx < 0 or idx >= n_layers:
                raise ValueError(
                    f"Layer {idx} out of range. Model has {n_layers} layers (0-{n_layers - 1})."
                )

        # Run forward pass with cache
        with torch.no_grad():
            _, cache = self._model.run_with_cache(prompt)

        tokens = self._model.to_str_tokens(prompt)

        result: dict[str, torch.Tensor | list[str]] = {"tokens": tokens}

        for component in components:
            if component not in _CACHE_KEYS:
                raise ValueError(
                    f"Unknown component '{component}'. "
                    f"Valid components: {ALL_COMPONENTS}"
                )

            cache_key = _CACHE_KEYS[component]
            layer_tensors = []

            for layer_idx in layer_indices:
                tensor = cache[cache_key, layer_idx]  # [batch, seq, d] or [batch, heads, seq, seq]
                layer_tensors.append(tensor.squeeze(0))  # Remove batch dim

            result[component] = torch.stack(layer_tensors)  # [n_layers, ...]

        return result

    @property
    def model_info(self) -> dict[str, int | str]:
        if self._model is None:
            return {"n_layers": 12, "d_model": 768, "n_heads": 12, "name": "gpt2"}
        cfg = self._model.cfg
        return {
            "n_layers": cfg.n_layers,
            "d_model": cfg.d_model,
            "n_heads": cfg.n_heads,
            "name": "gpt2",
        }

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    @staticmethod
    def _resolve_device(device: str) -> str:
        """Resolve 'auto' to the best available device."""
        if device != "auto":
            return device
        if torch.cuda.is_available():
            return "cuda"
        if torch.backends.mps.is_available():
            return "mps"
        return "cpu"
