from abc import ABC, abstractmethod
from typing import Optional

import torch


class ModelBackend(ABC):
    """Abstract base class -- all model adapters must implement this."""

    @abstractmethod
    def load_model(self, device: str) -> None:
        """Load model and tokenizer onto device."""
        pass

    @abstractmethod
    def extract_activations(
        self,
        prompt: str,
        layers: Optional[list[int]] = None,
        components: Optional[list[str]] = None,
    ) -> dict[str, torch.Tensor | list[str]]:
        """Run prompt through model, return activations.

        Args:
            prompt: Input text to process.
            layers: Which layers to extract from. None means all layers.
            components: Which components to extract. None means all available.
                Valid components: "residual_post", "mlp_out", "attn_out", "attn_patterns".

        Returns:
            Dict with keys:
                "residual_post": Tensor [n_layers, seq_len, d_model]
                "mlp_out": Tensor [n_layers, seq_len, d_model]
                "attn_out": Tensor [n_layers, seq_len, d_model]
                "attn_patterns": Tensor [n_layers, n_heads, seq_len, seq_len]
                "tokens": List[str] -- tokenized input for labeling
        """
        pass

    @property
    @abstractmethod
    def model_info(self) -> dict[str, int | str]:
        """Return model metadata.

        Returns:
            {"n_layers": int, "d_model": int, "n_heads": int, "name": str}
        """
        pass

    @property
    @abstractmethod
    def is_loaded(self) -> bool:
        """Whether the model has been loaded."""
        ...
