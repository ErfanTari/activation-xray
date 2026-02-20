from src.backends.base import ModelBackend

# Registry of available backends
_BACKENDS: dict[str, type[ModelBackend]] = {}


def _register_defaults() -> None:
    """Lazy-register built-in backends to avoid import-time heavy deps."""
    if _BACKENDS:
        return
    from src.backends.gpt2_backend import GPT2Backend

    _BACKENDS["gpt2"] = GPT2Backend


def get_backend(model_name: str) -> ModelBackend:
    """Get a backend instance by model name.

    Args:
        model_name: Model identifier from config (e.g. "gpt2", "gemma-2-2b").

    Returns:
        An unloaded ModelBackend instance.

    Raises:
        ValueError: If the model name is not recognized.
    """
    _register_defaults()

    if model_name not in _BACKENDS:
        available = ", ".join(sorted(_BACKENDS.keys()))
        raise ValueError(
            f"Unknown model '{model_name}'. Available backends: {available}. "
            f"To add support for a new model, create a backend in src/backends/."
        )
    return _BACKENDS[model_name]()
