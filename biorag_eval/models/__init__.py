"""Model adapters and factory for BioRAG-Eval.

Adapters are imported lazily inside get_adapter() to avoid hard dependencies
on anthropic/openai/huggingface_hub at import time. This allows the library
to be imported (and tests collected) even when not all SDK packages are installed.
"""

from __future__ import annotations

from biorag_eval import config
from biorag_eval.models.base import ModelAdapter


def get_adapter(model_id: str) -> ModelAdapter:
    """Return the correct ModelAdapter for the given model_id.

    Adapter classes are imported lazily so that the anthropic/openai/
    huggingface_hub packages are only required when their adapter is
    actually instantiated.

    Args:
        model_id: One of the keys in config.MODELS (e.g. 'claude-sonnet-4-6').

    Returns:
        An instantiated ModelAdapter subclass.

    Raises:
        ValueError: If model_id is not recognised.
    """
    if model_id not in config.MODELS:
        raise ValueError(
            f"Unknown model_id '{model_id}'. "
            f"Valid options: {list(config.MODELS.keys())}"
        )

    model_info = config.MODELS[model_id]
    adapter_type = model_info["adapter"]

    if adapter_type == "anthropic":
        from biorag_eval.models.anthropic_adapter import AnthropicAdapter  # noqa: PLC0415
        return AnthropicAdapter(model_id=model_info["model_string"])
    elif adapter_type == "openai":
        from biorag_eval.models.openai_adapter import OpenAIAdapter  # noqa: PLC0415
        return OpenAIAdapter(model_id=model_info["model_string"])
    elif adapter_type == "hf":
        from biorag_eval.models.hf_adapter import HuggingFaceAdapter  # noqa: PLC0415
        return HuggingFaceAdapter(model_id=model_info["model_string"])
    else:
        raise ValueError(f"Unknown adapter type '{adapter_type}' for model '{model_id}'")


__all__ = ["ModelAdapter", "get_adapter"]
