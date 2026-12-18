from .base import Completion, Provider, ProviderError
from .mock import MockProvider
from .openai_compat import OpenAICompatibleProvider

__all__ = ["Completion", "Provider", "ProviderError", "MockProvider", "OpenAICompatibleProvider", "build_provider"]


def build_provider(cfg):
    import os

    if cfg.provider == "mock":
        return MockProvider(cfg.name)
    if cfg.provider in ("ollama", "fireworks", "openai", "openai_compatible", "litellm"):
        key = os.getenv(cfg.api_key_env) if cfg.api_key_env else None
        return OpenAICompatibleProvider(cfg.base_url, cfg.model, key)
    raise ValueError(f"unknown provider '{cfg.provider}'")
