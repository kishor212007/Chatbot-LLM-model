"""Factory to obtain a provider implementation based on name.

Usage:
    from providers import get_provider
    provider = get_provider('openai')
    client = provider.get_client(model_id, vision=True)
"""

from .base import BaseProvider
from .openai_provider import OpenAIProvider
from .anthropic_provider import AnthropicProvider
from .gemini_provider import GeminiProvider
from .ollama_provider import OllamaProvider


def get_provider(name: str) -> BaseProvider:
    """Return an instance of the concrete provider class.

    Args:
        name: Provider identifier – ``openai``, ``anthropic``, ``gemini`` or ``ollama``.
    """
    name = name.lower()
    if name == "openai":
        return OpenAIProvider()
    if name == "anthropic":
        return AnthropicProvider()
    if name == "gemini":
        return GeminiProvider()
    if name == "ollama":
        return OllamaProvider()
    raise ValueError(f"Unknown provider '{name}'. Expected one of openai, anthropic, gemini, ollama.")
