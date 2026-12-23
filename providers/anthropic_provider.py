import os
from typing import Any, List, Dict

from autogen_ext.models.anthropic import AnthropicChatCompletionClient
from .base import BaseProvider
from agent_core import _info

class AnthropicProvider(BaseProvider):
    """Anthropic / Claude provider adapter."""

    async def list_models(self) -> List[Dict[str, Any]]:
        # Models are defined in models.json; dynamic discovery not supported via API easily.
        return []

    async def test_connection(self) -> bool:
        key = (os.getenv("ANTHROPIC_API_KEY") or "").strip()
        return bool(key)

    def get_client(self, model: str, vision: bool = True) -> Any:
        key = (os.getenv("ANTHROPIC_API_KEY") or "").strip()
        if not key:
            raise RuntimeError("Anthropic API key not configured.")
        # Anthropic client supports vision only on certain models; we expose the flag.
        return AnthropicChatCompletionClient(
            model=model,
            api_key=key,
            model_info=_info(vision=vision),
        )

    @property
    def supports_vision(self) -> bool:
        # Claude 3.1 models have vision support; we conservatively return True.
        return True
