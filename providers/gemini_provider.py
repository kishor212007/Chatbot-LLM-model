import os
from typing import Any, List, Dict

from autogen_ext.models.openai import OpenAIChatCompletionClient
from .base import BaseProvider
from agent_core import _info

class GeminiProvider(BaseProvider):
    """Google Gemini provider adapter (via OpenAI‑compatible endpoint)."""

    async def list_models(self) -> List[Dict[str, Any]]:
        # Models are defined in models.json; Gemini dynamic discovery not needed.
        return []

    async def test_connection(self) -> bool:
        key = (os.getenv("GEMINI_API_KEY") or "").strip()
        return bool(key)

    def get_client(self, model: str, vision: bool = True) -> Any:
        key = (os.getenv("GEMINI_API_KEY") or "").strip()
        if not key:
            raise RuntimeError("Gemini API key not configured.")
        return OpenAIChatCompletionClient(
            model=model,
            base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
            api_key=key,
            model_info=_info(vision=vision),
        )

    @property
    def supports_vision(self) -> bool:
        # Gemini 1.5+ models support vision.
        return True
