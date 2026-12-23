import os
from typing import Any, List, Dict

from autogen_ext.models.openai import OpenAIChatCompletionClient
from .base import BaseProvider
from ..agent_core import _info


class OpenAIProvider(BaseProvider):
    """OpenAI / ChatGPT provider adapter."""

    async def list_models(self) -> List[Dict[str, Any]]:
        # Static list from models.json – we could query OpenAI /v1/models but for now rely on registry
        # This method is called by the backend to expose models; we simply return an empty list here
        # because the dynamic list is handled in app.py via models.json.
        return []

    async def test_connection(self) -> bool:
        key = (os.getenv("OPENAI_API_KEY") or "").strip()
        return bool(key)

    def get_client(self, model: str, vision: bool = True) -> Any:
        key = (os.getenv("OPENAI_API_KEY") or "").strip()
        if not key:
            raise RuntimeError("OpenAI API key not configured.")
        return OpenAIChatCompletionClient(
            model=model,
            api_key=key,
            model_info=_info(vision=vision),
        )

    @property
    def supports_vision(self) -> bool:
        # OpenAI models we expose (gpt-4o) support vision.
        return True
