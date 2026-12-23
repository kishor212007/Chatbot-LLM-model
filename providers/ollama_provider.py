import os
import json
from typing import Any, List, Dict

import httpx
from .base import BaseProvider
from agent_core import _info


class OllamaClient:
    """Very small wrapper that mimics the async ``acreate`` method of the OpenAI client.
    It streams the response from Ollama's ``/api/chat`` endpoint and yields objects
    with a ``choices`` attribute so that AutoGen can treat them like normal OpenAI
    chunks.
    """

    def __init__(self, base_url: str, model: str, vision: bool = False):
        self.base_url = base_url.rstrip('/')
        self.model = model
        self.vision = vision

    async def acreate(self, messages: List[Dict[str, Any]], stream: bool = True, **kwargs) -> Any:
        payload = {
            "model": self.model,
            "messages": messages,
            "stream": stream,
        }
        async with httpx.AsyncClient(timeout=60.0) as client:
            async with client.stream("POST", f"{self.base_url}/api/chat", json=payload) as resp:
                async for line in resp.aiter_lines():
                    if not line:
                        continue
                    try:
                        data = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    # Ollama returns ``message`` with ``content``
                    content = data.get("message", {}).get("content", "")
                    # Create a minimal OpenAI‑style chunk
                    class _Message:
                        def __init__(self, content):
                            self.content = content

                    class _Choice:
                        def __init__(self, message):
                            self.message = message

                    class _Chunk:
                        def __init__(self, content):
                            self.choices = [_Choice(_Message(content))]

                    yield _Chunk(content)


class OllamaProvider(BaseProvider):
    """Ollama (local) provider adapter.

    It discovers locally installed models via ``/api/tags`` and streams chat using
    the ``OllamaClient`` defined above.
    """

    async def list_models(self) -> List[Dict[str, Any]]:
        base = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip('/')
        try:
            async with httpx.AsyncClient(timeout=10.0) as client:
                resp = await client.get(f"{base}/api/tags")
                resp.raise_for_status()
                data = resp.json()
        except Exception:
            return []
        models = []
        for m in data.get("models", []):
            models.append({
                "id": f"ollama-{m.get('name')}",
                "label": f"Ollama – {m.get('name')}",
                "provider": "ollama",
                "model": m.get("name"),
            })
        return models

    async def test_connection(self) -> bool:
        base = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip('/')
        try:
            async with httpx.AsyncClient(timeout=5.0) as client:
                resp = await client.get(f"{base}/api/version")
                resp.raise_for_status()
            return True
        except Exception:
            return False

    def get_client(self, model: str, vision: bool = False) -> Any:
        base = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
        if not base:
            raise RuntimeError("OLLAMA_BASE_URL not configured in .env")
        return OllamaClient(base_url=base, model=model, vision=vision)

    @property
    def supports_vision(self) -> bool:
        # Ollama models typically do not support vision out of the box.
        return False
