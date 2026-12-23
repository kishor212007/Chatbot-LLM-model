"""Brain + hands: LLM (Gemini / Anthropic / OpenAI), tools from RAG / skills / MCP, wrapped in an AutoGen agent."""
import json
import os
import shutil
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo

from autogen_agentchat.agents import AssistantAgent
from autogen_core.models import ModelFamily, ModelInfo
from autogen_ext.tools.mcp import StdioServerParams, mcp_server_tools

from rag import search_docs
from skills import skills_index, use_skill

BASE = Path(__file__).parent
WORKSPACE = BASE / "workspace"
MODELS_FILE = BASE / "models.json"

PROVIDER_ENV_KEYS = {
    "gemini": "GEMINI_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
    "openai": "OPENAI_API_KEY",
}

SYSTEM = """You are AutoGen AI, a helpful assistant.
Tools: search_docs (the user's knowledge base), use_skill (load a skill's instructions),
and file tools limited to the workspace folder.
Use search_docs when a question may relate to the user's documents.
Before a task covered by a skill, call use_skill first.
Available skills:
{skills}
Be concise and clear."""

def get_current_time() -> str:
    """Get the current date and time in India (IST)."""
    return datetime.now(ZoneInfo("Asia/Kolkata")).strftime("%I:%M %p, %d %B %Y")

    
class ModelConfigError(RuntimeError):
    """Raised when a requested model is unknown or missing its provider API key."""


def load_models() -> list[dict]:
    if not MODELS_FILE.exists():
        return []
    data = json.loads(MODELS_FILE.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError("models.json must contain a JSON array of model objects.")
    return data


def is_provider_available(provider: str) -> bool:
    env_key = PROVIDER_ENV_KEYS.get(provider.lower())
    if not env_key:
        return False
    return bool((os.getenv(env_key) or "").strip())


def get_models_status() -> list[dict]:
    return [
        {
            "id": m["id"],
            "label": m["label"],
            "provider": m["provider"],
            "available": is_provider_available(m["provider"]),
        }
        for m in load_models()
    ]


def resolve_model(model_id: str | None) -> dict:
    models = load_models()
    if not models:
        raise ModelConfigError("No models configured in models.json.")

    if not model_id:
        # Default = first available model, preferring Gemini.
        for preferred in ("gemini", None):
            for m in models:
                if (preferred is None or m["provider"] == preferred) and is_provider_available(m["provider"]):
                    return m
        first = models[0]
        env_key = PROVIDER_ENV_KEYS.get(first["provider"], "API_KEY")
        raise ModelConfigError(f"Add {env_key} to .env to use this model.")

    for m in models:
        if m["id"] == model_id:
            if not is_provider_available(m["provider"]):
                env_key = PROVIDER_ENV_KEYS.get(m["provider"], "API_KEY")
                raise ModelConfigError(f"Add {env_key} to .env to use {m['label']}.")
            return m

    raise ModelConfigError(f"Unknown model '{model_id}'. Check models.json.")


async def load_mcp_tools():
    """MCP layer: filesystem server over the workspace folder (needs Node.js)."""
    WORKSPACE.mkdir(exist_ok=True)
    npx = shutil.which("npx")
    if not npx:
        print("[mcp] npx not found - install Node.js. Continuing without MCP tools.")
        return []
    try:
        params = StdioServerParams(
            command=npx,
            args=["-y", "@modelcontextprotocol/server-filesystem", str(WORKSPACE)],
            read_timeout_seconds=60,
        )
        tools = await mcp_server_tools(params)
        print(f"[mcp] loaded {len(tools)} tools")
        return tools
    except Exception as e:
        print(f"[mcp] failed: {e}. Continuing without MCP tools.")
        return []


def _info(vision: bool = True) -> ModelInfo:
    return ModelInfo(
        vision=vision,
        function_calling=True,
        json_output=False,
        structured_output=False,
        family=ModelFamily.UNKNOWN,
    )


def _attach_gemini_thought_signatures(client) -> None:
    """Preserve Gemini 3+ tool-call extra_content (thought_signature) across turns."""
    completions = client._client.chat.completions
    orig_create = completions.create
    sigs: dict[str, dict] = {}

    def _record_tool_calls(tool_calls) -> None:
        if not tool_calls:
            return
        for tc in tool_calls:
            tc_id = getattr(tc, "id", None)
            extra = getattr(tc, "model_extra", None) or {}
            extra_content = extra.get("extra_content")
            if tc_id and extra_content:
                sigs[tc_id] = extra_content

    class _TrackedStream:
        def __init__(self, inner):
            self._inner = inner

        def __aiter__(self):
            return self

        async def __anext__(self):
            chunk = await self._inner.__anext__()
            for choice in getattr(chunk, "choices", None) or ():
                delta = getattr(choice, "delta", None)
                if delta is not None:
                    _record_tool_calls(getattr(delta, "tool_calls", None))
            return chunk

        async def close(self):
            if hasattr(self._inner, "close"):
                await self._inner.close()

    async def create_with_sigs(*args, **kwargs):
        messages = kwargs.get("messages")
        if messages and sigs:
            for msg in messages:
                if isinstance(msg, dict) and msg.get("role") == "assistant":
                    for tc in msg.get("tool_calls") or ():
                        if isinstance(tc, dict) and "extra_content" not in tc:
                            sig = sigs.get(tc.get("id"))
                            if sig is not None:
                                tc["extra_content"] = sig

        resp = await orig_create(*args, **kwargs)
        if kwargs.get("stream"):
            return _TrackedStream(resp)
        for choice in getattr(resp, "choices", None) or ():
            msg = getattr(choice, "message", None)
            if msg is not None:
                _record_tool_calls(getattr(msg, "tool_calls", None))
        return resp

    completions.create = create_with_sigs


def build_client(provider: str, model: str, vision: bool = True):
    provider = provider.lower()

    if provider == "gemini":
        from autogen_ext.models.openai import OpenAIChatCompletionClient

        key = (os.getenv("GEMINI_API_KEY") or "").strip()
        if not key:
            raise ModelConfigError("Add GEMINI_API_KEY to .env to use this model.")
        client = OpenAIChatCompletionClient(
            model=model,
            base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
            api_key=key,
            model_info=_info(vision=vision),
        )
        _attach_gemini_thought_signatures(client)
        return client

    if provider == "openai":
        from autogen_ext.models.openai import OpenAIChatCompletionClient

        key = (os.getenv("OPENAI_API_KEY") or "").strip()
        if not key:
            raise ModelConfigError("Add OPENAI_API_KEY to .env to use this model.")
        return OpenAIChatCompletionClient(
            model=model,
            api_key=key,
            model_info=_info(vision=vision),
        )

    if provider == "anthropic":
        from anthropic.resources.messages import AsyncMessages
        from autogen_ext.models.anthropic import AnthropicChatCompletionClient

        # Newer anthropic SDK rejects 'temperature', which autogen-ext sends. Drop it.
        if not getattr(AsyncMessages.create, "_no_temp", False):
            _orig = AsyncMessages.create

            async def _create_no_temp(self, *args, **kwargs):
                kwargs.pop("temperature", None)
                return await _orig(self, *args, **kwargs)

            _create_no_temp._no_temp = True
            AsyncMessages.create = _create_no_temp

        key = (os.getenv("ANTHROPIC_API_KEY") or "").strip()
        if not key:
            raise ModelConfigError("Add ANTHROPIC_API_KEY to .env to use this model.")
        return AnthropicChatCompletionClient(
            model=model,
            api_key=key,
            model_info=_info(vision=vision),
        )

    raise ModelConfigError(f"Unknown provider '{provider}'. Use gemini, anthropic, or openai.")


def build_agent(mcp_tools, provider: str, model: str, vision: bool = True) -> AssistantAgent:
    return AssistantAgent(
        name="autogen_ai",
        model_client=build_client(provider, model, vision=vision),
        tools=[search_docs, use_skill, get_current_time, *mcp_tools],
        system_message=SYSTEM.format(skills=skills_index()),
        model_client_stream=True,
        reflect_on_tool_use=True,
    )


def format_provider_error(exc: Exception, provider: str | None = None) -> str:
    """Turn SDK/HTTP provider errors into concise, user-readable messages without leaking secrets."""
    status = getattr(exc, "status_code", None)
    raw = str(exc)
    low = raw.lower()
    env_key = PROVIDER_ENV_KEYS.get((provider or "").lower(), "API_KEY")

    if status == 401 or any(tok in low for tok in ("401", "invalid_api_key", "api_key_invalid", "incorrect api key", "authentication_error", "unauthorized")):
        return f"Invalid API key (401). Please verify {env_key} in your .env file."

    if "credit balance" in low or "billing" in low or status == 402:
        return f"Billing error ({status or 400}): Your {provider or 'provider'} credit balance is too low or billing is not active."

    if "insufficient_quota" in low:
        return f"Quota exceeded (429): Check your {provider or 'provider'} plan and billing details."

    if status == 429 or any(tok in low for tok in ("429", "rate limit", "rate_limit", "resource_exhausted", "too many requests")):
        return "Rate limit reached (429). Please wait a moment and try again."

    if status == 404 or any(tok in low for tok in ("not_found", "model_not_found", "does not exist")):
        return "Model not found (404). Update the model ID in models.json from the provider's docs."

    if status == 400:
        return f"Bad request (400): {raw}"

    return f"{type(exc).__name__}: {raw}"
