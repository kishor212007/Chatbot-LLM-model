"""AutoGen AI - web server. Run: python app.py"""
import json
import os
from contextlib import asynccontextmanager
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

import uvicorn  # noqa: E402
from autogen_agentchat.messages import (  # noqa: E402
    ModelClientStreamingChunkEvent,
    TextMessage,
    ToolCallExecutionEvent,
    ToolCallRequestEvent,
)
from fastapi import FastAPI, File, UploadFile  # noqa: E402
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse  # noqa: E402
from pydantic import BaseModel  # noqa: E402

import rag  # noqa: E402
from agent_core import (  # noqa: E402
    ModelConfigError,
    build_agent,
    format_provider_error,
    get_models_status,
    load_mcp_tools,
    resolve_model,
)

BASE = Path(__file__).parent
state: dict = {"mcp": [], "agents": {}}


async def _close_agents():
    agents = state.get("agents", {})
    for agent in list(agents.values()):
        client = getattr(agent, "_model_client", None)
        if client and hasattr(client, "close"):
            try:
                await client.close()
            except Exception:
                pass
    agents.clear()


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        print(f"[rag] indexed {rag.ingest_all()} chunks")
    except Exception as e:
        print(f"[rag] startup indexing failed: {e}")
    state["mcp"] = await load_mcp_tools()
    state["agents"] = {}
    yield
    await _close_agents()


app = FastAPI(lifespan=lifespan)


class Chat(BaseModel):
    message: str
    model_id: str | None = None


def sse(obj: dict) -> str:
    return f"data: {json.dumps(obj)}\n\n"


@app.get("/")
async def index():
    return FileResponse(BASE / "static" / "index.html")


@app.get("/api/models")
async def models():
    return get_models_status()


@app.post("/api/chat")
async def chat(req: Chat):
    async def gen():
        try:
            spec = resolve_model(req.model_id)
        except ModelConfigError as e:
            yield sse({"type": "error", "text": str(e)})
            yield sse({"type": "done"})
            return

        agents = state.setdefault("agents", {})
        agent = agents.get(spec["id"])
        if agent is None:
            try:
                agent = build_agent(
                    state.get("mcp", []),
                    provider=spec["provider"],
                    model=spec["model"],
                    vision=spec.get("vision", True),
                )
                agents[spec["id"]] = agent
            except Exception as e:
                yield sse({"type": "error", "text": format_provider_error(e, spec["provider"])})
                yield sse({"type": "done"})
                return

        try:
            streamed = ""
            tool_out = ""
            async for ev in agent.run_stream(task=req.message):
                if isinstance(ev, ModelClientStreamingChunkEvent):
                    chunk = ev.content if isinstance(ev.content, str) else str(ev.content)
                    streamed += chunk
                    yield sse({"type": "text", "text": chunk})
                elif isinstance(ev, TextMessage) and ev.source != "user":
                    text = ev.content if isinstance(ev.content, str) else str(ev.content)
                    if text and text not in streamed:
                        streamed += text
                        yield sse({"type": "text", "text": text})
                elif isinstance(ev, ToolCallRequestEvent):
                    for call in ev.content:
                        yield sse({"type": "tool", "name": call.name})
                elif isinstance(ev, ToolCallExecutionEvent):
                    parts = [r.content for r in ev.content if getattr(r, "content", None)]
                    if parts:
                        tool_out = "\n".join(str(p) for p in parts)
            if not streamed.strip() and tool_out.strip():
                yield sse({"type": "text", "text": "Tool result:\n" + tool_out})
            elif not streamed.strip() and not tool_out.strip():
                yield sse({"type": "error", "text": "The model returned no text. Try another model."})
        except Exception as e:
            yield sse({"type": "error", "text": format_provider_error(e, spec["provider"])})
        yield sse({"type": "done"})

    return StreamingResponse(gen(), media_type="text/event-stream")


@app.post("/api/reset")
async def reset():
    await _close_agents()
    return {"ok": True}


@app.post("/api/upload")
async def upload(file: UploadFile = File(...)):
    name = Path(file.filename or "").name
    if Path(name).suffix.lower() not in {".txt", ".md"}:
        return JSONResponse({"error": "Only .txt and .md files are supported."}, status_code=400)
    try:
        dest = rag.DOCS_DIR / name
        dest.write_bytes(await file.read())
        return {"file": name, "chunks": rag.ingest_file(dest)}
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=int(os.getenv("PORT", "8000")))
