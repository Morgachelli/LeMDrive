"""OpenAI-compatible HTTP server (the 'wrapper' agents connect to via URL).

Endpoints:
  GET  /health
  GET  /v1/models
  POST /v1/chat/completions   (streaming + non-streaming)
  POST /v1/completions
"""
from __future__ import annotations

import json
import time
import uuid
from typing import AsyncGenerator

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel

from ..engine.config import EngineConfig
from ..engine.engine import LeMDriveEngine

ENGINE: LeMDriveEngine | None = None
MODEL_ID = "lemdrive-model"


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    model: str | None = None
    messages: list[ChatMessage]
    max_tokens: int = 128
    temperature: float | None = None
    top_p: float | None = None
    stream: bool = False


class CompletionRequest(BaseModel):
    model: str | None = None
    prompt: str
    max_tokens: int = 128
    stream: bool = False


def _render_prompt(messages: list[ChatMessage]) -> str:
    """Minimal chat template (role-tagged). Replace with the model's template."""
    parts = []
    for m in messages:
        parts.append(f"<|{m.role}|>\n{m.content}")
    parts.append("<|assistant|>\n")
    return "\n".join(parts)


def create_app(engine: LeMDriveEngine):
    global ENGINE
    ENGINE = engine
    app = FastAPI(title="LeMDrive API", version="0.1.0")

    @app.get("/health")
    def health():
        return {"status": "ok", "loaded": engine._loaded, "device": engine.cfg.device}

    @app.get("/v1/models")
    def models():
        return {"object": "list", "data": [
            {"id": MODEL_ID, "object": "model", "owned_by": "lemdrive"}]}

    def _gen(prompt: str, max_tokens: int):
        return engine.generate(prompt, max_tokens=max_tokens)

    @app.post("/v1/chat/completions")
    def chat(req: ChatRequest):
        if temperature := req.temperature is not None:
            engine.cfg.temperature = req.temperature
        if req.top_p is not None:
            engine.cfg.top_p = req.top_p
        prompt = _render_prompt(req.messages)
        cid = "chatcmpl-" + uuid.uuid4().hex
        if not req.stream:
            r = _gen(prompt, req.max_tokens)
            return JSONResponse({
                "id": cid, "object": "chat.completion",
                "created": int(time.time()), "model": req.model or MODEL_ID,
                "choices": [{"index": 0, "message": {"role": "assistant", "content": r.text},
                             "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 0, "completion_tokens": r.tokens,
                          "total_tokens": r.tokens},
            })

        def stream() -> AsyncGenerator[str, None]:
            yield f"data: {json.dumps({'id': cid, 'object': 'chat.completion.chunk', 'choices': [{'index': 0, 'delta': {'role': 'assistant'}, 'finish_reason': None}]})}\n\n"
            r = _gen(prompt, req.max_tokens)
            # MVP: emit the full text as one chunk (real token streaming is a TODO)
            yield f"data: {json.dumps({'id': cid, 'object': 'chat.completion.chunk', 'choices': [{'index': 0, 'delta': {'content': r.text}, 'finish_reason': None}]})}\n\n"
            yield f"data: {json.dumps({'id': cid, 'object': 'chat.completion.chunk', 'choices': [{'index': 0, 'delta': {}, 'finish_reason': 'stop'}]})}\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(stream(), media_type="text/event-stream")

    @app.post("/v1/completions")
    def completions(req: CompletionRequest):
        r = _gen(req.prompt, req.max_tokens)
        return JSONResponse({
            "id": "cmpl-" + uuid.uuid4().hex, "object": "text_completion",
            "created": int(time.time()), "model": req.model or MODEL_ID,
            "choices": [{"index": 0, "text": r.text, "finish_reason": "stop"}],
        })

    return app