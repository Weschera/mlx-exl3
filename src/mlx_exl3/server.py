"""OpenAI-compatible FastAPI HTTP server for mlx-exl3 (ready for Hermes Agent)."""

from __future__ import annotations

import asyncio
import json
import time
from typing import Any, AsyncIterator
import uuid

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
import mlx.core as mx
from mlx_lm import stream_generate
from mlx_lm.sample_utils import make_sampler
from pydantic import BaseModel, Field

from .speculative import resolve_speculative_mode, stream_generate_speculative


class ChatMessage(BaseModel):
    role: str
    content: str | list[dict[str, Any]] | None = ""


class ChatCompletionRequest(BaseModel):
    model_config = {"extra": "ignore"}

    model: str = "exl3"
    messages: list[ChatMessage]
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    top_p: float = Field(default=0.95, ge=0.0, le=1.0)
    max_tokens: int | None = Field(default=None, ge=1, le=131072)
    max_completion_tokens: int | None = Field(default=None, ge=1, le=131072)
    stream: bool = False
    stream_options: dict[str, Any] | None = None
    stop: str | list[str] | None = None

    def resolved_max_tokens(self) -> int:
        if self.max_completion_tokens is not None:
            return self.max_completion_tokens
        return self.max_tokens if self.max_tokens is not None else 1024


class CompletionRequest(BaseModel):
    model_config = {"extra": "ignore"}

    model: str = "exl3"
    prompt: str
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    top_p: float = Field(default=0.95, ge=0.0, le=1.0)
    max_tokens: int = Field(default=512, ge=1, le=131072)
    stream: bool = False
    stop: str | list[str] | None = None


def _normalize_content(content: str | list[dict[str, Any]] | None) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    parts: list[str] = []
    for item in content:
        if isinstance(item, dict) and item.get("type") == "text":
            parts.append(str(item.get("text", "")))
    return "".join(parts)


def _format_chat_prompt(tokenizer: Any, messages: list[ChatMessage]) -> str:
    msg_dicts = [{"role": m.role, "content": _normalize_content(m.content)} for m in messages]
    if hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
        return tokenizer.apply_chat_template(
            msg_dicts,
            tokenize=False,
            add_generation_prompt=True,
        )
    lines = [f"{m['role']}: {m['content']}" for m in msg_dicts]
    lines.append("assistant:")
    return "\n".join(lines)


def _normalize_stop(stop: str | list[str] | None) -> list[str]:
    if stop is None:
        return []
    return [stop] if isinstance(stop, str) else list(stop)


def create_app(
    model: Any,
    tokenizer: Any,
    *,
    model_id: str = "mlx-exl3",
    generator_fn: Any = None,
    speculative_mode: str = "none",
    num_draft_tokens: int = 3,
    draft_model: Any = None,
) -> FastAPI:
    """Create a FastAPI OpenAI-compatible server wrapping an MLX EXL3 model."""
    app = FastAPI(title="mlx-exl3 OpenAI Server", version="0.1.0")
    gpu_lock = asyncio.Lock()
    resolved_spec = (
        "none"
        if generator_fn is not None
        else resolve_speculative_mode(model, mode=speculative_mode, draft_model=draft_model)
    )
    gen_fn = generator_fn or stream_generate
    created_ts = int(time.time())

    def _run_stream(prompt: str, max_tokens: int, temperature: float, top_p: float):
        if resolved_spec != "none" and generator_fn is None:
            return stream_generate_speculative(
                model,
                tokenizer,
                prompt=prompt,
                max_tokens=max_tokens,
                temp=temperature,
                top_p=top_p,
                mode=resolved_spec,
                num_draft_tokens=num_draft_tokens,
                draft_model=draft_model,
            )
        sampler = make_sampler(temp=temperature, top_p=top_p)
        return gen_fn(
            model,
            tokenizer,
            prompt=prompt,
            max_tokens=max_tokens,
            sampler=sampler,
        )

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "model": model_id,
            "speculative": resolved_spec,
            "device": mx.device_info().get("device_name", "Apple Silicon"),
        }

    @app.get("/v1/models")
    async def list_models() -> dict[str, Any]:
        return {
            "object": "list",
            "data": [
                {
                    "id": model_id,
                    "object": "model",
                    "created": created_ts,
                    "owned_by": "mlx-exl3",
                }
            ],
        }

    @app.post("/v1/chat/completions")
    async def chat_completions(req: ChatCompletionRequest):
        if not req.messages:
            raise HTTPException(status_code=400, detail="messages must not be empty")

        prompt = _format_chat_prompt(tokenizer, req.messages)
        stops = _normalize_stop(req.stop)
        max_tokens = req.resolved_max_tokens()
        include_usage = bool((req.stream_options or {}).get("include_usage", False))
        completion_id = f"chatcmpl-{uuid.uuid4().hex[:16]}"
        ts = int(time.time())

        if req.stream:
            async def event_stream() -> AsyncIterator[str]:
                async with gpu_lock:
                    accumulated = ""
                    finish_reason = "stop"
                    prompt_tokens = 0
                    gen_tokens = 0
                    first_chunk = True
                    for resp in _run_stream(
                        prompt,
                        max_tokens=max_tokens,
                        temperature=req.temperature,
                        top_p=req.top_p,
                    ):
                        chunk_text = resp.text
                        prompt_tokens = getattr(resp, "prompt_tokens", prompt_tokens)
                        gen_tokens = getattr(resp, "generation_tokens", gen_tokens + 1)
                        accumulated += chunk_text
                        hit_stop = False
                        for s in stops:
                            if s and s in accumulated:
                                hit_stop = True
                                break
                        if hit_stop:
                            finish_reason = "stop"
                            break
                        if resp.finish_reason is not None:
                            finish_reason = resp.finish_reason

                        delta: dict[str, Any] = {"content": chunk_text}
                        if first_chunk:
                            delta["role"] = "assistant"
                            first_chunk = False
                        payload = {
                            "id": completion_id,
                            "object": "chat.completion.chunk",
                            "created": ts,
                            "model": req.model or model_id,
                            "choices": [
                                {
                                    "index": 0,
                                    "delta": delta,
                                    "finish_reason": None,
                                }
                            ],
                        }
                        yield f"data: {json.dumps(payload)}\n\n"
                        await asyncio.sleep(0)

                    final_payload: dict[str, Any] = {
                        "id": completion_id,
                        "object": "chat.completion.chunk",
                        "created": ts,
                        "model": req.model or model_id,
                        "choices": [
                            {
                                "index": 0,
                                "delta": {},
                                "finish_reason": finish_reason,
                            }
                        ],
                    }
                    if include_usage:
                        final_payload["usage"] = {
                            "prompt_tokens": prompt_tokens,
                            "completion_tokens": gen_tokens,
                            "total_tokens": prompt_tokens + gen_tokens,
                        }
                    yield f"data: {json.dumps(final_payload)}\n\n"
                    yield "data: [DONE]\n\n"

            return StreamingResponse(event_stream(), media_type="text/event-stream")

        async with gpu_lock:
            text_parts: list[str] = []
            prompt_tokens = 0
            gen_tokens = 0
            finish_reason = "stop"
            for resp in _run_stream(
                prompt,
                max_tokens=max_tokens,
                temperature=req.temperature,
                top_p=req.top_p,
            ):
                text_parts.append(resp.text)
                prompt_tokens = getattr(resp, "prompt_tokens", prompt_tokens)
                gen_tokens = getattr(resp, "generation_tokens", gen_tokens + 1)
                if resp.finish_reason is not None:
                    finish_reason = resp.finish_reason
                joined = "".join(text_parts)
                stopped = False
                for s in stops:
                    if s and s in joined:
                        idx = joined.index(s)
                        text_parts = [joined[:idx]]
                        finish_reason = "stop"
                        stopped = True
                        break
                if stopped:
                    break

        return {
            "id": completion_id,
            "object": "chat.completion",
            "created": ts,
            "model": req.model or model_id,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": "".join(text_parts)},
                    "finish_reason": finish_reason,
                }
            ],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": gen_tokens,
                "total_tokens": prompt_tokens + gen_tokens,
            },
        }

    @app.post("/v1/completions")
    async def completions(req: CompletionRequest):
        stops = _normalize_stop(req.stop)
        completion_id = f"cmpl-{uuid.uuid4().hex[:16]}"
        ts = int(time.time())

        if req.stream:
            async def text_stream() -> AsyncIterator[str]:
                async with gpu_lock:
                    accumulated = ""
                    finish_reason = "stop"
                    for resp in _run_stream(
                        req.prompt,
                        max_tokens=req.max_tokens,
                        temperature=req.temperature,
                        top_p=req.top_p,
                    ):
                        chunk_text = resp.text
                        accumulated += chunk_text
                        if any(s and s in accumulated for s in stops):
                            finish_reason = "stop"
                            break
                        if resp.finish_reason is not None:
                            finish_reason = resp.finish_reason
                        payload = {
                            "id": completion_id,
                            "object": "text_completion",
                            "created": ts,
                            "model": req.model or model_id,
                            "choices": [
                                {
                                    "index": 0,
                                    "text": chunk_text,
                                    "finish_reason": None,
                                }
                            ],
                        }
                        yield f"data: {json.dumps(payload)}\n\n"
                        await asyncio.sleep(0)

                    final_payload = {
                        "id": completion_id,
                        "object": "text_completion",
                        "created": ts,
                        "model": req.model or model_id,
                        "choices": [
                            {
                                "index": 0,
                                "text": "",
                                "finish_reason": finish_reason,
                            }
                        ],
                    }
                    yield f"data: {json.dumps(final_payload)}\n\n"
                    yield "data: [DONE]\n\n"

            return StreamingResponse(text_stream(), media_type="text/event-stream")

        async with gpu_lock:
            text_parts: list[str] = []
            prompt_tokens = 0
            gen_tokens = 0
            finish_reason = "stop"
            for resp in _run_stream(
                req.prompt,
                max_tokens=req.max_tokens,
                temperature=req.temperature,
                top_p=req.top_p,
            ):
                text_parts.append(resp.text)
                prompt_tokens = getattr(resp, "prompt_tokens", prompt_tokens)
                gen_tokens = getattr(resp, "generation_tokens", gen_tokens + 1)
                if resp.finish_reason is not None:
                    finish_reason = resp.finish_reason
                joined = "".join(text_parts)
                if any(s and s in joined for s in stops):
                    for s in stops:
                        if s and s in joined:
                            text_parts = [joined[: joined.index(s)]]
                            break
                    finish_reason = "stop"
                    break

        return {
            "id": completion_id,
            "object": "text_completion",
            "created": ts,
            "model": req.model or model_id,
            "choices": [
                {
                    "index": 0,
                    "text": "".join(text_parts),
                    "finish_reason": finish_reason,
                }
            ],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": gen_tokens,
                "total_tokens": prompt_tokens + gen_tokens,
            },
        }

    return app
