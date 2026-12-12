"""OpenAI-compatible FastAPI HTTP server for mlx-exl3 (Hermes Agent & Spark Bench ready)."""

from __future__ import annotations

import asyncio
import json
import re
import time
from typing import Any, AsyncIterator
import uuid

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse
import mlx.core as mx
from mlx_lm import stream_generate
from mlx_lm.sample_utils import make_sampler
from pydantic import BaseModel, Field

from .speculative import PrefixCacheState, resolve_speculative_mode, stream_generate_speculative

_THINK_OPEN = "<think>"
_THINK_CLOSE = "</think>"
_TOOL_OPEN = "<tool_call>"
_TOOL_CLOSE = "</tool_call>"
_ARG_PAIR_RE = re.compile(r"<arg_key>(.*?)</arg_key>\s*<arg_value>(.*?)</arg_value>", re.DOTALL)


class ChatMessage(BaseModel):
    model_config = {"extra": "allow"}

    role: str
    content: str | list[dict[str, Any]] | None = ""
    tool_calls: list[dict[str, Any]] | None = None
    tool_call_id: str | None = None
    name: str | None = None
    reasoning_content: str | None = None


class ChatCompletionRequest(BaseModel):
    model_config = {"extra": "ignore"}

    model: str = "exl3"
    messages: list[ChatMessage]
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    top_p: float = Field(default=0.95, ge=0.0, le=1.0)
    top_k: int | None = Field(default=None, ge=0)
    max_tokens: int | None = Field(default=None, ge=1, le=131072)
    max_completion_tokens: int | None = Field(default=None, ge=1, le=131072)
    stream: bool = False
    stream_options: dict[str, Any] | None = None
    stop: str | list[str] | None = None
    tools: list[dict[str, Any]] | None = None
    tool_choice: Any = None
    seed: int | None = None
    chat_template_kwargs: dict[str, Any] | None = None
    reasoning: dict[str, Any] | None = None

    def resolved_max_tokens(self) -> int:
        if self.max_completion_tokens is not None:
            return self.max_completion_tokens
        # When omitted (uncapped requests), allow long reasoning + builds without artificial 1K cap
        return self.max_tokens if self.max_tokens is not None else 32768


class CompletionRequest(BaseModel):
    model_config = {"extra": "ignore"}

    model: str = "exl3"
    prompt: str
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    top_p: float = Field(default=0.95, ge=0.0, le=1.0)
    top_k: int | None = Field(default=None, ge=0)
    max_tokens: int = Field(default=512, ge=1, le=131072)
    stream: bool = False
    stop: str | list[str] | None = None
    seed: int | None = None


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


def _normalize_tool_calls_for_template(tool_calls: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Ensure `tool_calls[*].function.arguments` is a dict for Jinja templates like GLM-5."""
    out: list[dict[str, Any]] = []
    for tc in tool_calls:
        tc_copy = dict(tc)
        fn = tc_copy.get("function")
        if isinstance(fn, dict):
            fn_copy = dict(fn)
            args = fn_copy.get("arguments", {})
            if isinstance(args, str):
                try:
                    parsed = json.loads(args) if args.strip() else {}
                    fn_copy["arguments"] = parsed if isinstance(parsed, dict) else {"value": parsed}
                except json.JSONDecodeError:
                    fn_copy["arguments"] = {}
            elif args is None:
                fn_copy["arguments"] = {}
            tc_copy["function"] = fn_copy
        out.append(tc_copy)
    return out


def _format_chat_prompt(tokenizer: Any, req: ChatCompletionRequest) -> tuple[str, bool]:
    """Render chat prompt via tokenizer template; return `(prompt_text, starts_in_think)`."""
    msg_dicts: list[dict[str, Any]] = []
    for m in req.messages:
        d: dict[str, Any] = {
            "role": m.role,
            "content": _normalize_content(m.content),
        }
        if m.tool_calls:
            d["tool_calls"] = _normalize_tool_calls_for_template(m.tool_calls)
        if m.tool_call_id is not None:
            d["tool_call_id"] = m.tool_call_id
        if m.name is not None:
            d["name"] = m.name
        if m.reasoning_content is not None:
            d["reasoning_content"] = m.reasoning_content
        msg_dicts.append(d)

    template_kwargs: dict[str, Any] = dict(req.chat_template_kwargs or {})
    if req.reasoning and isinstance(req.reasoning, dict) and "effort" in req.reasoning:
        template_kwargs.setdefault("reasoning_effort", req.reasoning["effort"])
    tpl_str = str(getattr(tokenizer, "chat_template", "") or "")
    if (
        template_kwargs.get("enable_thinking") is False
        and "reasoning_effort" not in template_kwargs
        and "enable_thinking" not in tpl_str
    ):
        # Models like GLM-5.3-Flash ignore `enable_thinking` and control reasoning via
        # `reasoning_effort` (`low`/`high`/`max`); mapping False -> "low" stays in-distribution
        # instead of force-closing `<think></think>` after `Reasoning Effort: Max`.
        # Templates that natively read `enable_thinking` (e.g. Qwen4) handle False directly.
        template_kwargs["reasoning_effort"] = "low"
    if req.tools:
        template_kwargs["tools"] = req.tools

    if hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
        try:
            prompt = tokenizer.apply_chat_template(
                msg_dicts,
                tokenize=False,
                add_generation_prompt=True,
                **template_kwargs,
            )
        except TypeError:
            # Fallback for tokenizers that don't accept extra kwargs (e.g. tools / enable_thinking)
            safe_kwargs = {}
            if req.tools:
                safe_kwargs["tools"] = req.tools
            try:
                prompt = tokenizer.apply_chat_template(
                    msg_dicts,
                    tokenize=False,
                    add_generation_prompt=True,
                    **safe_kwargs,
                )
            except TypeError:
                prompt = tokenizer.apply_chat_template(
                    msg_dicts,
                    tokenize=False,
                    add_generation_prompt=True,
                )
    else:
        lines = [f"{m['role']}: {m['content']}" for m in msg_dicts]
        lines.append("assistant:")
        prompt = "\n".join(lines)

    tail = prompt.rsplit("<|assistant|>", 1)[-1] if "<|assistant|>" in prompt else prompt[-64:]
    starts_in_think = tail.rfind(_THINK_OPEN) > tail.rfind(_THINK_CLOSE)
    return prompt, starts_in_think


def _declares_boolean(tools: list[dict[str, Any]] | None, name: str, key: str) -> bool:
    """Resolve only unambiguous top-level OpenAI boolean parameters."""
    matches = []
    for tool in tools or ():
        fn = tool.get("function")
        if tool.get("type") == "function" and isinstance(fn, dict) and fn.get("name") == name:
            matches.append(fn)
    if len(matches) != 1:
        return False
    schema = matches[0].get("parameters")
    props = schema.get("properties") if isinstance(schema, dict) else None
    field = props.get(key) if isinstance(props, dict) else None
    return isinstance(field, dict) and field.get("type") == "boolean"


def _parse_tool_call_body(body: str, tools: list[dict[str, Any]] | None = None) -> dict[str, str] | None:
    """Parse a `<tool_call>...</tool_call>` payload (GLM-5 XML or Qwen/Hermes JSON)."""
    s = body.strip()
    if not s:
        return None

    # 1. JSON format: {"name": "...", "arguments": {...}}
    if s.startswith("{"):
        try:
            obj = json.loads(s)
            if isinstance(obj, dict) and "name" in obj:
                name = str(obj["name"]).strip()
                args = obj.get("arguments", {})
                if isinstance(args, str):
                    args_str = args
                else:
                    args_str = json.dumps(args, ensure_ascii=False)
                return {"name": name, "arguments": args_str}
        except json.JSONDecodeError:
            pass

    # 2. Qwen4 XML format: <function=name>\n<parameter=k>\nv\n</parameter>\n</function>
    if "<function=" in s:
        fn_m = re.search(r"<function=([^>\n]+)>", s)
        if fn_m:
            name = fn_m.group(1).strip()
            args_dict: dict[str, Any] = {}
            for raw_k, raw_v in re.findall(
                r"<parameter=([^>\n]+)>\s*(.*?)\s*</parameter>", s, flags=re.DOTALL
            ):
                key = raw_k.strip()
                val_str = raw_v.strip()
                try:
                    val: Any = json.loads(val_str)
                except json.JSONDecodeError:
                    # Qwen XML can emit unquoted Python booleans. Never cast quoted values.
                    if val_str in ("True", "False") and _declares_boolean(tools, name, key):
                        val = val_str == "True"
                    else:
                        val = raw_v.strip("\n")
                args_dict[key] = val
            return {"name": name, "arguments": json.dumps(args_dict, ensure_ascii=False)}

    # 3. GLM-5 XML format: fn_name<arg_key>k</arg_key><arg_value>v</arg_value>...
    first_tag = s.find("<arg_key>")
    if first_tag == -1:
        name = s.splitlines()[0].strip()
        if not name or "<" in name:
            return None
        return {"name": name, "arguments": "{}"}

    name = s[:first_tag].strip()
    if not name:
        return None
    args_dict: dict[str, Any] = {}
    for raw_k, raw_v in _ARG_PAIR_RE.findall(s[first_tag:]):
        key = raw_k.strip()
        val_str = raw_v.strip()
        try:
            val: Any = json.loads(val_str)
        except json.JSONDecodeError:
            val = raw_v
        args_dict[key] = val
    return {"name": name, "arguments": json.dumps(args_dict, ensure_ascii=False)}


def _trailing_tag_prefix_len(text: str, tags: tuple[str, ...]) -> int:
    """Return length of longest suffix of `text` that is a proper prefix of any tag in `tags`."""
    max_len = 0
    for tag in tags:
        limit = min(len(text), len(tag) - 1)
        for n in range(limit, max_len, -1):
            if text.endswith(tag[:n]):
                max_len = n
                break
    return max_len


class _StreamContentParser:
    """Incremental parser separating `<think>...</think>`, visible text, and `<tool_call>...</tool_call>`."""

    def __init__(self, *, starts_in_think: bool = False, parse_tools: bool = True, tools: list[dict[str, Any]] | None = None):
        self.tools = tools
        self.state = "think" if starts_in_think else "content"
        self.parse_tools = parse_tools
        self.buf = ""

    def feed(self, chunk: str) -> list[tuple[str, Any]]:
        if not chunk:
            return []
        self.buf += chunk
        events: list[tuple[str, Any]] = []

        while self.buf:
            if self.state == "think":
                idx = self.buf.find(_THINK_CLOSE)
                if idx != -1:
                    if idx > 0:
                        events.append(("reasoning", self.buf[:idx]))
                    self.buf = self.buf[idx + len(_THINK_CLOSE) :]
                    if self.buf.startswith("\n"):
                        self.buf = self.buf[1:]
                    self.state = "content"
                    continue
                hold = _trailing_tag_prefix_len(self.buf, (_THINK_CLOSE,))
                safe = len(self.buf) - hold
                if safe > 0:
                    events.append(("reasoning", self.buf[:safe]))
                    self.buf = self.buf[safe:]
                break

            if self.state == "tool_call":
                idx = self.buf.find(_TOOL_CLOSE)
                if idx != -1:
                    raw_body = self.buf[:idx]
                    self.buf = self.buf[idx + len(_TOOL_CLOSE) :]
                    parsed = _parse_tool_call_body(raw_body, self.tools)
                    if parsed is not None:
                        events.append(("tool_call", parsed))
                    else:
                        events.append(("content", f"{_TOOL_OPEN}{raw_body}{_TOOL_CLOSE}"))
                    self.state = "content"
                    continue
                break

            # state == "content"
            tags = (_THINK_OPEN, _TOOL_OPEN) if self.parse_tools else (_THINK_OPEN,)
            earliest_idx = -1
            earliest_tag = ""
            for tag in tags:
                pos = self.buf.find(tag)
                if pos != -1 and (earliest_idx == -1 or pos < earliest_idx):
                    earliest_idx = pos
                    earliest_tag = tag

            if earliest_idx != -1:
                if earliest_idx > 0:
                    events.append(("content", self.buf[:earliest_idx]))
                self.buf = self.buf[earliest_idx + len(earliest_tag) :]
                self.state = "think" if earliest_tag == _THINK_OPEN else "tool_call"
                continue

            hold = _trailing_tag_prefix_len(self.buf, tags)
            safe = len(self.buf) - hold
            if safe > 0:
                events.append(("content", self.buf[:safe]))
                self.buf = self.buf[safe:]
            break

        return events

    def finalize(self) -> list[tuple[str, Any]]:
        events: list[tuple[str, Any]] = []
        if not self.buf:
            return events
        if self.state == "think":
            events.append(("reasoning", self.buf))
        elif self.state == "tool_call":
            parsed = _parse_tool_call_body(self.buf, self.tools)
            if parsed is not None:
                events.append(("tool_call", parsed))
            else:
                events.append(("content", f"{_TOOL_OPEN}{self.buf}"))
        else:
            events.append(("content", self.buf))
        self.buf = ""
        return events


def _normalize_stop(stop: str | list[str] | None) -> list[str]:
    if stop is None:
        return []
    return [stop] if isinstance(stop, str) else list(stop)


def _make_sampler_compat(temp: float, top_p: float, top_k: int | None):
    if top_k is not None and top_k > 0:
        try:
            return make_sampler(temp=temp, top_p=top_p, top_k=top_k)
        except TypeError:
            pass
    return make_sampler(temp=temp, top_p=top_p)


def create_app(
    model: Any,
    tokenizer: Any,
    *,
    model_id: str = "mlx-exl3",
    generator_fn: Any = None,
    speculative_mode: str = "none",
    num_draft_tokens: int = 3,
    prefill_step_size: int = 1024,
    draft_model: Any = None,
) -> FastAPI:
    """Create a FastAPI OpenAI-compatible server wrapping an MLX EXL3 model."""
    if type(prefill_step_size) is not int or prefill_step_size <= 0:
        raise ValueError("prefill_step_size must be a positive integer")
    app = FastAPI(title="mlx-exl3 OpenAI Server", version="0.1.0")
    gpu_lock = asyncio.Lock()
    prefix_cache = PrefixCacheState()
    resolved_spec = (
        "none"
        if generator_fn is not None
        else resolve_speculative_mode(model, mode=speculative_mode, draft_model=draft_model)
    )
    gen_fn = generator_fn or stream_generate
    created_ts = int(time.time())

    def _run_stream(
        prompt: str,
        max_tokens: int,
        temperature: float,
        top_p: float,
        top_k: int | None = None,
        seed: int | None = None,
    ):
        if seed is not None:
            mx.random.seed(int(seed))
        if resolved_spec != "none" and generator_fn is None:
            return stream_generate_speculative(
                model,
                tokenizer,
                prompt=prompt,
                max_tokens=max_tokens,
                temp=temperature,
                top_p=top_p,
                top_k=top_k,
                mode=resolved_spec,
                num_draft_tokens=num_draft_tokens,
                draft_model=draft_model,
                seed=seed,
                prefix_cache=prefix_cache,
                prefill_step_size=prefill_step_size,
            )
        sampler = _make_sampler_compat(temp=temperature, top_p=top_p, top_k=top_k)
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
    async def chat_completions(req: ChatCompletionRequest, request: Request):
        if not req.messages:
            raise HTTPException(status_code=400, detail="messages must not be empty")

        prompt, starts_in_think = _format_chat_prompt(tokenizer, req)
        stops = _normalize_stop(req.stop)
        max_tokens = req.resolved_max_tokens()
        include_usage = bool((req.stream_options or {}).get("include_usage", False))
        parse_tools = bool(req.tools) and (req.tool_choice != "none")
        completion_id = f"chatcmpl-{uuid.uuid4().hex[:16]}"
        ts = int(time.time())

        if req.stream:
            async def event_stream() -> AsyncIterator[str]:
                async with gpu_lock:
                    parser = _StreamContentParser(
                        starts_in_think=starts_in_think, parse_tools=parse_tools, tools=req.tools
                    )
                    accumulated = ""
                    finish_reason = "stop"
                    prompt_tokens = 0
                    gen_tokens = 0
                    first_chunk = True
                    tool_call_idx = 0

                    def _emit_events(evts: list[tuple[str, Any]]) -> list[str]:
                        nonlocal first_chunk, tool_call_idx
                        frames: list[str] = []
                        for kind, val in evts:
                            delta: dict[str, Any] = {}
                            if first_chunk:
                                delta["role"] = "assistant"
                                first_chunk = False
                            if kind == "reasoning":
                                delta["reasoning_content"] = val
                            elif kind == "content":
                                delta["content"] = val
                            elif kind == "tool_call":
                                tc_id = f"call_{uuid.uuid4().hex[:12]}"
                                delta["tool_calls"] = [
                                    {
                                        "index": tool_call_idx,
                                        "id": tc_id,
                                        "type": "function",
                                        "function": {
                                            "name": val["name"],
                                            "arguments": val["arguments"],
                                        },
                                    }
                                ]
                                tool_call_idx += 1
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
                            frames.append(f"data: {json.dumps(payload, ensure_ascii=False)}\n\n")
                        return frames

                    for resp in _run_stream(
                        prompt,
                        max_tokens=max_tokens,
                        temperature=req.temperature,
                        top_p=req.top_p,
                        top_k=req.top_k,
                        seed=req.seed,
                    ):
                        if await request.is_disconnected():
                            return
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

                        for frame in _emit_events(parser.feed(chunk_text)):
                            yield frame
                        await asyncio.sleep(0)

                    for frame in _emit_events(parser.finalize()):
                        yield frame

                    if tool_call_idx > 0 and finish_reason != "length":
                        finish_reason = "tool_calls"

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
                    yield f"data: {json.dumps(final_payload, ensure_ascii=False)}\n\n"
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
                top_k=req.top_k,
                seed=req.seed,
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

        parser = _StreamContentParser(starts_in_think=starts_in_think, parse_tools=parse_tools, tools=req.tools)
        events = parser.feed("".join(text_parts)) + parser.finalize()
        reasoning_out = "".join(v for k, v in events if k == "reasoning")
        content_out = "".join(v for k, v in events if k == "content")
        tool_calls_out = [
            {
                "id": f"call_{uuid.uuid4().hex[:12]}",
                "type": "function",
                "function": {"name": v["name"], "arguments": v["arguments"]},
            }
            for k, v in events
            if k == "tool_call"
        ]
        if tool_calls_out and finish_reason != "length":
            finish_reason = "tool_calls"

        message: dict[str, Any] = {
            "role": "assistant",
            "content": content_out if (content_out or not tool_calls_out) else None,
        }
        if reasoning_out:
            message["reasoning_content"] = reasoning_out
        if tool_calls_out:
            message["tool_calls"] = tool_calls_out

        return {
            "id": completion_id,
            "object": "chat.completion",
            "created": ts,
            "model": req.model or model_id,
            "choices": [
                {
                    "index": 0,
                    "message": message,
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
    async def completions(req: CompletionRequest, request: Request):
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
                        top_k=req.top_k,
                        seed=req.seed,
                    ):
                        if await request.is_disconnected():
                            return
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
                        yield f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"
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
                    yield f"data: {json.dumps(final_payload, ensure_ascii=False)}\n\n"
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
                top_k=req.top_k,
                seed=req.seed,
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
