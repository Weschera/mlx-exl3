"""Tests for the OpenAI-compatible FastAPI server (Hermes integration)."""

from dataclasses import dataclass
import json

import anyio
import pytest

from mlx_exl3.server import create_app


@dataclass
class _FakeResponse:
    text: str
    prompt_tokens: int = 5
    generation_tokens: int = 1
    finish_reason: str | None = None


class _FakeTokenizer:
    chat_template = None


def _fake_stream_generate(_model, _tokenizer, prompt, max_tokens=256, sampler=None):
    del prompt, max_tokens, sampler
    chunks = ["Hello", " from", " EXL3", "!"]
    for idx, tok in enumerate(chunks, start=1):
        yield _FakeResponse(
            text=tok,
            prompt_tokens=6,
            generation_tokens=idx,
            finish_reason="stop" if idx == len(chunks) else None,
        )


async def _asgi_request(app, method: str, path: str, body: dict | None = None) -> tuple[int, bytes]:
    raw_body = json.dumps(body).encode("utf-8") if body is not None else b""
    headers = [(b"content-type", b"application/json")] if body is not None else []
    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": method,
        "scheme": "http",
        "path": path,
        "raw_path": path.encode("utf-8"),
        "query_string": b"",
        "headers": headers,
        "client": ("127.0.0.1", 12345),
        "server": ("127.0.0.1", 8000),
    }

    sent = False
    done_event = anyio.Event()
    status_code = 500
    response_chunks: list[bytes] = []

    async def receive():
        nonlocal sent
        if not sent:
            sent = True
            return {"type": "http.request", "body": raw_body, "more_body": False}
        await done_event.wait()
        return {"type": "http.disconnect"}

    async def send(message):
        nonlocal status_code
        if message["type"] == "http.response.start":
            status_code = message["status"]
        elif message["type"] == "http.response.body":
            response_chunks.append(message.get("body", b""))
            if not message.get("more_body", False):
                done_event.set()

    await app(scope, receive, send)
    return status_code, b"".join(response_chunks)


def test_openai_server_endpoints():
    app = create_app(
        model=object(),
        tokenizer=_FakeTokenizer(),
        model_id="glm-5.3-flash-exl3",
        generator_fn=_fake_stream_generate,
    )

    async def _run():
        # 1. Health check
        status, body = await _asgi_request(app, "GET", "/health")
        assert status == 200
        data = json.loads(body)
        assert data["status"] == "ok"
        assert data["model"] == "glm-5.3-flash-exl3"

        # 2. List models
        status, body = await _asgi_request(app, "GET", "/v1/models")
        assert status == 200
        models = json.loads(body)
        assert models["data"][0]["id"] == "glm-5.3-flash-exl3"

        # 3. Non-streaming chat completion
        status, body = await _asgi_request(
            app,
            "POST",
            "/v1/chat/completions",
            {
                "model": "glm-5.3-flash-exl3",
                "messages": [{"role": "user", "content": "Say hi"}],
                "stream": False,
            },
        )
        assert status == 200
        resp = json.loads(body)
        assert resp["choices"][0]["message"]["content"] == "Hello from EXL3!"
        assert resp["usage"]["prompt_tokens"] == 6
        assert resp["usage"]["completion_tokens"] == 4

        # 4. Streaming SSE chat completion (with max_completion_tokens + include_usage + extra fields)
        status, body = await _asgi_request(
            app,
            "POST",
            "/v1/chat/completions",
            {
                "model": "glm-5.3-flash-exl3",
                "messages": [{"role": "user", "content": "Say hi"}],
                "max_completion_tokens": 64,
                "stream": True,
                "stream_options": {"include_usage": True},
                "user": "hermes-agent",
            },
        )
        assert status == 200
        text = body.decode("utf-8")
        assert "data: [DONE]" in text
        data_lines = [
            json.loads(line[6:])
            for line in text.splitlines()
            if line.startswith("data: ") and line != "data: [DONE]"
        ]
        # Role only on first delta per OpenAI SSE spec
        assert data_lines[0]["choices"][0]["delta"]["role"] == "assistant"
        assert "role" not in data_lines[1]["choices"][0]["delta"]
        assert data_lines[-1]["usage"]["completion_tokens"] == 4
        streamed = "".join(c["choices"][0]["delta"].get("content", "") for c in data_lines)
        assert streamed == "Hello from EXL3!"

        # 5. Text completions endpoint (non-streaming + streaming)
        status, body = await _asgi_request(
            app,
            "POST",
            "/v1/completions",
            {"model": "glm-5.3-flash-exl3", "prompt": "Test"},
        )
        assert status == 200
        comp = json.loads(body)
        assert comp["choices"][0]["text"] == "Hello from EXL3!"

        status, body = await _asgi_request(
            app,
            "POST",
            "/v1/completions",
            {"model": "glm-5.3-flash-exl3", "prompt": "Test", "stream": True},
        )
        assert status == 200
        comp_sse = body.decode("utf-8")
        assert "data: [DONE]" in comp_sse
        comp_chunks = [
            json.loads(line[6:])
            for line in comp_sse.splitlines()
            if line.startswith("data: ") and line != "data: [DONE]"
        ]
        assert "".join(c["choices"][0]["text"] for c in comp_chunks) == "Hello from EXL3!"

    anyio.run(_run)
