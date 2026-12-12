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


def test_server_reasoning_and_glm5_xml_tool_calls():
    """Verify `<think>...</think>` reasoning channel and GLM-5 XML `<tool_call>` streaming & non-streaming."""
    class _GlmLikeTokenizer:
        chat_template = "dummy"

        def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, **kwargs):
            del tokenize, add_generation_prompt
            eff = kwargs.get("reasoning_effort", "max")
            return f"effort={eff} msgs={len(messages)}<|assistant|><think>"

    def _fake_glm_tool_gen(_model, _tokenizer, prompt, max_tokens=256, sampler=None):
        del max_tokens, sampler
        # Simulate split tokens across tag boundaries!
        if "effort=low" in prompt:
            chunks = [
                "</th", "ink>",
                "<to", "ol_call>get_weather",
                "<arg_key>location</arg_key><arg_value>Tokyo</arg_value>",
                "<arg_key>days</arg_key><arg_value>3</arg_value>",
                "</to", "ol_call>",
            ]
        else:
            chunks = [
                "Let me check", " weather.</th", "ink>\n",
                "<tool_call>get_weather<arg_key>location</arg_key><arg_value>Paris</arg_value></tool_call>",
            ]
        for idx, tok in enumerate(chunks, start=1):
            yield _FakeResponse(
                text=tok,
                prompt_tokens=20,
                generation_tokens=idx,
                finish_reason="stop" if idx == len(chunks) else None,
            )

    app = create_app(
        model=object(),
        tokenizer=_GlmLikeTokenizer(),
        model_id="glm-5.3-flash-exl3",
        generator_fn=_fake_glm_tool_gen,
    )

    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "parameters": {"type": "object", "properties": {"location": {"type": "string"}}},
            },
        }
    ]

    async def _run():
        # 1. Thinking ON + streaming SSE tool call
        status, body = await _asgi_request(
            app,
            "POST",
            "/v1/chat/completions",
            {
                "model": "glm-5.3-flash-exl3",
                "messages": [{"role": "user", "content": "Weather in Paris?"}],
                "tools": tools,
                "stream": True,
                "stream_options": {"include_usage": True},
            },
        )
        assert status == 200
        frames = [
            json.loads(ln[6:])
            for ln in body.decode().splitlines()
            if ln.startswith("data: ") and ln != "data: [DONE]"
        ]
        reasoning = "".join(f["choices"][0]["delta"].get("reasoning_content", "") for f in frames)
        tcs = [tc for f in frames for tc in (f["choices"][0]["delta"].get("tool_calls") or [])]
        assert reasoning == "Let me check weather."
        assert len(tcs) == 1
        assert tcs[0]["function"]["name"] == "get_weather"
        assert json.loads(tcs[0]["function"]["arguments"]) == {"location": "Paris"}
        assert frames[-1]["choices"][0]["finish_reason"] == "tool_calls"

        # 2. Thinking OFF (`chat_template_kwargs.enable_thinking = False`) + non-streaming typed args
        status, body = await _asgi_request(
            app,
            "POST",
            "/v1/chat/completions",
            {
                "model": "glm-5.3-flash-exl3",
                "messages": [{"role": "user", "content": "Weather in Tokyo for 3 days?"}],
                "tools": tools,
                "chat_template_kwargs": {"enable_thinking": False},
                "stream": False,
            },
        )
        assert status == 200
        resp = json.loads(body)
        assert resp["choices"][0]["finish_reason"] == "tool_calls"
        msg = resp["choices"][0]["message"]
        assert "reasoning_content" not in msg
        assert msg["tool_calls"][0]["function"]["name"] == "get_weather"
        assert json.loads(msg["tool_calls"][0]["function"]["arguments"]) == {"location": "Tokyo", "days": 3}

    anyio.run(_run)


def test_real_glm53_chat_template_multiturn_tools_and_eos():
    """Verify multi-turn assistant tool_calls (JSON string args) + tool response on real GLM-5.3-Flash template."""
    from pathlib import Path
    from mlx_lm import tokenizer_utils
    from mlx_exl3.loader import _sync_eos_token_ids
    from mlx_exl3.server import ChatCompletionRequest, _format_chat_prompt

    snap = Path(
        "/Users/wesche/.cache/huggingface/hub/"
        "models--Mia-AiLab--GLM-5.3-Flash-EXL3-2.5bpw/snapshots/"
        "f286c77acef9b5bfe7db601b137a4c496afd6bd8"
    )
    if not snap.exists():
        pytest.skip("Local GLM-5.3-Flash snapshot not cached")

    tok = tokenizer_utils.load(snap)
    cfg = json.loads((snap / "config.json").read_text())
    _sync_eos_token_ids(tok, snap, cfg)
    assert {154820, 154827, 154829}.issubset(tok.eos_token_ids)

    req = ChatCompletionRequest(
        model="glm-5.3-flash-exl3",
        messages=[
            {"role": "user", "content": "What is the weather in Tokyo?"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "get_weather", "arguments": '{"location": "Tokyo"}'},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "call_1", "content": '{"temp_c": 22}'},
        ],
        tools=[
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Get weather",
                    "parameters": {"type": "object", "properties": {"location": {"type": "string"}}},
                },
            }
        ],
        chat_template_kwargs={"enable_thinking": False},
    )
    prompt, starts_in_think = _format_chat_prompt(tok, req)
    assert "Reasoning Effort: Low" in prompt
    assert "<tool_call>get_weather<arg_key>location</arg_key><arg_value>Tokyo</arg_value></tool_call>" in prompt
    assert "<tool_response>" in prompt
    assert prompt.endswith("<think>")
    assert starts_in_think is True

@pytest.mark.parametrize("stream", [False, True])
def test_qwen_schema_boolean_on_api(stream):
    def emit(_model, _tokenizer, prompt, max_tokens=256, sampler=None):
        del prompt, max_tokens, sampler
        yield _FakeResponse("<tool_call><function=lookup><parameter=history>Fa")
        yield _FakeResponse("lse</parameter></function></tool_call>", generation_tokens=2, finish_reason="stop")

    app = create_app(model=object(), tokenizer=_FakeTokenizer(), model_id="qwen4", generator_fn=emit)
    props = {"history": {"type": "boolean"}}
    fn = {"name": "lookup", "parameters": {"type": "object", "properties": props}}
    req = {
        "model": "qwen4", "messages": [{"role": "user", "content": "Look it up without history"}],
        "tools": [{"type": "function", "function": fn}], "stream": stream,
    }
    status, body = anyio.run(_asgi_request, app, "POST", "/v1/chat/completions", req)
    assert status == 200
    if stream:
        frames = [json.loads(s[6:]) for s in body.splitlines() if s.startswith(b"data: {")]
        chunks = [choice["delta"] for f in frames for choice in f["choices"]]
        calls = [c for chunk in chunks for c in chunk.get("tool_calls", [])]
    else:
        calls = json.loads(body)["choices"][0]["message"]["tool_calls"]
    assert len(calls) == 1
    assert json.loads(calls[0]["function"]["arguments"])["history"] is False
