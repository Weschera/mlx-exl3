import json

import pytest

from mlx_exl3.server import _StreamContentParser


@pytest.mark.parametrize(("raw", "dtype", "want"), [
    ("True", "boolean", True), ("False", "boolean", False),
    ('"False"', "boolean", "False"), ("False", "string", "False"),
    ("False", None, "False"), ("FALSE", "boolean", "FALSE"),
    ("false", "boolean", False), ("0", "boolean", 0),
])
@pytest.mark.parametrize("closed", [True, False])
def test_boolean(raw, dtype, want, closed):
    props = {"history": {"type": dtype}}
    fn = {"name": "lookup", "parameters": {"properties": props}}
    tools = [{"type": "function", "function": fn}] if dtype else None
    body = f"<function=lookup><parameter=history>{raw}</parameter></function>"
    wire = "<tool_call>" + body + ("</tool_call>" if closed else "")
    parser = _StreamContentParser(tools=tools)
    events = [e for c in wire for e in parser.feed(c)] + parser.finalize()
    (call,) = [v for tag, v in events if tag == "tool_call"]
    assert json.dumps(json.loads(call["arguments"])["history"]) == json.dumps(want)
