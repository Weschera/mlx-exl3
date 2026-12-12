import mlx.core as mx
import pytest

from mlx_exl3.dense_q6 import (
    FIELDS,
    GROUPS,
    checked_linear,
    install,
    layout,
    parse_groups,
)


def test_phase1_groups():
    for bad in ("", "AA", "CA", "abc", "D", "ABCD"):
        with pytest.raises(ValueError):
            parse_groups(bad)
    for symbol, count in {
        "A": 20,
        "B": 60,
        "C": 80,
        "AB": 80,
        "AC": 100,
        "BC": 140,
        "ABC": 160,
    }.items():
        selected = parse_groups(symbol)
        replaced = sum(
            GROUPS[name.split(".")[0]] in selected
            for kind in ["linear_attention"] * 30 + ["full_attention"] * 10
            for name, _ in layout(kind)
        )
        assert replaced == count


def test_fusion_order():
    assert next(iter(layout("linear_attention")))[1] == tuple(
        "linear_attn.in_proj_" + k for k in ("qkv", "z", "a", "b")
    )
    assert (
        next(iter(layout("full_attention")))[1][-1] == "self_attn.indexer.index_qk_proj"
    )
    assert list(layout("linear_attention"))[2][1][-1] == "mlp.shared_expert_gate"
    with pytest.raises(ValueError):
        list(layout("unknown"))


def test_exact_packed_load_and_width_guard():
    w = mx.arange(8 * 128, dtype=mx.float32).reshape(8, 128) / 1024
    q, s, b = mx.quantize(w, group_size=64, bits=6)
    data = {
        "a." + k: v
        for k, v in zip(FIELDS, (q, s.astype(mx.float16), b.astype(mx.float16)))
    }
    with pytest.raises(ValueError):
        checked_linear(data.copy(), "a", (8, 64))
    bad = dict(data)
    bad["a.scales"] = s.astype(mx.float32)
    with pytest.raises(ValueError):
        checked_linear(bad, "a", (8, 128))
    op = checked_linear(data, "a", (8, 128))
    assert not data
    x = mx.ones((2, 128), dtype=mx.float16)
    ref = mx.quantized_matmul(
        x,
        q,
        s.astype(mx.float16),
        b.astype(mx.float16),
        group_size=64,
        bits=6,
        transpose=True,
    )
    assert mx.array_equal(op(x), ref).item()


def test_reject_unrelated_overlay(tmp_path):
    side = tmp_path / "other.safetensors"
    mx.save_safetensors(str(side), {"w": mx.ones((1,))}, metadata={"format": "other"})
    with pytest.raises(ValueError, match="fingerprint"):
        install(None, tmp_path, side)
