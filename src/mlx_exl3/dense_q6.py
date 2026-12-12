"""Opt-in Qwen4-35B backbone-only MLX Q6/g64 overlay; install before fast-path binding."""

import hashlib
import json
from pathlib import Path

import mlx.core as mx
from mlx import nn

from .nn import EXL3Linear

FORMAT = "qwen4-dense-mlx6-g64-v1"
FIELDS = ("weight", "scales", "biases")


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fingerprint(base):
    return ":".join(
        digest(Path(base) / n)
        for n in (
            "config.json",
            "quantization_config.json",
            "model.safetensors.index.json",
        )
    )


def layout(kind):
    if kind == "linear_attention":
        yield (
            "linear_attn.in_proj_qkvzab",
            tuple("linear_attn.in_proj_" + s for s in ("qkv", "z", "a", "b")),
        )
        yield "linear_attn.out_proj", ("linear_attn.out_proj",)
    elif kind == "full_attention":
        yield (
            "self_attn.qkv_proj",
            tuple(
                "self_attn." + s
                for s in ("q_proj", "k_proj", "v_proj", "indexer.index_qk_proj")
            ),
        )
        yield "self_attn.o_proj", ("self_attn.o_proj",)
    else:
        raise ValueError(f"Unknown Qwen4 layer type {kind}")
    yield (
        "mlp._sh_gu_sgate",
        (
            "mlp.shared_expert.gate_proj",
            "mlp.shared_expert.up_proj",
            "mlp.shared_expert_gate",
        ),
    )
    yield "mlp.shared_expert.down_proj", ("mlp.shared_expert.down_proj",)


def parent(layer, name):
    *path, attr = name.split(".")
    for key in path:
        layer = getattr(layer, key)
    return layer, attr


def checked_linear(data, name, shape):
    m, n = shape
    w, s, b = (data.pop(f"{name}.{k}") for k in FIELDS)
    if (
        n % 64
        or w.shape != (m, n * 6 // 32)
        or w.dtype != mx.uint32
        or s.shape != (m, n // 64)
        or b.shape != s.shape
        or s.dtype != mx.float16
        or b.dtype != mx.float16
    ):
        raise ValueError(
            f"Invalid Q6 group/shape/dtype for {name}: {w.shape}, {s.shape}, {b.shape}"
        )
    q = nn.QuantizedLinear(n, m, bias=False, group_size=64, bits=6)
    q.weight, q.scales, q.biases = w, s, b
    return q


GROUPS = {"self_attn": "A", "linear_attn": "B", "mlp": "C"}


def parse_groups(groups):
    if groups not in ("A", "B", "C", "AB", "AC", "BC", "ABC"):
        raise ValueError("Expected a nonempty canonical subset of ABC (QSA, GDN, shared)")
    return frozenset(groups)


def install(model, base, path, groups="ABC"):
    selected = parse_groups(groups)
    data, meta = mx.load(str(Path(path).expanduser()), return_metadata=True)
    if not meta or meta.get("format") != FORMAT or meta.get("base") != fingerprint(base):
        raise ValueError("Direct Q6 sidecar format or checkpoint fingerprint mismatch")
    if not meta.get("source_revision"):
        raise ValueError("Missing Q6 source revision")
    layers = model.model.language_model.layers
    if len(layers) != 40 or len(data) != 40 * 4 * 3:
        raise ValueError("Expected 40 Qwen4 layers and 480 packed tensors")
    changes = []
    for i, layer in enumerate(layers):
        for dst, src in layout(layer.layer_type):
            rows = 0
            widths = set()
            for key in src:
                obj, attr = parent(layer, key)
                op = getattr(obj, attr)
                if isinstance(op, EXL3Linear):
                    m, n = op.out_features, op.in_features
                elif isinstance(op, nn.Linear):
                    m, n = op.weight.shape
                else:
                    raise TypeError(f"Unexpected source layer: {key}")
                if "bias" in op:
                    raise ValueError(f"Biased projection: {key}")
                rows += m
                widths.add(n)
            if len(widths) != 1:
                raise ValueError("Fusion input width mismatch")
            op = checked_linear(data, f"{i}.{dst}", (rows, widths.pop()))
            if GROUPS[dst.split(".")[0]] in selected:
                changes.append((layer, dst, src, op))
    if data:
        raise ValueError("Unexpected overlay entries")
    for layer, dst, src, op in changes:
        for key in src:
            if key != dst:
                obj, attr = parent(layer, key)
                setattr(obj, attr, None)
        obj, attr = parent(layer, dst)
        setattr(obj, attr, op)
        if dst == "self_attn.qkv_proj":
            layer.self_attn._qkv_has_indexer = True
    object.__setattr__(model, "dense_q6_revision", meta["source_revision"])
    object.__setattr__(model, "dense_q6_groups", groups)
    object.__setattr__(model, "dense_q6_count", len(changes))


def bundled_q6(root: Path) -> Path:
    """Use fixed bundle paths, never paths from downloaded JSON."""
    manifest = json.loads((root / "mlx-exl3-v2.json").read_text())
    if not isinstance(manifest, dict) or manifest.get("format") != "qwen4-exl3-mlx-v2":
        raise ValueError("Unknown mlx-exl3 bundle format")
    overlay = manifest.get("overlay")
    expected = overlay.get("sha256") if isinstance(overlay, dict) else None
    if not isinstance(expected, str) or len(expected) != 64:
        raise ValueError("Missing or invalid SHA-256 in V2 bundle manifest")
    path = root / "mlx" / "dense-q6.safetensors"
    if not path.is_file() or digest(path) != expected:
        raise ValueError("Missing or corrupt V2 direct Q6 weights")
    return path
