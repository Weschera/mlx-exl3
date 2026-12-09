"""End-to-end tests for EXL3 safetensors checkpoint inspection, loading, and mlx-lm patching."""

import json
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten
from mlx_lm.models import llama as mlx_llama
import numpy as np
from safetensors.numpy import save_file

from mlx_exl3.loader import _collect_weights, inspect_checkpoint, patch_model_with_exl3
from mlx_exl3.nn import EXL3Linear
from mlx_exl3.reference import reconstruct_weight_ref
from mlx_exl3.spec import Codebook, parse_bitrate


def _build_synthetic_llama_exl3_dir(tmp_path: Path) -> tuple[Path, dict]:
    """Create a tiny 1-layer Llama EXL3 safetensors checkpoint (2.5bpw layers, 6bpw lm_head)."""
    hidden = 256
    inter = 512
    vocab = 256
    config = {
        "model_type": "llama",
        "hidden_size": hidden,
        "num_hidden_layers": 1,
        "intermediate_size": inter,
        "num_attention_heads": 4,
        "num_key_value_heads": 4,
        "rms_norm_eps": 1e-5,
        "vocab_size": vocab,
        "tie_word_embeddings": False,
        "quantization_config": {
            "quant_method": "exl3",
            "codebook": "mul1",
            "head_bits": 6,
            "avg_bits": 2.5,
        },
    }
    (tmp_path / "config.json").write_text(json.dumps(config, indent=2))

    rng = np.random.default_rng(2026)
    tensors: dict[str, np.ndarray] = {}
    dense_weights: dict[str, np.ndarray] = {}

    # Unquantized weights
    embed = (rng.standard_normal((vocab, hidden)) * 0.05).astype(np.float16)
    tensors["model.embed_tokens.weight"] = embed
    dense_weights["model.embed_tokens.weight"] = embed

    for norm_key in [
        "model.layers.0.input_layernorm.weight",
        "model.layers.0.post_attention_layernorm.weight",
        "model.norm.weight",
    ]:
        w = np.ones((hidden,), dtype=np.float16)
        tensors[norm_key] = w
        dense_weights[norm_key] = w

    # EXL3 quantized linear layers (2.5 bpw mul1 for body, 6 bpw mul1 for lm_head)
    linear_specs = [
        ("model.layers.0.self_attn.q_proj", hidden, hidden, 2.5),
        ("model.layers.0.self_attn.k_proj", hidden, hidden, 2.5),
        ("model.layers.0.self_attn.v_proj", hidden, hidden, 2.5),
        ("model.layers.0.self_attn.o_proj", hidden, hidden, 2.5),
        ("model.layers.0.mlp.gate_proj", hidden, inter, 2.5),
        ("model.layers.0.mlp.up_proj", hidden, inter, 2.5),
        ("model.layers.0.mlp.down_proj", inter, hidden, 2.5),
        ("lm_head", hidden, vocab, 6),
    ]

    for prefix, in_f, out_f, bpw in linear_specs:
        spec = parse_bitrate(bpw)
        trellis = rng.integers(
            -32768, 32768, size=(in_f // 16, out_f // 16, spec.packed_u16), dtype=np.int16
        )
        suh = (rng.choice([-1.0, 1.0], size=in_f) * 0.1).astype(np.float16)
        svh = (rng.choice([-1.0, 1.0], size=out_f) * 0.1).astype(np.float16)
        tensors[f"{prefix}.trellis"] = trellis
        tensors[f"{prefix}.suh"] = suh
        tensors[f"{prefix}.svh"] = svh
        tensors[f"{prefix}.mul1"] = np.array(0x83DCD12D, dtype=np.uint32).view(np.int32)

        # Reconstruct dense reference weight in MLX (out_features, in_features) layout
        w_full = reconstruct_weight_ref(trellis, suh, svh, codebook=Codebook.MUL1, k=bpw)
        dense_weights[f"{prefix}.weight"] = w_full.T.astype(np.float16)

    save_file(tensors, str(tmp_path / "model.safetensors"))
    return tmp_path, {"config": config, "dense_weights": dense_weights}


def test_inspect_and_patch_llama_exl3_end_to_end(tmp_path: Path):
    model_dir, meta = _build_synthetic_llama_exl3_dir(tmp_path)

    # 1. Inspect checkpoint metadata without loading tensors to GPU
    info = inspect_checkpoint(model_dir)
    assert info.model_type == "llama"
    assert info.mlx_lm_supported is True
    assert info.num_exl3_layers == 8
    assert info.bitrate_counts == {"2.5": 7, "6": 1}
    assert info.codebook_counts == {"MUL1": 8}

    # 2. Instantiate mlx-lm Llama model and patch with EXL3Linear
    clean_cfg = {k: v for k, v in meta["config"].items() if k != "quantization_config"}
    args = mlx_llama.ModelArgs.from_dict(clean_cfg)
    exl3_model = mlx_llama.Model(args)
    exl3_bundles, regular_weights = _collect_weights(model_dir)

    n_patched = patch_model_with_exl3(exl3_model, exl3_bundles)
    assert n_patched == 8
    exl3_model.load_weights(list(regular_weights.items()), strict=False)
    mx.eval(exl3_model.parameters())

    # Verify all nn.Linear modules were replaced by EXL3Linear
    leaves = dict(tree_flatten(exl3_model.leaf_modules(), is_leaf=nn.Module.is_module))
    assert sum(isinstance(m, EXL3Linear) for m in leaves.values()) == 8
    assert sum(isinstance(m, nn.Linear) for m in leaves.values()) == 0

    # 3. Build dense fp16 reference Llama model from exact reconstructed weights
    ref_model = mlx_llama.Model(args)
    ref_model.load_weights(
        [(k, mx.array(v)) for k, v in meta["dense_weights"].items()],
        strict=True,
    )
    mx.eval(ref_model.parameters())

    # 4. Compare full transformer logits for both decode (seq=1) and prefill (seq=12)
    for seq_len in (1, 12):
        tokens = mx.array([list(range(1, seq_len + 1))], dtype=mx.int32)
        logits_exl3 = exl3_model(tokens)
        logits_ref = ref_model(tokens)
        mx.eval(logits_exl3, logits_ref)
        np.testing.assert_allclose(
            np.array(logits_exl3.astype(mx.float32)),
            np.array(logits_ref.astype(mx.float32)),
            rtol=3e-2,
            atol=3e-2,
        )
