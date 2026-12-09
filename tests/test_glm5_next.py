"""End-to-end tests for GLM-5.3-Flash (`glm5_next`) EXL3 architecture, caching, and Mia-AiLab key parity."""

import json
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten
import numpy as np
import pytest
from safetensors.numpy import save_file

from mlx_exl3.loader import (
    _EXPERT_KEY_RE,
    _collect_weights,
    _split_exl3_key,
    inspect_checkpoint,
    patch_model_with_exl3,
)
from mlx_exl3.models.glm5_next import Glm5NextModel, Glm5NextModelArgs
from mlx_exl3.nn import EXL3Linear, EXL3SwitchLinear
from mlx_exl3.reference import reconstruct_weight_ref
from mlx_exl3.spec import Codebook, parse_bitrate


def _add_exl3_linear(
    rng: np.random.Generator,
    tensors: dict[str, np.ndarray],
    dense: dict[str, np.ndarray],
    prefix: str,
    in_f: int,
    out_f: int,
    bpw: float,
):
    spec = parse_bitrate(bpw)
    trellis = rng.integers(
        -32768, 32768, size=(in_f // 16, out_f // 16, spec.packed_u16), dtype=np.int16
    )
    suh = (rng.choice([-1.0, 1.0], size=in_f) * 0.08).astype(np.float16)
    svh = (rng.choice([-1.0, 1.0], size=out_f) * 0.08).astype(np.float16)
    tensors[f"{prefix}.trellis"] = trellis
    tensors[f"{prefix}.suh"] = suh
    tensors[f"{prefix}.svh"] = svh
    tensors[f"{prefix}.mul1"] = np.array(0x83DCD12D, dtype=np.uint32).view(np.int32)

    w_full = reconstruct_weight_ref(trellis, suh, svh, codebook=Codebook.MUL1, k=bpw)
    dense[f"{prefix}.weight"] = w_full.T.astype(np.float16)


def _build_synthetic_glm5_next_dir(tmp_path: Path) -> tuple[Path, dict, dict[str, np.ndarray]]:
    """Build a 2-layer GLM-5.3-Flash EXL3 checkpoint exercising KDA, KPool-DSA, mHC, dense & MoE."""
    hidden = 256
    inter = 384
    moe_inter = 128
    vocab = 256
    num_heads = 2
    q_lora = 128
    kv_lora = 128
    qk_nope = 64
    v_dim = 64
    lin_heads = 2
    lin_dim = 128  # qkv_dim = 256, conv_dim = 768 (all multiples of 128!)
    idx_heads = 2
    idx_dim = 64   # wq_b out = 128
    hc_mult = 4
    n_experts = 4

    config = {
        "architectures": ["Glm5NextForConditionalGeneration"],
        "model_type": "glm5_next",
        "tie_word_embeddings": False,
        "text_config": {
            "model_type": "glm5_next_text",
            "vocab_size": vocab,
            "hidden_size": hidden,
            "intermediate_size": inter,
            "moe_intermediate_size": moe_inter,
            "num_hidden_layers": 2,
            "first_k_dense_replace": 1,
            "layer_types": ["linear_attention", "deepseek_sparse_attention"],
            "mlp_layer_types": ["dense", "sparse"],
            "indexer_types": ["full", "full"],
            "num_attention_heads": num_heads,
            "num_key_value_heads": num_heads,
            "q_lora_rank": q_lora,
            "kv_lora_rank": kv_lora,
            "qk_nope_head_dim": qk_nope,
            "qk_rope_head_dim": 0,
            "v_head_dim": v_dim,
            "rms_norm_eps": 1e-5,
            "attention_bias": False,
            "linear_attn_config": {
                "num_heads": lin_heads,
                "head_dim": lin_dim,
                "short_conv_kernel_size": 4,
                "gate_lower_bound": -5.0,
            },
            "index_n_heads": idx_heads,
            "index_head_dim": idx_dim,
            "index_topk": 8,
            "index_kpool": 4,
            "index_kpool_always_select_tail": True,
            "hc_mult": hc_mult,
            "hc_sinkhorn_iters": 10,
            "hc_eps": 1e-6,
            "n_routed_experts": n_experts,
            "n_shared_experts": 1,
            "num_experts_per_tok": 2,
            "routed_scaling_factor": 2.5,
            "norm_topk_prob": True,
            "swiglu_limit": 10.0,
        },
        "quantization_config": {
            "quant_method": "exl3",
            "codebook": "mul1",
            "head_bits": 6,
            "avg_bits": 2.5,
        },
    }
    (tmp_path / "config.json").write_text(json.dumps(config, indent=2))

    rng = np.random.default_rng(5300)
    tensors: dict[str, np.ndarray] = {}
    dense: dict[str, np.ndarray] = {}

    def put_both(k: str, arr: np.ndarray):
        tensors[k] = arr
        dense[k] = arr

    put_both("model.language_model.embed_tokens.weight", (rng.standard_normal((vocab, hidden)) * 0.05).astype(np.float16))
    put_both("model.language_model.norm.weight", np.ones((hidden,), dtype=np.float16))
    _add_exl3_linear(rng, tensors, dense, "lm_head", hidden, vocab, 6)

    # Dummy vision tensor (must be skipped cleanly by loader)
    tensors["model.visual.blocks.0.norm1.weight"] = np.ones((16,), dtype=np.float16)

    hc_dim = (2 + hc_mult) * hc_mult
    for layer_idx in (0, 1):
        lp = f"model.language_model.layers.{layer_idx}"
        put_both(f"{lp}.input_layernorm.weight", np.ones((hidden,), dtype=np.float16))
        put_both(f"{lp}.post_attention_layernorm.weight", np.ones((hidden,), dtype=np.float16))
        for tag in ("attn", "ffn"):
            put_both(f"{lp}.hc_{tag}_fn", (rng.standard_normal((hc_dim, hc_mult * hidden)) * 0.02).astype(np.float16))
            put_both(f"{lp}.hc_{tag}_base", np.zeros((hc_dim,), dtype=np.float32))
            put_both(f"{lp}.hc_{tag}_scale", np.ones((3,), dtype=np.float32))

    # Layer 0: KDA Linear Attention + Dense MLP
    l0 = "model.language_model.layers.0"
    qkv_dim = lin_heads * lin_dim
    _add_exl3_linear(rng, tensors, dense, f"{l0}.self_attn.qkv_proj", hidden, 3 * qkv_dim, 2.5)
    _add_exl3_linear(rng, tensors, dense, f"{l0}.self_attn.o_proj", qkv_dim, hidden, 2.5)
    put_both(f"{l0}.self_attn.conv1d.weight", (rng.standard_normal((3 * qkv_dim, 1, 4)) * 0.1).astype(np.float32))
    put_both(f"{l0}.self_attn.f_a_proj.weight", (rng.standard_normal((lin_dim, hidden)) * 0.05).astype(np.float16))
    put_both(f"{l0}.self_attn.f_b_proj.weight", (rng.standard_normal((qkv_dim, lin_dim)) * 0.05).astype(np.float16))
    put_both(f"{l0}.self_attn.dt_bias", np.zeros((qkv_dim,), dtype=np.float32))
    put_both(f"{l0}.self_attn.A_log", np.zeros((lin_heads,), dtype=np.float32))
    put_both(f"{l0}.self_attn.b_proj.weight", (rng.standard_normal((lin_heads, hidden)) * 0.05).astype(np.float16))
    put_both(f"{l0}.self_attn.g_a_proj.weight", (rng.standard_normal((lin_dim, hidden)) * 0.05).astype(np.float16))
    put_both(f"{l0}.self_attn.g_b_proj.weight", (rng.standard_normal((qkv_dim, lin_dim)) * 0.05).astype(np.float16))
    put_both(f"{l0}.self_attn.o_norm.weight", np.ones((lin_dim,), dtype=np.float32))

    _add_exl3_linear(rng, tensors, dense, f"{l0}.mlp.gate_proj", hidden, inter, 2.5)
    _add_exl3_linear(rng, tensors, dense, f"{l0}.mlp.up_proj", hidden, inter, 2.5)
    _add_exl3_linear(rng, tensors, dense, f"{l0}.mlp.down_proj", inter, hidden, 2.5)

    # Layer 1: KPool-DSA NoPE MLA + 4-expert MoE + Shared Expert
    l1 = "model.language_model.layers.1"
    _add_exl3_linear(rng, tensors, dense, f"{l1}.self_attn.q_a_proj", hidden, q_lora, 2.5)
    put_both(f"{l1}.self_attn.q_a_layernorm.weight", np.ones((q_lora,), dtype=np.float16))
    _add_exl3_linear(rng, tensors, dense, f"{l1}.self_attn.q_b_proj", q_lora, num_heads * qk_nope, 2.5)
    _add_exl3_linear(rng, tensors, dense, f"{l1}.self_attn.kv_a_proj_with_mqa", hidden, kv_lora, 2.5)
    put_both(f"{l1}.self_attn.kv_a_layernorm.weight", np.ones((kv_lora,), dtype=np.float16))
    put_both(
        f"{l1}.self_attn.kv_b_proj.weight",
        (rng.standard_normal((num_heads * (qk_nope + v_dim), kv_lora)) * 0.05).astype(np.float16),
    )
    _add_exl3_linear(rng, tensors, dense, f"{l1}.self_attn.o_proj", num_heads * v_dim, hidden, 2.5)

    # Indexer
    _add_exl3_linear(rng, tensors, dense, f"{l1}.self_attn.indexer.wq_b", q_lora, idx_heads * idx_dim, 2.5)
    put_both(f"{l1}.self_attn.indexer.wk.weight", (rng.standard_normal((idx_dim, hidden)) * 0.05).astype(np.float16))
    put_both(f"{l1}.self_attn.indexer.k_norm.weight", np.ones((idx_dim,), dtype=np.float16))
    put_both(f"{l1}.self_attn.indexer.k_norm.bias", np.zeros((idx_dim,), dtype=np.float16))
    put_both(
        f"{l1}.self_attn.indexer.weights_proj.weight",
        (rng.standard_normal((idx_heads, hidden)) * 0.05).astype(np.float16),
    )
    put_both(f"{l1}.self_attn.indexer.index_kpool_compress_ape", np.zeros((4, idx_dim), dtype=np.float16))
    put_both(
        f"{l1}.self_attn.indexer.index_kpool_compress_gate",
        (rng.standard_normal((idx_dim, hidden)) * 0.05).astype(np.float16),
    )

    # MoE router + shared experts + 4 routed EXL3 experts
    put_both(f"{l1}.mlp.gate.weight", (rng.standard_normal((n_experts, hidden)) * 0.05).astype(np.float32))
    put_both(f"{l1}.mlp.gate.e_score_correction_bias", np.zeros((n_experts,), dtype=np.float32))
    _add_exl3_linear(rng, tensors, dense, f"{l1}.mlp.shared_experts.gate_proj", hidden, moe_inter, 2.5)
    _add_exl3_linear(rng, tensors, dense, f"{l1}.mlp.shared_experts.up_proj", hidden, moe_inter, 2.5)
    _add_exl3_linear(rng, tensors, dense, f"{l1}.mlp.shared_experts.down_proj", moe_inter, hidden, 2.5)

    dense_gate_stack, dense_up_stack, dense_down_stack = [], [], []
    for e in range(n_experts):
        tmp_d: dict[str, np.ndarray] = {}
        _add_exl3_linear(rng, tensors, tmp_d, f"{l1}.mlp.experts.{e}.gate_proj", hidden, moe_inter, 2.5)
        _add_exl3_linear(rng, tensors, tmp_d, f"{l1}.mlp.experts.{e}.up_proj", hidden, moe_inter, 2.5)
        _add_exl3_linear(rng, tensors, tmp_d, f"{l1}.mlp.experts.{e}.down_proj", moe_inter, hidden, 2.5)
        dense_gate_stack.append(tmp_d[f"{l1}.mlp.experts.{e}.gate_proj.weight"])
        dense_up_stack.append(tmp_d[f"{l1}.mlp.experts.{e}.up_proj.weight"])
        dense_down_stack.append(tmp_d[f"{l1}.mlp.experts.{e}.down_proj.weight"])

    dense[f"{l1}.mlp.switch_mlp.gate_proj.weight"] = np.stack(dense_gate_stack, axis=0)
    dense[f"{l1}.mlp.switch_mlp.up_proj.weight"] = np.stack(dense_up_stack, axis=0)
    dense[f"{l1}.mlp.switch_mlp.down_proj.weight"] = np.stack(dense_down_stack, axis=0)

    save_file(tensors, str(tmp_path / "model.safetensors"))
    return tmp_path, config, dense


def test_glm5_next_exl3_end_to_end_and_cache_parity(tmp_path: Path):
    model_dir, config, dense_weights = _build_synthetic_glm5_next_dir(tmp_path)

    # 1. Inspect checkpoint: glm5_next must be recognized as supported!
    info = inspect_checkpoint(model_dir)
    assert info.model_type == "glm5_next"
    assert info.mlx_lm_supported is True
    assert info.bitrate_counts["6"] == 1
    assert info.bitrate_counts["2.5"] == 25  # 13 dense EXL3 + 12 routed expert EXL3

    # 2. Load & patch EXL3 Glm5NextModel
    args = Glm5NextModelArgs.from_dict(config)
    exl3_model = Glm5NextModel(args)
    exl3_bundles, regular = _collect_weights(model_dir, skip_prefixes=("model.visual.",))
    assert not any(k.startswith("model.visual.") for k in regular)

    n_patched = patch_model_with_exl3(exl3_model, exl3_bundles)
    # 14 EXL3Linear + 3 EXL3SwitchLinear (gate/up/down) = 17 replaced modules
    assert n_patched == 17

    regular = exl3_model.sanitize(regular)
    exl3_model.load_weights(list(regular.items()), strict=False)
    mx.eval(exl3_model.parameters())

    leaves = dict(tree_flatten(exl3_model.leaf_modules(), is_leaf=nn.Module.is_module))
    assert sum(isinstance(m, EXL3Linear) for m in leaves.values()) == 14
    assert sum(isinstance(m, EXL3SwitchLinear) for m in leaves.values()) == 3

    # 3. Build dense fp16 reference Glm5NextModel from exact reconstructed weights
    ref_model = Glm5NextModel(args)
    ref_sanitized = ref_model.sanitize({k: mx.array(v) for k, v in dense_weights.items()})
    ref_model.load_weights(list(ref_sanitized.items()), strict=True)
    mx.eval(ref_model.parameters())

    # 4. Verify uncached forward parity (seq=6 <= index_topk=8 AND seq=12 > index_topk=8!)
    for seq_len in (6, 12):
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

    # 5. Verify incremental cached decode matches full-sequence forward (within index_topk=8)
    full_tokens = mx.array([[3, 7, 11, 15, 19, 23]], dtype=mx.int32)
    full_logits = exl3_model(full_tokens)
    mx.eval(full_logits)

    cache = exl3_model.make_cache()
    prefill_logits = exl3_model(full_tokens[:, :4], cache=cache)
    step5_logits = exl3_model(full_tokens[:, 4:5], cache=cache)
    step6_logits = exl3_model(full_tokens[:, 5:6], cache=cache)
    mx.eval(prefill_logits, step5_logits, step6_logits)

    np.testing.assert_allclose(
        np.array(step6_logits.astype(mx.float32)),
        np.array(full_logits[:, 5:6].astype(mx.float32)),
        rtol=2e-2,
        atol=2e-2,
    )

    # 6. Verify sparse top-k cached decode works cleanly past index_topk (total_len = 13 > 8)
    cache2 = exl3_model.make_cache()
    long_prompt = mx.array([list(range(1, 12))], dtype=mx.int32)
    _ = exl3_model(long_prompt, cache=cache2)
    next_tok_logits = exl3_model(mx.array([[42]], dtype=mx.int32), cache=cache2)
    next_tok_logits2 = exl3_model(mx.array([[43]], dtype=mx.int32), cache=cache2)
    mx.eval(next_tok_logits, next_tok_logits2)
    assert next_tok_logits.shape == (1, 1, 256)
    assert np.all(np.isfinite(np.array(next_tok_logits.astype(mx.float32))))
    assert np.all(np.isfinite(np.array(next_tok_logits2.astype(mx.float32))))


def test_real_mia_glm53_config_and_index_key_coverage():
    """Audit 100% key coverage against Mia-AiLab/GLM-5.3-Flash-EXL3-2.5bpw if cached in /tmp."""
    cfg_path = Path("/tmp/glm53_config.json")
    idx_path = Path("/tmp/glm53_index.json")
    if not (cfg_path.exists() and idx_path.exists()):
        return

    cfg = json.loads(cfg_path.read_text())
    args = Glm5NextModelArgs.from_dict(cfg)
    assert args.num_hidden_layers == 45
    assert args.n_routed_experts == 288
    assert args.num_experts_per_tok == 8
    assert args.hc_mult == 4

    # Build a tiny-dim structural twin with the exact 45-layer schedule (KDA/DSA, dense/sparse)
    tiny_args = Glm5NextModelArgs.from_dict(cfg)
    tiny_args.vocab_size = 16
    tiny_args.hidden_size = 16
    tiny_args.intermediate_size = 16
    tiny_args.moe_intermediate_size = 16
    tiny_args.num_attention_heads = 2
    tiny_args.num_key_value_heads = 2
    tiny_args.q_lora_rank = 16
    tiny_args.kv_lora_rank = 16
    tiny_args.qk_nope_head_dim = 8
    tiny_args.v_head_dim = 8
    tiny_args.linear_num_heads = 2
    tiny_args.linear_head_dim = 8
    tiny_args.index_n_heads = 2
    tiny_args.index_head_dim = 8
    tiny_args.n_routed_experts = 2
    model = Glm5NextModel(tiny_args)

    leaf_modules = dict(tree_flatten(model.leaf_modules(), is_leaf=nn.Module.is_module))
    param_keys = set(k for k, _ in tree_flatten(model.parameters()))

    weight_map = json.loads(idx_path.read_text())["weight_map"]
    unmapped: list[str] = []
    for k in weight_map:
        if k.startswith("model.visual."):
            continue
        split = _split_exl3_key(k)
        if split is not None:
            prefix, _ = split
            m = _EXPERT_KEY_RE.match(prefix)
            if m:
                switch_key = f"{m.group(1)}.switch_mlp.{m.group(3)}"
                if switch_key not in leaf_modules:
                    unmapped.append(k)
            elif prefix not in leaf_modules:
                unmapped.append(k)
        else:
            if k not in param_keys:
                unmapped.append(k)

    assert unmapped == [], f"Unmapped Mia-AiLab GLM-5.3-Flash keys: {unmapped[:20]}"


@pytest.mark.parametrize(("hc_mult", "seq_len", "dim"), [(4, 1, 4096), (4, 5, 256), (2, 3, 256)])
def test_mhc_fused_apply_and_next_rmsnorm_parity(hc_mult: int, seq_len: int, dim: int):
    """Verify fused (mhc_apply + next mhc_compute + next RMSNorm) against unfused reference."""
    from mlx_exl3.glm5_kernels import (
        mhc_apply_and_next_rmsnorm_metal,
        mhc_apply_metal,
        mhc_fused_compute_metal,
        mhc_fused_compute_rmsnorm_metal,
    )

    out_p = 2 * hc_mult + hc_mult * hc_mult
    rng = np.random.default_rng(1234 + hc_mult + seq_len)
    hs = mx.array(rng.standard_normal((1, seq_len, hc_mult, dim)).astype(np.float32))
    blk = mx.array((rng.standard_normal((1, seq_len, dim)) * 0.5).astype(np.float16))
    fn0 = mx.array((rng.standard_normal((out_p, hc_mult * dim)) * 0.02).astype(np.float16))
    fn1 = mx.array((rng.standard_normal((out_p, hc_mult * dim)) * 0.02).astype(np.float16))
    b0 = mx.array((rng.standard_normal((out_p,)) * 0.1).astype(np.float32))
    b1 = mx.array((rng.standard_normal((out_p,)) * 0.1).astype(np.float32))
    sc0 = mx.full((3,), 0.05, dtype=mx.float32)
    sc1 = mx.full((3,), 0.05, dtype=mx.float32)
    w0 = mx.array((1.0 + rng.standard_normal((dim,)) * 0.1).astype(np.float16))
    w1 = mx.array((1.0 + rng.standard_normal((dim,)) * 0.1).astype(np.float16))
    kw = dict(hc_mult=hc_mult, sinkhorn_iters=20, hc_eps=1e-6, rms_norm_eps=1e-5)

    p0_r, c0_r, h0_r = mhc_fused_compute_metal(hs, fn0, b0, sc0, **kw)
    h0_ln_r = mx.fast.rms_norm(h0_r, w0, 1e-5)
    ns_r = mhc_apply_metal(hs, blk, p0_r, c0_r)
    p1_r, c1_r, h1_r = mhc_fused_compute_metal(ns_r, fn1, b1, sc1, **kw)
    h1_ln_r = mx.fast.rms_norm(h1_r, w1, 1e-5)

    p0_n, c0_n, h0_ln_n = mhc_fused_compute_rmsnorm_metal(hs, fn0, b0, sc0, w0, **kw)
    ns_n, p1_n, c1_n, h1_ln_n = mhc_apply_and_next_rmsnorm_metal(
        hs, blk, p0_n, c0_n, fn1, b1, sc1, w1, **kw
    )
    mx.eval(h0_ln_r, ns_r, p1_r, c1_r, h1_ln_r, h0_ln_n, ns_n, p1_n, c1_n, h1_ln_n)

    np.testing.assert_allclose(np.array(ns_n), np.array(ns_r), rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(np.array(p1_n), np.array(p1_r), rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(np.array(c1_n), np.array(c1_r), rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(
        np.array(h0_ln_n.astype(mx.float32)), np.array(h0_ln_r.astype(mx.float32)), rtol=1e-2, atol=1e-2
    )
    np.testing.assert_allclose(
        np.array(h1_ln_n.astype(mx.float32)), np.array(h1_ln_r.astype(mx.float32)), rtol=1e-2, atol=1e-2
    )


def test_glm5_next_nocache_streaming_loader_bit_exact(tmp_path: Path):
    """Verify F_NOCACHE pread streaming loader matches standard loader bit-for-bit."""
    from mlx_exl3.loader import _load_streaming_nocache

    model_dir, config, _ = _build_synthetic_glm5_next_dir(tmp_path)
    args = Glm5NextModelArgs.from_dict(config)

    m_std = Glm5NextModel(args)
    exl3_b, reg_std = _collect_weights(model_dir, skip_prefixes=("model.visual.",))
    assert patch_model_with_exl3(m_std, exl3_b) == 17
    m_std.load_weights(list(m_std.sanitize(reg_std).items()), strict=False)
    mx.eval(m_std.parameters())

    m_nc = Glm5NextModel(args)
    n_nc, reg_nc = _load_streaming_nocache(m_nc, model_dir, skip_prefixes=("model.visual.",))
    assert n_nc == 17
    m_nc.load_weights(list(m_nc.sanitize(reg_nc).items()), strict=False)
    mx.eval(m_nc.parameters())

    p_std = dict(tree_flatten(m_std.parameters()))
    p_nc = dict(tree_flatten(m_nc.parameters()))
    assert set(p_std) == set(p_nc)
    for k in p_std:
        np.testing.assert_array_equal(np.array(p_std[k]), np.array(p_nc[k]))

    tokens = mx.array([[1, 5, 12, 3, 9]], dtype=mx.int32)
    y_std = m_std(tokens)
    mx.eval(y_std)
    y_nc = m_nc(tokens)
    mx.eval(y_nc)
    np.testing.assert_array_equal(np.array(y_std), np.array(y_nc))


@pytest.mark.parametrize(("gate_lower_bound", "seq_len"), [(-5.0, 1), (-5.0, 5), (None, 1)])
def test_kda_mega_fused_metal_parity(gate_lower_bound: float | None, seq_len: int):
    """Verify mega-fused KDA (conv1d+silu + forget_gate + beta + recurrence + o_norm + o_proj preHad)."""
    from mlx_exl3.glm5_kernels import kda_fused_metal, kda_mega_fused_metal
    from mlx_exl3.kernels import hadamard_128
    from mlx_exl3.models.glm5_next import Glm5LayerCache, Glm5NextLinearAttention

    args = Glm5NextModelArgs(
        hidden_size=256,
        linear_num_heads=4,
        linear_head_dim=128,
        linear_conv_kernel_size=4,
        linear_gate_lower_bound=gate_lower_bound,
        num_hidden_layers=1,
        layer_types=["linear_attention"],
        mlp_layer_types=["dense"],
        indexer_types=["none"],
    )
    kda = Glm5NextLinearAttention(args, 0)
    rng = np.random.default_rng(4242 + seq_len)
    for m in (kda.f_a_proj, kda.f_b_proj, kda.g_a_proj, kda.g_b_proj, kda.b_proj, kda.conv1d):
        m.weight = mx.array((rng.standard_normal(m.weight.shape) * 0.05).astype(np.float16))
    kda.dt_bias = mx.array((rng.standard_normal(kda.dt_bias.shape) * 0.1).astype(np.float32))
    kda.A_log = mx.array((rng.standard_normal(kda.A_log.shape) * 0.1).astype(np.float32))
    kda.o_norm.weight = mx.array((1.0 + rng.standard_normal(kda.o_norm.weight.shape) * 0.1).astype(np.float32))

    b, h, d = 1, 4, 128
    mixed_qkv = mx.array((rng.standard_normal((b, seq_len, 3 * h * d)) * 0.3).astype(np.float16))
    hs = mx.array((rng.standard_normal((b, seq_len, 256)) * 0.3).astype(np.float16))
    conv_st = mx.array((rng.standard_normal((b, 3, 3 * h * d)) * 0.3).astype(np.float16))
    kda_st = mx.array((rng.standard_normal((b, h, d, d)) * 0.1).astype(np.float32))
    suh_o = mx.array(rng.choice([-1.0, 1.0], size=(h * d,)).astype(np.float16))
    mx.eval(mixed_qkv, hs, conv_st, kda_st, suh_o, kda.parameters())

    c_ref = Glm5LayerCache(2)
    c_ref[0] = conv_st
    c_ref[1] = kda_st
    qkv = kda._causal_conv1d_silu(mixed_qkv, c_ref)
    q, k, v = [t.reshape(b, seq_len, h, d) for t in mx.split(qkv, 3, axis=-1)]
    g = kda._forget_gate(hs)
    beta = mx.sigmoid(kda.b_proj(hs).astype(mx.float32))
    co, ns_ref = kda_fused_metal(q, k, v, g, beta, c_ref[1])
    gate = kda.g_b_proj(kda.g_a_proj(hs)).reshape(b, seq_len, h, d)
    o_ref = hadamard_128(kda.o_norm(co, gate).reshape(b, seq_len, h * d), pre_scale=suh_o)

    w = kda.conv1d.weight.reshape(3 * h * d, 4)
    o_m, cs_m, ns_m = kda_mega_fused_metal(
        mixed_qkv,
        conv_st,
        w,
        kda.f_b_proj(kda.f_a_proj(hs)),
        kda.dt_bias,
        kda.A_log,
        kda.b_proj(hs),
        gate.reshape(b, seq_len, h * d),
        kda.o_norm.weight,
        kda_st,
        num_heads=h,
        head_dim=d,
        conv_kernel_size=4,
        gate_lower_bound=gate_lower_bound,
        rms_norm_eps=kda.o_norm.eps,
        suh_o=suh_o,
    )
    mx.eval(o_ref, c_ref[0], ns_ref, o_m, cs_m, ns_m)
    np.testing.assert_allclose(np.array(o_m.astype(mx.float32)), np.array(o_ref.astype(mx.float32)), rtol=2e-2, atol=2e-2)
    np.testing.assert_allclose(np.array(cs_m.astype(mx.float32)), np.array(c_ref[0].astype(mx.float32)), rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(np.array(ns_m), np.array(ns_ref), rtol=2e-2, atol=1e-2)
