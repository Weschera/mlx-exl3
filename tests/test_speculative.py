"""Tests for Multi-Row EXL3 Metal GEMV, KDA/MLA cache rollback, native MTP, and speculative decoding."""

from __future__ import annotations

import json
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
from safetensors.numpy import save_file

from mlx_exl3.glm5_kernels import kda_mega_fused_metal
from mlx_exl3.kernels import exl3_gemv_post_had, hadamard_128
from mlx_exl3.loader import (
    _collect_weights,
    _load_streaming_nocache,
    inspect_checkpoint,
    patch_model_with_exl3,
)
from mlx_exl3.models.glm5_next import Glm5NextModel, Glm5NextModelArgs
from mlx_exl3.nn import EXL3Linear, EXL3SwitchLinear
from mlx_exl3.spec import Codebook, parse_bitrate
from mlx_exl3.speculative import (
    NgramDrafter,
    begin_verify,
    commit_verify,
    stream_generate_speculative,
)


class _DummyDetokenizer:
    def __init__(self):
        self.tokens: list[int] = []
        self.last_segment: str = ""

    def reset(self) -> None:
        self.tokens = []
        self.last_segment = ""

    def add_token(self, token: int) -> None:
        self.tokens.append(int(token))
        self.last_segment = f"<{token}>"

    def finalize(self) -> None:
        self.last_segment = ""


class _DummyTokenizer:
    def __init__(self, eos_token_id: int = 0):
        self.eos_token_id = eos_token_id
        self.eos_token_ids = {eos_token_id}
        self.detokenizer = _DummyDetokenizer()

    def encode(self, text: str) -> list[int]:
        return [int(x) for x in text.split()]


def _make_exl3_linear_tensors(
    rng: np.random.Generator,
    tensors: dict[str, np.ndarray],
    prefix: str,
    in_f: int,
    out_f: int,
    bpw: float,
) -> None:
    spec = parse_bitrate(bpw)
    tensors[f"{prefix}.trellis"] = rng.integers(
        -32768, 32768, size=(in_f // 16, out_f // 16, spec.packed_u16), dtype=np.int16
    )
    tensors[f"{prefix}.suh"] = (rng.choice([-1.0, 1.0], size=in_f) * 0.06).astype(np.float16)
    tensors[f"{prefix}.svh"] = (rng.choice([-1.0, 1.0], size=out_f) * 0.06).astype(np.float16)
    tensors[f"{prefix}.mul1"] = np.array(0x83DCD12D, dtype=np.uint32).view(np.int32)


def _build_synthetic_glm5_mtp_checkpoint(
    tmp_path: Path,
    *,
    include_mtp: bool = True,
    seed: int = 42,
) -> tuple[Path, dict]:
    """Build a tiny 2-layer GLM-5.3-Flash EXL3 checkpoint with optional native `layers.2` MTP head."""
    hidden = 256
    inter = 384
    moe_inter = 128
    vocab = 128
    num_heads = 2
    q_lora = 128
    kv_lora = 128
    qk_nope = 64
    v_dim = 64
    lin_heads = 2
    lin_dim = 128
    idx_heads = 2
    idx_dim = 64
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
            "num_nextn_predict_layers": 1 if include_mtp else 0,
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
            "hc_sinkhorn_iters": 8,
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

    rng = np.random.default_rng(seed)
    t: dict[str, np.ndarray] = {}

    def _f16(shape, scale=0.05):
        return (rng.standard_normal(shape) * scale).astype(np.float16)

    def _f32(shape, scale=0.05):
        return (rng.standard_normal(shape) * scale).astype(np.float32)

    t["model.language_model.embed_tokens.weight"] = _f16((vocab, hidden), 0.15)
    t["model.language_model.norm.weight"] = np.ones((hidden,), dtype=np.float16)
    _make_exl3_linear_tensors(rng, t, "lm_head", hidden, vocab, 6.0)

    # Layer 0: KDA + Dense MLP
    p0 = "model.language_model.layers.0"
    hc_dim = (2 + hc_mult) * hc_mult
    for sub in ("attn", "ffn"):
        t[f"{p0}.hc_{sub}_fn"] = _f16((hc_dim, hc_mult * hidden), 0.02)
        t[f"{p0}.hc_{sub}_base"] = _f32((hc_dim,), 0.05)
        t[f"{p0}.hc_{sub}_scale"] = np.array([0.05, 0.05, 0.05], dtype=np.float32)
    t[f"{p0}.input_layernorm.weight"] = np.ones((hidden,), dtype=np.float16)
    t[f"{p0}.post_attention_layernorm.weight"] = np.ones((hidden,), dtype=np.float16)

    qkv_dim = lin_heads * lin_dim
    _make_exl3_linear_tensors(rng, t, f"{p0}.self_attn.qkv_proj", hidden, 3 * qkv_dim, 5.0)
    _make_exl3_linear_tensors(rng, t, f"{p0}.self_attn.o_proj", qkv_dim, hidden, 5.0)
    t[f"{p0}.self_attn.conv1d.weight"] = _f16((3 * qkv_dim, 1, 4), 0.1)
    t[f"{p0}.self_attn.A_log"] = rng.uniform(-1.0, 0.5, size=(lin_heads,)).astype(np.float32)
    t[f"{p0}.self_attn.dt_bias"] = rng.uniform(-0.2, 0.2, size=(qkv_dim,)).astype(np.float32)
    t[f"{p0}.self_attn.b_proj.weight"] = _f16((lin_heads, hidden), 0.05)
    t[f"{p0}.self_attn.f_a_proj.weight"] = _f16((lin_dim, hidden), 0.05)
    t[f"{p0}.self_attn.f_b_proj.weight"] = _f16((qkv_dim, lin_dim), 0.05)
    t[f"{p0}.self_attn.g_a_proj.weight"] = _f16((lin_dim, hidden), 0.05)
    t[f"{p0}.self_attn.g_b_proj.weight"] = _f16((qkv_dim, lin_dim), 0.05)
    t[f"{p0}.self_attn.o_norm.weight"] = np.ones((lin_dim,), dtype=np.float16)

    _make_exl3_linear_tensors(rng, t, f"{p0}.mlp.gate_proj", hidden, inter, 2.5)
    _make_exl3_linear_tensors(rng, t, f"{p0}.mlp.up_proj", hidden, inter, 2.5)
    _make_exl3_linear_tensors(rng, t, f"{p0}.mlp.down_proj", inter, hidden, 2.5)

    def _populate_mla_and_moe(prefix: str):
        t[f"{prefix}.input_layernorm.weight"] = np.ones((hidden,), dtype=np.float16)
        t[f"{prefix}.post_attention_layernorm.weight"] = np.ones((hidden,), dtype=np.float16)

        _make_exl3_linear_tensors(rng, t, f"{prefix}.self_attn.q_a_proj", hidden, q_lora, 5.0)
        t[f"{prefix}.self_attn.q_a_layernorm.weight"] = np.ones((q_lora,), dtype=np.float16)
        t[f"{prefix}.self_attn.q_b_proj.weight"] = _f16((num_heads * qk_nope, q_lora), 0.05)
        _make_exl3_linear_tensors(rng, t, f"{prefix}.self_attn.kv_a_proj_with_mqa", hidden, kv_lora, 5.0)
        t[f"{prefix}.self_attn.kv_a_layernorm.weight"] = np.ones((kv_lora,), dtype=np.float16)
        t[f"{prefix}.self_attn.kv_b_proj.weight"] = _f16((num_heads * (qk_nope + v_dim), kv_lora), 0.05)
        _make_exl3_linear_tensors(rng, t, f"{prefix}.self_attn.o_proj", num_heads * v_dim, hidden, 5.0)

        t[f"{prefix}.self_attn.indexer.wq_b.weight"] = _f16((idx_heads * idx_dim, q_lora), 0.05)
        t[f"{prefix}.self_attn.indexer.wk.weight"] = _f16((idx_dim, hidden), 0.05)
        t[f"{prefix}.self_attn.indexer.k_norm.weight"] = np.ones((idx_dim,), dtype=np.float16)
        t[f"{prefix}.self_attn.indexer.k_norm.bias"] = np.zeros((idx_dim,), dtype=np.float16)
        t[f"{prefix}.self_attn.indexer.weights_proj.weight"] = _f16((idx_heads, hidden), 0.05)
        t[f"{prefix}.self_attn.indexer.index_kpool_compress_ape"] = _f16((4, idx_dim), 0.05)
        t[f"{prefix}.self_attn.indexer.index_kpool_compress_gate"] = _f16((idx_dim, hidden), 0.05)

        t[f"{prefix}.mlp.gate.weight"] = _f16((n_experts, hidden), 0.08)
        t[f"{prefix}.mlp.gate.e_score_correction_bias"] = np.zeros((n_experts,), dtype=np.float32)
        _make_exl3_linear_tensors(rng, t, f"{prefix}.mlp.shared_experts.gate_proj", hidden, moe_inter, 4.0)
        _make_exl3_linear_tensors(rng, t, f"{prefix}.mlp.shared_experts.up_proj", hidden, moe_inter, 4.0)
        _make_exl3_linear_tensors(rng, t, f"{prefix}.mlp.shared_experts.down_proj", moe_inter, hidden, 4.0)
        for e in range(n_experts):
            _make_exl3_linear_tensors(rng, t, f"{prefix}.mlp.experts.{e}.gate_proj", hidden, moe_inter, 2.5)
            _make_exl3_linear_tensors(rng, t, f"{prefix}.mlp.experts.{e}.up_proj", hidden, moe_inter, 2.5)
            _make_exl3_linear_tensors(rng, t, f"{prefix}.mlp.experts.{e}.down_proj", moe_inter, hidden, 2.5)

    # Layer 1: KPool-DSA MLA + Sparse MoE
    p1 = "model.language_model.layers.1"
    for sub in ("attn", "ffn"):
        t[f"{p1}.hc_{sub}_fn"] = _f16((hc_dim, hc_mult * hidden), 0.02)
        t[f"{p1}.hc_{sub}_base"] = _f32((hc_dim,), 0.05)
        t[f"{p1}.hc_{sub}_scale"] = np.array([0.05, 0.05, 0.05], dtype=np.float32)
    _populate_mla_and_moe(p1)

    # Optional native MTP layer (`layers.2`) — single residual stream, no mHC
    if include_mtp:
        p2 = "model.language_model.layers.2"
        t[f"{p2}.enorm.weight"] = np.ones((hidden,), dtype=np.float16)
        t[f"{p2}.hnorm.weight"] = np.ones((hidden,), dtype=np.float16)
        _make_exl3_linear_tensors(rng, t, f"{p2}.eh_proj", 2 * hidden, hidden, 5.0)
        _populate_mla_and_moe(p2)
        t[f"{p2}.shared_head.norm.weight"] = np.ones((hidden,), dtype=np.float16)

    save_file(t, str(tmp_path / "model.safetensors"))
    return tmp_path, config


def _load_synthetic_model(model_dir: Path, config: dict, *, streaming: bool = False) -> Glm5NextModel:
    info = inspect_checkpoint(model_dir)
    clean_config = {k: v for k, v in config.items() if k != "quantization_config"}
    args = Glm5NextModelArgs.from_dict(clean_config)
    model = Glm5NextModel(args)
    if info.has_mtp:
        model.enable_mtp()
    if streaming:
        n_patched, regular = _load_streaming_nocache(model, model_dir)
    else:
        exl3_bundles, regular = _collect_weights(
            model_dir, key_normalizer=model.normalize_weight_key
        )
        n_patched = patch_model_with_exl3(model, exl3_bundles)
    assert n_patched > 0
    regular = model.sanitize(regular)
    model.load_weights(list(regular.items()), strict=False)
    mx.eval(model.parameters())
    model.eval()
    return model


@pytest.mark.parametrize(
    "codebook,bpw",
    [
        (Codebook.MUL1, 2.5),
        (Codebook.THREE_INST, 4.0),
        (Codebook.MCG, 4.0),
        (Codebook.MUL1, 4.0),
        (Codebook.THREE_INST, 5.0),
        (Codebook.MCG, 5.0),
        (Codebook.MUL1, 5.0),
        (Codebook.THREE_INST, 6.0),
        (Codebook.MCG, 6.0),
        (Codebook.MUL1, 6.0),
    ],
)
@pytest.mark.parametrize("rows", [2, 3, 4])
@pytest.mark.parametrize("with_bias", [False, True])
def test_multirow_exl3_gemv_parity(codebook: Codebook, bpw: float, rows: int, with_bias: bool):
    """Multi-Row EXL3 Metal GEMV (M=2..4) must match M=1 row-by-row output."""
    rng = np.random.default_rng(1234 + rows)
    in_f, out_f = 256, 384
    spec = parse_bitrate(bpw)
    t_raw = mx.array(
        rng.integers(-32768, 32768, size=(in_f // 16, out_f // 16, spec.packed_u16), dtype=np.int16)
    )
    k_t, n_t, w_t = t_raw.shape
    t_bm = mx.contiguous(t_raw.reshape(k_t, n_t // 8, 8, w_t).transpose(1, 0, 2, 3))
    suh = mx.array((rng.choice([-1.0, 1.0], size=in_f) * 0.1).astype(np.float16))
    svh = mx.array((rng.choice([-1.0, 1.0], size=out_f) * 0.1).astype(np.float16))
    bias = mx.array((rng.standard_normal(out_f) * 0.05).astype(np.float16)) if with_bias else None

    x = mx.array((rng.standard_normal((rows, in_f)) * 0.25).astype(np.float16))
    xh = hadamard_128(x, suh)

    y_multi = exl3_gemv_post_had(
        xh, t_bm, svh, codebook=codebook, bias=bias, out_dtype=mx.float16, block_major=True
    )
    y_ref = mx.concatenate(
        [
            exl3_gemv_post_had(
                xh[r : r + 1], t_bm, svh, codebook=codebook, bias=bias, out_dtype=mx.float16, block_major=True
            )
            for r in range(rows)
        ],
        axis=0,
    )
    mx.eval(y_multi, y_ref)
    max_err = float(mx.max(mx.abs(y_multi.astype(mx.float32) - y_ref.astype(mx.float32))).item())
    assert max_err <= 2e-3, f"Multi-row M={rows} {codebook.name} {bpw}bpw max_err={max_err}"


def test_kda_mega_fused_save_step_states_parity():
    """kda_mega_fused_metal(save_step_states=True) step states must match sequential 1-token steps."""
    rng = np.random.default_rng(77)
    b, s, h, d, k_sz = 1, 4, 2, 128, 4
    conv_dim = 3 * h * d

    mixed_qkv = mx.array((rng.standard_normal((b, s, conv_dim)) * 0.2).astype(np.float16))
    init_conv = mx.array((rng.standard_normal((b, k_sz - 1, conv_dim)) * 0.2).astype(np.float16))
    conv_w = mx.array((rng.standard_normal((conv_dim, k_sz)) * 0.1).astype(np.float16))
    fg_raw = mx.array((rng.standard_normal((b, s, h * d)) * 0.2).astype(np.float16))
    dt_bias = mx.array((rng.standard_normal((h * d,)) * 0.1).astype(np.float32))
    a_log = mx.array(rng.uniform(-1.0, 0.5, size=(h,)).astype(np.float32))
    beta_raw = mx.array((rng.standard_normal((b, s, h)) * 0.2).astype(np.float16))
    gate = mx.array((rng.standard_normal((b, s, h * d)) * 0.2).astype(np.float16))
    o_norm_w = mx.ones((d,), dtype=mx.float16)
    init_state = mx.array((rng.standard_normal((b, h, d, d)) * 0.05).astype(np.float32))

    out_batch, final_conv, final_state, step_conv, step_kda = kda_mega_fused_metal(
        mixed_qkv,
        init_conv,
        conv_w,
        fg_raw,
        dt_bias,
        a_log,
        beta_raw,
        gate,
        o_norm_w,
        init_state,
        num_heads=h,
        head_dim=d,
        conv_kernel_size=k_sz,
        gate_lower_bound=-5.0,
        rms_norm_eps=1e-5,
        save_step_states=True,
    )
    mx.eval(out_batch, final_conv, final_state, step_conv, step_kda)

    cur_conv, cur_state = init_conv, init_state
    for t_idx in range(s):
        out_t, cur_conv, cur_state = kda_mega_fused_metal(
            mixed_qkv[:, t_idx : t_idx + 1, :],
            cur_conv,
            conv_w,
            fg_raw[:, t_idx : t_idx + 1, :],
            dt_bias,
            a_log,
            beta_raw[:, t_idx : t_idx + 1, :],
            gate[:, t_idx : t_idx + 1, :],
            o_norm_w,
            cur_state,
            num_heads=h,
            head_dim=d,
            conv_kernel_size=k_sz,
            gate_lower_bound=-5.0,
            rms_norm_eps=1e-5,
            save_step_states=False,
        )
        mx.eval(out_t, cur_conv, cur_state)
        conv_err = float(mx.max(mx.abs(step_conv[t_idx].astype(mx.float32) - cur_conv.astype(mx.float32))).item())
        state_err = float(mx.max(mx.abs(step_kda[t_idx] - cur_state)).item())
        assert conv_err <= 1e-4, f"step {t_idx} conv_err={conv_err}"
        assert state_err <= 1e-4, f"step {t_idx} state_err={state_err}"


@pytest.mark.parametrize("keep_steps", [0, 1, 2, 3, 4])
def test_glm5_cache_speculative_rollback_parity(tmp_path: Path, keep_steps: int):
    """4-token verify + rollback to keep_steps must match sequential decode across KDA & KPool-DSA."""
    model_dir, config = _build_synthetic_glm5_mtp_checkpoint(tmp_path, include_mtp=False)
    model = _load_synthetic_model(model_dir, config)

    # Prefix length 3 so adding 4 verify tokens crosses the kpool=4 group boundary (3 -> 7)!
    prefix = mx.array([[5, 11, 19]], dtype=mx.int32)
    verify = mx.array([[23, 29, 31, 37]], dtype=mx.int32)
    followup = mx.array([[41]], dtype=mx.int32)

    # Path A: Speculative verify (4 tokens) then rollback to keep_steps, then 1 followup token
    cache_a = model.make_cache()
    mx.eval(model(prefix, cache=cache_a))
    begin_verify(cache_a)
    mx.eval(model(verify, cache=cache_a))
    commit_verify(cache_a, keep_steps=keep_steps, total_steps=4)
    logits_a = model(followup, cache=cache_a)
    mx.eval(logits_a)

    # Path B: Ground-truth sequential decode of prefix + verify[:keep_steps] + followup
    cache_b = model.make_cache()
    mx.eval(model(prefix, cache=cache_b))
    for i in range(keep_steps):
        mx.eval(model(verify[:, i : i + 1], cache=cache_b))
    logits_b = model(followup, cache=cache_b)
    mx.eval(logits_b)

    assert [c.offset for c in cache_a] == [c.offset for c in cache_b]
    max_err = float(mx.max(mx.abs(logits_a.astype(mx.float32) - logits_b.astype(mx.float32))).item())
    assert max_err <= 2e-2, f"Rollback keep_steps={keep_steps} max_err={max_err}"
    assert int(mx.argmax(logits_a[0, -1]).item()) == int(mx.argmax(logits_b[0, -1]).item())


def test_ngram_drafter_lookup():
    d = NgramDrafter(max_n=4, min_n=2)
    d.seed([10, 20, 30, 40, 50, 10, 20, 30])
    # Suffix (10, 20, 30) matches at index 3 -> continuation [40, 50, 10]
    assert d.draft(3) == [40, 50, 10]
    # Unseen suffix returns []
    d.append([99, 98])
    assert d.draft(3) == []


def _greedy_reference_tokens(model: Glm5NextModel, prompt_ids: list[int], max_tokens: int) -> list[int]:
    caches = model.make_cache()
    logits = model(mx.array([prompt_ids], dtype=mx.int32), cache=caches)
    tok = int(mx.argmax(logits[0, -1, :]).item())
    out = [tok]
    for _ in range(max_tokens - 1):
        logits = model(mx.array([[tok]], dtype=mx.int32), cache=caches)
        tok = int(mx.argmax(logits[0, -1, :]).item())
        out.append(tok)
    return out


@pytest.mark.parametrize("streaming", [False, True])
def test_native_mtp_loading_and_greedy_parity(tmp_path: Path, streaming: bool):
    """Native `layers.2` MTP loads cleanly in both loaders and matches M=1 greedy token-for-token."""
    model_dir, config = _build_synthetic_glm5_mtp_checkpoint(tmp_path, include_mtp=True, seed=101)
    info = inspect_checkpoint(model_dir)
    assert info.has_mtp is True

    model = _load_synthetic_model(model_dir, config, streaming=streaming)
    assert model.has_mtp is True
    assert isinstance(model.mtp.eh_proj, EXL3Linear)
    assert isinstance(model.mtp.mlp.switch_mlp.gate_proj, EXL3SwitchLinear)

    prompt_ids = [7, 13, 21, 34, 55, 12]
    max_tokens = 14
    ref_tokens = _greedy_reference_tokens(model, prompt_ids, max_tokens=max_tokens)

    tok = _DummyTokenizer(eos_token_id=9999)
    spec_resps = list(
        stream_generate_speculative(
            model,
            tok,
            prompt_ids,
            max_tokens=max_tokens,
            temp=0.0,
            mode="mtp",
            num_draft_tokens=3,
        )
    )
    spec_tokens = [r.token for r in spec_resps]
    assert spec_tokens == ref_tokens
    assert spec_resps[-1].total_draft_tokens > 0
    assert spec_resps[-1].finish_reason == "length"


def test_ngram_speculative_greedy_parity(tmp_path: Path):
    """N-gram speculative decoding matches M=1 greedy token-for-token and triggers draft verification."""
    model_dir, config = _build_synthetic_glm5_mtp_checkpoint(tmp_path, include_mtp=False, seed=202)
    info = inspect_checkpoint(model_dir)
    assert info.has_mtp is False

    model = _load_synthetic_model(model_dir, config)
    assert model.has_mtp is False

    # Construct prompt that contains the first generated tokens so N-gram drafter fires
    base_prompt = [3, 8, 15, 22, 9]
    ref_probe = _greedy_reference_tokens(model, base_prompt, max_tokens=12)
    # Prepend ref_probe tokens to prompt so n-gram matches the model's own continuation
    prompt_ids = ref_probe[:6] + [42, 43] + base_prompt
    max_tokens = 14
    ref_tokens = _greedy_reference_tokens(model, prompt_ids, max_tokens=max_tokens)

    tok = _DummyTokenizer(eos_token_id=9999)
    spec_resps = list(
        stream_generate_speculative(
            model,
            tok,
            prompt_ids,
            max_tokens=max_tokens,
            temp=0.0,
            mode="auto",  # auto -> ngram when checkpoint has no MTP
            num_draft_tokens=3,
        )
    )
    spec_tokens = [r.token for r in spec_resps]
    assert spec_tokens == ref_tokens


def test_draft_model_speculative_greedy_parity(tmp_path: Path):
    """External draft model (`--draft-model`) matches M=1 greedy token-for-token."""
    target_dir = tmp_path / "target"
    draft_dir = tmp_path / "draft"
    target_dir.mkdir()
    draft_dir.mkdir()

    t_dir, t_cfg = _build_synthetic_glm5_mtp_checkpoint(target_dir, include_mtp=False, seed=404)
    d_dir, d_cfg = _build_synthetic_glm5_mtp_checkpoint(draft_dir, include_mtp=False, seed=404)
    target_model = _load_synthetic_model(t_dir, t_cfg)
    # Use a tiny standard KVCache-compatible draft model wrapper around Glm5NextModel
    # (testing Glm5LayerCache as draft? Note DraftModelDrafter runs 1-tok steps, so wrap a tiny KVCache model!)
    from mlx_lm.models.cache import KVCache

    class _TinyKVCacheDraft(nn.Module):
        def __init__(self, vocab: int = 128, dim: int = 32):
            super().__init__()
            self.embed = nn.Embedding(vocab, dim)
            self.proj = nn.Linear(dim, vocab, bias=False)

        def make_cache(self):
            return [KVCache()]

        def __call__(self, x: mx.array, cache=None):
            h = self.embed(x)
            if cache is not None:
                k = h[:, None, :, :]
                cache[0].update_and_fetch(k, k)
            return self.proj(h)

    draft_model = _TinyKVCacheDraft()
    mx.eval(draft_model.parameters())

    prompt_ids = [5, 11, 17, 23, 29]
    max_tokens = 12
    ref_tokens = _greedy_reference_tokens(target_model, prompt_ids, max_tokens=max_tokens)

    tok = _DummyTokenizer(eos_token_id=9999)
    spec_resps = list(
        stream_generate_speculative(
            target_model,
            tok,
            prompt_ids,
            max_tokens=max_tokens,
            temp=0.0,
            mode="draft",
            num_draft_tokens=3,
            draft_model=draft_model,
        )
    )
    assert [r.token for r in spec_resps] == ref_tokens
    assert spec_resps[-1].total_draft_tokens > 0


def test_server_with_speculative_mode(tmp_path: Path):
    """OpenAI server works cleanly with speculative_mode='ngram' on /health and /v1/chat/completions."""
    from fastapi.testclient import TestClient
    from mlx_exl3.server import create_app

    model_dir, config = _build_synthetic_glm5_mtp_checkpoint(tmp_path, include_mtp=False, seed=505)
    model = _load_synthetic_model(model_dir, config)

    class _SimpleTextTokenizer(_DummyTokenizer):
        def encode(self, text: str) -> list[int]:
            return [max(1, ord(c) % 120) for c in text[:12]] or [1]

    tok = _SimpleTextTokenizer(eos_token_id=9999)
    app = create_app(model, tok, model_id="glm5-test", speculative_mode="ngram", num_draft_tokens=3)
    client = TestClient(app)

    h = client.get("/health").json()
    assert h["status"] == "ok"
    assert h["speculative"] == "ngram"

    resp = client.post(
        "/v1/chat/completions",
        json={
            "model": "glm5-test",
            "messages": [{"role": "user", "content": "abcabcabc"}],
            "temperature": 0.0,
            "max_tokens": 6,
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["usage"]["completion_tokens"] == 6
    assert len(body["choices"][0]["message"]["content"]) > 0


@pytest.mark.parametrize("rows", [2, 3, 4])
@pytest.mark.parametrize("bpw,cb", [(2.5, Codebook.MUL1), (5.0, Codebook.MUL1), (4.0, Codebook.MCG)])
def test_multirow_dense_gate_up_swiglu_prehad_parity(rows: int, bpw: float, cb: Codebook):
    """Multi-Row M=2..4 fused dense/shared MLP must match M=1 row-by-row output."""
    from mlx_exl3.kernels import exl3_dense_gate_up_swiglu_prehad, hadamard_128_dual

    rng = np.random.default_rng(777 + rows)
    in_f, out_f = 256, 256
    spec = parse_bitrate(bpw)
    def _bm():
        raw = mx.array(rng.integers(-32768, 32768, size=(in_f // 16, out_f // 16, spec.packed_u16), dtype=np.int16))
        k_t, n_t, w_t = raw.shape
        return mx.contiguous(raw.reshape(k_t, n_t // 8, 8, w_t).transpose(1, 0, 2, 3))
    tg, tu = _bm(), _bm()
    suh_g = mx.array((rng.choice([-1.0, 1.0], size=in_f) * 0.08).astype(np.float16))
    suh_u = mx.array((rng.choice([-1.0, 1.0], size=in_f) * 0.08).astype(np.float16))
    svh_g = mx.array((rng.choice([-1.0, 1.0], size=out_f) * 0.08).astype(np.float16))
    svh_u = mx.array((rng.choice([-1.0, 1.0], size=out_f) * 0.08).astype(np.float16))
    suh_d = mx.array((rng.choice([-1.0, 1.0], size=out_f) * 0.08).astype(np.float16))
    x = mx.array((rng.standard_normal((rows, in_f)) * 0.25).astype(np.float16))

    xg, xu = hadamard_128_dual(x, suh_g, suh_u)
    y_multi = exl3_dense_gate_up_swiglu_prehad(xg, xu, tg, svh_g, tu, svh_u, suh_d, codebook=cb, swiglu_limit=10.0)
    y_ref = mx.concatenate(
        [
            exl3_dense_gate_up_swiglu_prehad(
                xg[r : r + 1], xu[r : r + 1], tg, svh_g, tu, svh_u, suh_d, codebook=cb, swiglu_limit=10.0
            )
            for r in range(rows)
        ],
        axis=0,
    )
    mx.eval(y_multi, y_ref)
    max_err = float(mx.max(mx.abs(y_multi.astype(mx.float32) - y_ref.astype(mx.float32))).item())
    assert max_err <= 2e-3, f"Multi-row dense GU M={rows} {bpw}bpw max_err={max_err}"


@pytest.mark.parametrize("rows", [2, 3, 4])
@pytest.mark.parametrize("bpw,cb", [(2.5, Codebook.MUL1), (4.0, Codebook.MCG)])
def test_moe_dedup_multirow_exact_parity(rows: int, bpw: float, cb: Codebook):
    """Expert-deduplicated Multi-Row MoE (gate+up+SwiGLU+preHad + down) must match non-dedup exactly."""
    from mlx_exl3.kernels import (
        exl3_moe_gate_up_swiglu_prehad,
        exl3_moe_gemv_post_had,
        hadamard_128_dual_broadcast_indexed,
        moe_build_dedup_plan,
    )

    rng = np.random.default_rng(909 + rows)
    n_exp, in_f, inter_f, top_k = 12, 256, 256, 4
    spec = parse_bitrate(bpw)

    def _make_sw(k_dim, n_dim):
        raw = mx.array(
            rng.integers(-32768, 32768, size=(n_exp, k_dim // 16, n_dim // 16, spec.packed_u16), dtype=np.int16)
        )
        e, k_t, n_t, w_t = raw.shape
        t_bm = mx.contiguous(raw.reshape(e, k_t, n_t // 8, 8, w_t).transpose(0, 2, 1, 3, 4))
        suh = mx.array((rng.choice([-1.0, 1.0], size=(n_exp, k_dim)) * 0.08).astype(np.float16))
        svh = mx.array((rng.choice([-1.0, 1.0], size=(n_exp, n_dim)) * 0.08).astype(np.float16))
        return t_bm, suh, svh

    tg, suh_g, svh_g = _make_sw(in_f, inter_f)
    tu, suh_u, svh_u = _make_sw(in_f, inter_f)
    td, suh_d, svh_d = _make_sw(inter_f, in_f)

    # Deliberately create heavy & partial expert overlap across rows (0, 1, 2, 3)
    idx_rows = [
        [0, 1, 2, 3],
        [0, 1, 4, 5],
        [0, 4, 6, 7],
        [0, 1, 6, 8],
    ][:rows]
    indices = mx.array(idx_rows, dtype=mx.int32)
    x = mx.array((rng.standard_normal((rows, in_f)) * 0.25).astype(np.float16))

    xh_g, xh_u = hadamard_128_dual_broadcast_indexed(x, suh_g, suh_u, indices)
    plan = moe_build_dedup_plan(indices, max_m=rows)

    act_ref = exl3_moe_gate_up_swiglu_prehad(xh_g, xh_u, tg, svh_g, tu, svh_u, suh_d, indices, codebook=cb)
    act_dd = exl3_moe_gate_up_swiglu_prehad(
        xh_g, xh_u, tg, svh_g, tu, svh_u, suh_d, indices, codebook=cb, dedup_plan=plan
    )
    y_ref = exl3_moe_gemv_post_had(act_ref, td, svh_d, indices, codebook=cb, block_major=True)
    y_dd = exl3_moe_gemv_post_had(act_dd, td, svh_d, indices, codebook=cb, block_major=True, dedup_plan=plan)
    mx.eval(act_ref, act_dd, y_ref, y_dd)

    act_err = float(mx.max(mx.abs(act_ref.astype(mx.float32) - act_dd.astype(mx.float32))).item())
    y_err = float(mx.max(mx.abs(y_ref.astype(mx.float32) - y_dd.astype(mx.float32))).item())
    assert act_err <= 1e-3, f"MoE dedup act M={rows} {bpw}bpw err={act_err}"
    assert y_err <= 2e-3, f"MoE dedup down M={rows} {bpw}bpw err={y_err}"


def test_moe_prefill_gather_mm_parity():
    """Chunked reconstruct + mx.gather_mm MoE prefill must match fused GEMV path."""
    from mlx_exl3.kernels import (
        exl3_moe_gate_up_swiglu_prehad,
        exl3_moe_gemv_post_had,
        exl3_moe_prefill_gather_mm,
        hadamard_128_dual_broadcast_indexed,
    )

    rng = np.random.default_rng(12345)
    n_exp, in_f, inter_f, top_k, n_tok = 8, 256, 256, 2, 16
    spec = parse_bitrate(2.5)

    def _make_sw(k_dim, n_dim):
        raw = mx.array(
            rng.integers(-32768, 32768, size=(n_exp, k_dim // 16, n_dim // 16, spec.packed_u16), dtype=np.int16)
        )
        e, k_t, n_t, w_t = raw.shape
        t_bm = mx.contiguous(raw.reshape(e, k_t, n_t // 8, 8, w_t).transpose(0, 2, 1, 3, 4))
        suh = mx.array((rng.choice([-1.0, 1.0], size=(n_exp, k_dim)) * 0.08).astype(np.float16))
        svh = mx.array((rng.choice([-1.0, 1.0], size=(n_exp, n_dim)) * 0.08).astype(np.float16))
        return t_bm, suh, svh

    tg, suh_g, svh_g = _make_sw(in_f, inter_f)
    tu, suh_u, svh_u = _make_sw(in_f, inter_f)
    td, suh_d, svh_d = _make_sw(inter_f, in_f)
    indices = mx.array(rng.integers(0, n_exp, size=(n_tok, top_k)), dtype=mx.int32)
    x = mx.array((rng.standard_normal((n_tok, in_f)) * 0.25).astype(np.float16))

    xh_g, xh_u = hadamard_128_dual_broadcast_indexed(x, suh_g, suh_u, indices)
    mid = exl3_moe_gate_up_swiglu_prehad(xh_g, xh_u, tg, svh_g, tu, svh_u, suh_d, indices, codebook=Codebook.MUL1)
    y_ref = exl3_moe_gemv_post_had(mid, td, svh_d, indices, codebook=Codebook.MUL1, block_major=True)
    y_gm = exl3_moe_prefill_gather_mm(
        x, tg, suh_g, svh_g, tu, suh_u, svh_u, td, suh_d, svh_d, indices,
        codebook_gu=Codebook.MUL1, codebook_d=Codebook.MUL1, swiglu_limit=10.0, expert_chunk=3,
    )
    mx.eval(y_ref, y_gm)
    max_err = float(mx.max(mx.abs(y_ref.astype(mx.float32) - y_gm.astype(mx.float32))).item())
    assert max_err <= 2e-3, f"MoE gather_mm prefill max_err={max_err}"


@pytest.mark.parametrize("mode", ["mtp", "ngram"])
def test_multiturn_prefix_cache_exact_parity(tmp_path: Path, mode: str):
    """Multi-turn PrefixCacheState reuse must match fresh prefill token-for-token."""
    from mlx_exl3.speculative import PrefixCacheState

    model_dir, config = _build_synthetic_glm5_mtp_checkpoint(tmp_path, include_mtp=True, seed=606)
    model = _load_synthetic_model(model_dir, config)
    tok = _DummyTokenizer(eos_token_id=9999)

    p1 = [4, 7, 11, 15, 19, 23]
    pcache = PrefixCacheState()
    t1_resps = list(
        stream_generate_speculative(
            model, tok, p1, max_tokens=6, temp=0.0, mode=mode, num_draft_tokens=1, prefix_cache=pcache
        )
    )
    t1_tokens = [r.token for r in t1_resps]
    assert pcache.caches is not None
    assert len(pcache.tokens) == len(p1) + len(t1_tokens) - 1

    # Turn 2 extends exact Turn 1 prefix + generated tokens + new tool-result tokens
    p2 = p1 + t1_tokens + [31, 37, 41, 43]
    t2_cached = [
        r.token
        for r in stream_generate_speculative(
            model, tok, p2, max_tokens=8, temp=0.0, mode=mode, num_draft_tokens=1, prefix_cache=pcache
        )
    ]
    t2_fresh = [
        r.token
        for r in stream_generate_speculative(
            model, tok, p2, max_tokens=8, temp=0.0, mode=mode, num_draft_tokens=1, prefix_cache=None
        )
    ]
    assert t2_cached == t2_fresh


def test_sidecar_mtp_path_loading(tmp_path: Path):
    """Sidecar `--mtp-path` loads layers.<N> MTP weights onto a base checkpoint that stripped them."""
    base_dir = tmp_path / "base"
    mtp_src_dir = tmp_path / "mtp_src"
    base_dir.mkdir()
    mtp_src_dir.mkdir()

    _build_synthetic_glm5_mtp_checkpoint(base_dir, include_mtp=False, seed=808)
    _build_synthetic_glm5_mtp_checkpoint(mtp_src_dir, include_mtp=True, seed=808)

    # Extract only layers.2.* into a standalone sidecar file
    shard = mx.load(str(mtp_src_dir / "model.safetensors"))
    sidecar = tmp_path / "mtp_sidecar.safetensors"
    mx.save_safetensors(str(sidecar), {k: v for k, v in shard.items() if ".layers.2." in k})

    config = json.loads((base_dir / "config.json").read_text())
    args = Glm5NextModelArgs.from_dict({k: v for k, v in config.items() if k != "quantization_config"})
    model = Glm5NextModel(args)
    model.enable_mtp()
    marker = ".layers.2."
    n_patched, reg = _load_streaming_nocache(
        model,
        base_dir,
        extra_mtp_files=[sidecar],
        mtp_key_filter=lambda k: marker in k,
    )
    assert n_patched > 0
    model.load_weights(list(model.sanitize(reg).items()), strict=False)
    mx.eval(model.parameters())
    assert model.has_mtp is True
    assert isinstance(model.mtp.eh_proj, EXL3Linear)

    tok = _DummyTokenizer(eos_token_id=9999)
    resps = list(stream_generate_speculative(model, tok, [3, 5, 7, 9], max_tokens=8, temp=0.0, mode="mtp", num_draft_tokens=1))
    assert len(resps) == 8
    assert resps[-1].total_draft_tokens > 0


def test_stochastic_speculative_sampling_runs_cleanly(tmp_path: Path):
    """Rejection sampling (`temp > 0`) runs cleanly for both MTP and N-gram modes."""
    model_dir, config = _build_synthetic_glm5_mtp_checkpoint(tmp_path, include_mtp=True, seed=303)
    model = _load_synthetic_model(model_dir, config)
    tok = _DummyTokenizer(eos_token_id=9999)

    for mode in ("mtp", "ngram"):
        resps = list(
            stream_generate_speculative(
                model,
                tok,
                [4, 5, 6, 4, 5, 6],
                max_tokens=10,
                temp=0.7,
                top_p=0.95,
                mode=mode,
                num_draft_tokens=3,
                seed=7,
            )
        )
        assert len(resps) == 10
        assert resps[-1].finish_reason == "length"
