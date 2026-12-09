"""MLX implementation of GLM-5.3-Flash (`glm5_next` / `Glm5NextForConditionalGeneration`).

Supports the exact text backbone of Mia-AiLab/GLM-5.3-Flash-EXL3 checkpoints:
  - Manifold-Constrained Hyper-Connections (mHC) with Sinkhorn-Knopp mixing
    (`hc_attn_{fn,base,scale}`, `hc_ffn_{fn,base,scale}`) and unweighted mean collapse.
  - Kimi Delta Attention (KDA) linear attention layers (34/45 layers) with fused
    `qkv_proj`, causal depthwise `conv1d`, per-channel forget gate, and gated RMSNorm.
  - NoPE Multi-head Latent Attention with KPool-compressed DeepSeek Sparse Attention
    (DSA) indexer (11/45 layers) and compressed latent KV caching.
  - Clamped SwiGLU (`swiglu_limit`) dense MLPs (layers 0..2) and sigmoid `noaux_tc`
    288-expert MoE (`SwitchLinear` -> `EXL3SwitchLinear`) + shared expert (layers 3..44).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models.cache import ArraysCache
from mlx_lm.models.switch_layers import SwitchLinear

from ..glm5_kernels import (
    kda_fused_metal,
    kda_mega_fused_metal,
    mhc_apply_and_next_rmsnorm_metal,
    mhc_apply_metal,
    mhc_fused_compute_metal,
    mhc_fused_compute_rmsnorm_metal,
)
from ..kernels import (
    exl3_dense_gate_up_swiglu_prehad,
    exl3_gemv_post_had,
    exl3_moe_gate_up_swiglu_prehad,
    exl3_moe_gemv_post_had,
    exl3_moe_prefill_gather_mm,
    hadamard_128_dual,
    hadamard_128_dual_broadcast_indexed,
    moe_build_dedup_plan,
)
from ..nn import EXL3Linear, EXL3SwitchLinear


class Glm5LayerCache(ArraysCache):
    """mlx-lm compatible cache storing per-layer KDA or KPool-DSA state plus offset.

    Supports O(1) exact rollback for speculative / MTP multi-token verification via
    `begin_speculative_verify()` and `commit_speculative_step(keep_steps, total_steps)`.
    """

    def __init__(self, size: int):
        super().__init__(size)
        self._size: int = size
        self.offset: int = 0
        self.record_steps: bool = False
        self._spec_prev_offset: int = 0
        self._spec_prev_conv: mx.array | None = None
        self._spec_prev_state: mx.array | None = None
        self._step_conv_states: mx.array | None = None
        self._step_kda_states: mx.array | None = None
        self._spec_prev_k_groups: mx.array | None = None
        self._spec_prev_tail: mx.array | None = None
        self._last_kg_new: mx.array | None = None
        self._last_indexer: Any = None

    def begin_speculative_verify(self) -> None:
        """Snapshot pre-verify metadata so rejected speculative tokens can be rolled back."""
        self.record_steps = True
        self._spec_prev_offset = self.offset
        if self._size == 2:
            self._spec_prev_conv = self[0]
            self._spec_prev_state = self[1]
            self._step_conv_states = None
            self._step_kda_states = None
        elif self._size == 3:
            self._spec_prev_k_groups = self[1]
            self._spec_prev_tail = self[2]
            self._last_kg_new = None
            self._last_indexer = None

    def commit_speculative_step(self, keep_steps: int, total_steps: int) -> None:
        """Keep the first `keep_steps` of the last `total_steps` verified tokens."""
        self.record_steps = False
        if keep_steps < total_steps:
            self.offset = self._spec_prev_offset + keep_steps
            if self._size == 2:
                if keep_steps == 0:
                    self[0] = self._spec_prev_conv
                    self[1] = self._spec_prev_state
                elif self._step_conv_states is not None and self._step_kda_states is not None:
                    self[0] = self._step_conv_states[keep_steps - 1]
                    self[1] = self._step_kda_states[keep_steps - 1]
                else:
                    raise RuntimeError("KDA speculative rollback requested without recorded step states")
            elif self._size == 3:
                if self[0] is not None:
                    self[0] = self[0][:, : self.offset, :] if self.offset > 0 else None
                if self._last_indexer is not None and self._last_kg_new is not None:
                    if keep_steps == 0:
                        self[1] = self._spec_prev_k_groups
                        self[2] = self._spec_prev_tail
                    else:
                        k_groups, new_tail = self._last_indexer.update_kpool(
                            self._last_kg_new[:, :keep_steps, :],
                            self._spec_prev_k_groups,
                            self._spec_prev_tail,
                        )
                        self[1] = k_groups
                        self[2] = new_tail

        # Release temporary speculative snapshots immediately
        self._spec_prev_conv = None
        self._spec_prev_state = None
        self._step_conv_states = None
        self._step_kda_states = None
        self._spec_prev_k_groups = None
        self._spec_prev_tail = None
        self._last_kg_new = None
        self._last_indexer = None


@dataclass
class Glm5NextModelArgs:
    """Configuration dataclass for GLM-5.3-Flash (`glm5_next` / `glm5_next_text`)."""

    model_type: str = "glm5_next"
    vocab_size: int = 154880
    hidden_size: int = 4096
    intermediate_size: int = 12288
    moe_intermediate_size: int = 2048
    num_hidden_layers: int = 45
    num_attention_heads: int = 64
    num_key_value_heads: int = 64
    q_lora_rank: int = 1536
    kv_lora_rank: int = 512
    qk_nope_head_dim: int = 256
    qk_rope_head_dim: int = 0
    v_head_dim: int = 256
    rms_norm_eps: float = 1e-5
    attention_bias: bool = False
    tie_word_embeddings: bool = False

    # Layer schedule
    layer_types: list[str] = field(default_factory=list)
    mlp_layer_types: list[str] = field(default_factory=list)
    indexer_types: list[str] = field(default_factory=list)
    first_k_dense_replace: int = 3

    # KDA linear attention
    linear_num_heads: int = 64
    linear_head_dim: int = 128
    linear_conv_kernel_size: int = 4
    linear_gate_lower_bound: float | None = -5.0

    # KPool-DSA indexer
    index_n_heads: int = 32
    index_head_dim: int = 128
    index_topk: int = 2048
    index_kpool: int = 4
    index_kpool_always_select_tail: bool = True

    # mHC hyper-connections
    hc_mult: int = 4
    hc_sinkhorn_iters: int = 20
    hc_eps: float = 1e-6

    # MoE routing & SwiGLU clamp
    n_routed_experts: int = 288
    n_shared_experts: int = 1
    num_experts_per_tok: int = 8
    routed_scaling_factor: float = 2.5
    norm_topk_prob: bool = True
    n_group: int = 1
    topk_group: int = 1
    swiglu_limit: float = 10.0
    num_nextn_predict_layers: int = 0

    @classmethod
    def from_dict(cls, params: dict[str, Any]) -> Glm5NextModelArgs:
        text = params.get("text_config", params)
        la = text.get("linear_attn_config", {})
        num_layers = int(text.get("num_hidden_layers", 45))
        first_k = int(text.get("first_k_dense_replace", 3))

        layer_types = list(text.get("layer_types") or [])
        if not layer_types:
            full_set = set(la.get("full_attn_layers", []))
            layer_types = [
                "deepseek_sparse_attention" if i in full_set else "linear_attention"
                for i in range(num_layers)
            ]

        mlp_types = list(text.get("mlp_layer_types") or [])
        if not mlp_types:
            mlp_types = ["dense" if i < first_k else "sparse" for i in range(num_layers)]

        indexer_types = list(text.get("indexer_types") or ["full"] * num_layers)

        return cls(
            model_type=str(params.get("model_type", "glm5_next")),
            vocab_size=int(text.get("vocab_size", 154880)),
            hidden_size=int(text.get("hidden_size", 4096)),
            intermediate_size=int(text.get("intermediate_size", 12288)),
            moe_intermediate_size=int(text.get("moe_intermediate_size", 2048)),
            num_hidden_layers=num_layers,
            num_attention_heads=int(text.get("num_attention_heads", 64)),
            num_key_value_heads=int(text.get("num_key_value_heads", 64)),
            q_lora_rank=int(text.get("q_lora_rank", 1536)),
            kv_lora_rank=int(text.get("kv_lora_rank", 512)),
            qk_nope_head_dim=int(text.get("qk_nope_head_dim", 256)),
            qk_rope_head_dim=int(text.get("qk_rope_head_dim", 0)),
            v_head_dim=int(text.get("v_head_dim", 256)),
            rms_norm_eps=float(text.get("rms_norm_eps", 1e-5)),
            attention_bias=bool(text.get("attention_bias", False)),
            tie_word_embeddings=bool(
                params.get("tie_word_embeddings", text.get("tie_word_embeddings", False))
            ),
            layer_types=layer_types,
            mlp_layer_types=mlp_types,
            indexer_types=indexer_types,
            first_k_dense_replace=first_k,
            linear_num_heads=int(la.get("num_heads", 64)),
            linear_head_dim=int(la.get("head_dim", 128)),
            linear_conv_kernel_size=int(la.get("short_conv_kernel_size", 4)),
            linear_gate_lower_bound=la.get("gate_lower_bound", -5.0),
            index_n_heads=int(text.get("index_n_heads", 32)),
            index_head_dim=int(text.get("index_head_dim", 128)),
            index_topk=int(text.get("index_topk", 2048)),
            index_kpool=int(text.get("index_kpool", 4)),
            index_kpool_always_select_tail=bool(text.get("index_kpool_always_select_tail", True)),
            hc_mult=int(text.get("hc_mult", 4)),
            hc_sinkhorn_iters=int(text.get("hc_sinkhorn_iters", 20)),
            hc_eps=float(text.get("hc_eps", 1e-6)),
            n_routed_experts=int(text.get("n_routed_experts", text.get("num_local_experts", 288))),
            n_shared_experts=int(text.get("n_shared_experts", 1)),
            num_experts_per_tok=int(text.get("num_experts_per_tok", 8)),
            routed_scaling_factor=float(text.get("routed_scaling_factor", 2.5)),
            norm_topk_prob=bool(text.get("norm_topk_prob", True)),
            n_group=int(text.get("n_group", 1)),
            topk_group=int(text.get("topk_group", 1)),
            swiglu_limit=float(text.get("swiglu_limit", 10.0)),
            num_nextn_predict_layers=int(text.get("num_nextn_predict_layers", 0)),
        )


@mx.compile
def _clamped_swiglu_compiled(gate: mx.array, up: mx.array, limit: mx.array) -> mx.array:
    gate = mx.minimum(gate, limit)
    up = mx.clip(up, -limit, limit)
    return nn.silu(gate) * up


def _clamped_swiglu(gate: mx.array, up: mx.array, limit: float) -> mx.array:
    if limit > 0.0:
        return _clamped_swiglu_compiled(gate, up, mx.array(limit, dtype=gate.dtype))
    return nn.silu(gate) * up


@mx.compile
def _rmsnorm_gated_compiled(x: mx.array, gate: mx.array, weight: mx.array, eps: float) -> mx.array:
    xf = x.astype(mx.float32)
    xf = xf * mx.rsqrt(mx.mean(xf * xf, axis=-1, keepdims=True) + eps)
    xf = xf * weight.astype(mx.float32) * mx.sigmoid(gate.astype(mx.float32))
    return xf.astype(x.dtype)


@mx.compile
def _conv1d_step_silu_compiled(x_ext: mx.array, w_t: mx.array) -> mx.array:
    return nn.silu(mx.sum(x_ext * w_t, axis=1, keepdims=True))


@mx.compile
def _forget_gate_softplus_compiled(fg: mx.array, dt_bias: mx.array, a_log: mx.array) -> mx.array:
    g = fg.astype(mx.float32) + dt_bias.astype(mx.float32)
    g = g.reshape(fg.shape[0], fg.shape[1], a_log.shape[0], -1)
    decay_rate = mx.exp(a_log.astype(mx.float32)).reshape(1, 1, a_log.shape[0], 1)
    g_sp = mx.where(g > 20.0, g, mx.log(1.0 + mx.exp(g)))
    return -decay_rate * g_sp


def _l2norm_fp32(x: mx.array, eps: float = 1e-6) -> mx.array:
    inv_norm = mx.sqrt(mx.sum(x * x, axis=-1, keepdims=True) + eps)
    return x / inv_norm


def _mhc_compute(
    hidden_streams: mx.array,
    fn: mx.array,
    base: mx.array,
    scale: mx.array,
    *,
    hc_mult: int,
    sinkhorn_iters: int,
    hc_eps: float,
    rms_norm_eps: float,
) -> tuple[mx.array, mx.array, mx.array]:
    """Compute mHC (post, comb, collapsed) in a single fused Metal dispatch."""
    return mhc_fused_compute_metal(
        hidden_streams,
        fn,
        base,
        scale,
        hc_mult=hc_mult,
        sinkhorn_iters=sinkhorn_iters,
        hc_eps=hc_eps,
        rms_norm_eps=rms_norm_eps,
    )


def _mhc_apply(
    residual: mx.array,
    block_out: mx.array,
    post: mx.array,
    comb: mx.array,
) -> mx.array:
    return mhc_apply_metal(residual, block_out, post, comb)


# ---------------------------------------------------------------------------
# MLP & MoE blocks
# ---------------------------------------------------------------------------

@mx.compile
def _moe_combine_compiled(y: mx.array, weights: mx.array) -> mx.array:
    return mx.sum(y * weights[..., None], axis=-2)


@mx.compile
def _moe_combine_add_compiled(y: mx.array, weights: mx.array, shared: mx.array) -> mx.array:
    return mx.sum(y * weights[..., None], axis=-2) + shared


class Glm5NextMLP(nn.Module):
    """Clamped-SwiGLU dense MLP (layers 0..2 and shared expert)."""

    def __init__(self, hidden_size: int, intermediate_size: int, swiglu_limit: float = 10.0):
        super().__init__()
        self.swiglu_limit = swiglu_limit
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        # Fused Split-K EXL3 dense MLP path for decode (eliminates 3 dispatches + runs gate & up concurrently!)
        if (
            isinstance(self.gate_proj, EXL3Linear)
            and isinstance(self.up_proj, EXL3Linear)
            and isinstance(self.down_proj, EXL3Linear)
            and self.gate_proj.block_major
            and self.up_proj.block_major
            and self.down_proj.block_major
            and self.gate_proj.bitrate == self.up_proj.bitrate
            and self.gate_proj.codebook == self.up_proj.codebook
            and "bias" not in self.gate_proj
            and "bias" not in self.up_proj
        ):
            orig_lead = x.shape[:-1]
            rows = 1
            for dim_s in orig_lead:
                rows *= dim_s
            if rows <= self.gate_proj.gemv_threshold:
                xh_g, xh_u = hadamard_128_dual(x, self.gate_proj["suh"], self.up_proj["suh"])
                act_h = exl3_dense_gate_up_swiglu_prehad(
                    xh_g,
                    xh_u,
                    self.gate_proj["trellis"],
                    self.gate_proj["svh"],
                    self.up_proj["trellis"],
                    self.up_proj["svh"],
                    self.down_proj["suh"],
                    codebook=self.gate_proj.codebook,
                    swiglu_limit=self.swiglu_limit,
                )
                down_bias = self.down_proj["bias"] if "bias" in self.down_proj else None
                y = exl3_gemv_post_had(
                    act_h,
                    self.down_proj["trellis"],
                    self.down_proj["svh"],
                    codebook=self.down_proj.codebook,
                    bias=down_bias,
                    out_dtype=x.dtype,
                    block_major=True,
                )
                return y.reshape(*orig_lead, self.down_proj.out_features)

        return self.down_proj(_clamped_swiglu(self.gate_proj(x), self.up_proj(x), self.swiglu_limit))


class Glm5NextRouter(nn.Module):
    """Sigmoid noaux_tc router matching `mlp.gate.{weight,e_score_correction_bias}`."""

    def __init__(self, args: Glm5NextModelArgs):
        super().__init__()
        self.top_k = args.num_experts_per_tok
        self.num_experts = args.n_routed_experts
        self.routed_scaling_factor = args.routed_scaling_factor
        self.norm_topk_prob = args.norm_topk_prob
        self.weight = mx.zeros((args.n_routed_experts, args.hidden_size), dtype=mx.float32)
        self.e_score_correction_bias = mx.zeros((args.n_routed_experts,), dtype=mx.float32)

    def __call__(self, x: mx.array) -> tuple[mx.array, mx.array]:
        logits = x.astype(mx.float32) @ self.weight.astype(mx.float32).T
        scores = mx.sigmoid(logits)
        choice_scores = scores + self.e_score_correction_bias.astype(mx.float32)
        topk_idx = mx.argpartition(-choice_scores, kth=self.top_k - 1, axis=-1)[..., : self.top_k]
        topk_weights = mx.take_along_axis(scores, topk_idx, axis=-1)
        if self.norm_topk_prob:
            topk_weights = topk_weights / (mx.sum(topk_weights, axis=-1, keepdims=True) + 1e-20)
        topk_weights = (topk_weights * self.routed_scaling_factor).astype(x.dtype)
        return topk_idx, topk_weights


class Glm5NextSwitchMLP(nn.Module):
    """Stacked MoE expert projections (patched automatically into EXL3SwitchLinear)."""

    def __init__(self, args: Glm5NextModelArgs):
        super().__init__()
        self.swiglu_limit = args.swiglu_limit
        self.gate_proj = SwitchLinear(
            args.hidden_size, args.moe_intermediate_size, args.n_routed_experts, bias=False
        )
        self.up_proj = SwitchLinear(
            args.hidden_size, args.moe_intermediate_size, args.n_routed_experts, bias=False
        )
        self.down_proj = SwitchLinear(
            args.moe_intermediate_size, args.hidden_size, args.n_routed_experts, bias=False
        )

    def __call__(self, x: mx.array, indices: mx.array) -> mx.array:
        # Ultra-fast 3-kernel fused EXL3 MoE path (eliminates 10 kernel launches + 8x input copy!)
        if (
            isinstance(self.gate_proj, EXL3SwitchLinear)
            and isinstance(self.up_proj, EXL3SwitchLinear)
            and isinstance(self.down_proj, EXL3SwitchLinear)
            and self.gate_proj.block_major
            and self.up_proj.block_major
            and self.down_proj.block_major
            and self.gate_proj.bitrate == self.up_proj.bitrate
            and self.gate_proj.codebook == self.up_proj.codebook
            and "bias" not in self.gate_proj
            and "bias" not in self.up_proj
        ):
            orig_batch = x.shape[:-1]
            top_k = indices.shape[-1]
            n_tok = 1
            for d_b in orig_batch:
                n_tok *= d_b
            down_bias = self.down_proj["bias"] if "bias" in self.down_proj else None
            # Large-batch prefill fast path: chunked expert reconstruction + Metal Steel gather_mm
            if n_tok >= 256:
                y = exl3_moe_prefill_gather_mm(
                    x,
                    self.gate_proj["trellis"],
                    self.gate_proj["suh"],
                    self.gate_proj["svh"],
                    self.up_proj["trellis"],
                    self.up_proj["suh"],
                    self.up_proj["svh"],
                    self.down_proj["trellis"],
                    self.down_proj["suh"],
                    self.down_proj["svh"],
                    indices,
                    codebook_gu=self.gate_proj.codebook,
                    codebook_d=self.down_proj.codebook,
                    swiglu_limit=self.swiglu_limit,
                    down_bias=down_bias,
                    expert_chunk=16,
                )
                return y.reshape(*orig_batch, top_k, self.down_proj.output_dims)

            use_dedup = (
                n_tok * top_k <= 32
                and (
                    (3 <= n_tok <= 4)
                    or (n_tok == 2 and self.gate_proj.num_experts <= 128)
                )
            )
            dedup_plan = moe_build_dedup_plan(indices, max_m=n_tok) if use_dedup else None
            xh_g, xh_u = hadamard_128_dual_broadcast_indexed(
                x, self.gate_proj["suh"], self.up_proj["suh"], indices
            )
            act_h = exl3_moe_gate_up_swiglu_prehad(
                xh_g,
                xh_u,
                self.gate_proj["trellis"],
                self.gate_proj["svh"],
                self.up_proj["trellis"],
                self.up_proj["svh"],
                self.down_proj["suh"],
                indices,
                codebook=self.gate_proj.codebook,
                swiglu_limit=self.swiglu_limit,
                dedup_plan=dedup_plan,
            )
            y = exl3_moe_gemv_post_had(
                act_h,
                self.down_proj["trellis"],
                self.down_proj["svh"],
                indices,
                codebook=self.down_proj.codebook,
                bias=down_bias,
                out_dtype=x.dtype,
                block_major=True,
                dedup_plan=dedup_plan,
            )
            return y.reshape(*orig_batch, top_k, self.down_proj.output_dims)

        x_in = mx.expand_dims(x, (-2, -3))
        gate = self.gate_proj(x_in, indices)
        up = self.up_proj(x_in, indices)
        act = _clamped_swiglu(gate, up, self.swiglu_limit)
        return self.down_proj(act, indices).squeeze(-2)


class Glm5NextMoE(nn.Module):
    """288-expert top-8 MoE + shared expert."""

    def __init__(self, args: Glm5NextModelArgs):
        super().__init__()
        self.gate = Glm5NextRouter(args)
        self.switch_mlp = Glm5NextSwitchMLP(args)
        self.shared_experts = (
            Glm5NextMLP(
                args.hidden_size,
                args.moe_intermediate_size * args.n_shared_experts,
                swiglu_limit=args.swiglu_limit,
            )
            if args.n_shared_experts > 0
            else None
        )

    def __call__(self, x: mx.array) -> mx.array:
        inds, weights = self.gate(x)
        y = self.switch_mlp(x, inds)
        if self.shared_experts is not None:
            return _moe_combine_add_compiled(y, weights, self.shared_experts(x))
        return _moe_combine_compiled(y, weights)


# ---------------------------------------------------------------------------
# KDA Linear Attention (34 / 45 layers)
# ---------------------------------------------------------------------------

class Glm5NextRMSNormGated(nn.Module):
    """FP32 RMSNorm followed by sigmoid gating (`o_norm`)."""

    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = mx.ones((dim,), dtype=mx.float32)

    def __call__(self, x: mx.array, gate: mx.array) -> mx.array:
        return _rmsnorm_gated_compiled(x, gate, self.weight, self.eps)


class Glm5NextLinearAttention(nn.Module):
    """Kimi Delta Attention (KDA) matching EXL3 checkpoint key layout (fused `qkv_proj`)."""

    def __init__(self, args: Glm5NextModelArgs, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.hidden_size = args.hidden_size
        self.num_heads = args.linear_num_heads
        self.head_dim = args.linear_head_dim
        self.qkv_dim = self.num_heads * self.head_dim
        self.conv_dim = self.qkv_dim * 3
        self.conv_kernel_size = args.linear_conv_kernel_size
        self.gate_lower_bound = args.linear_gate_lower_bound

        # Fused QKV projection (quantized in EXL3 checkpoints)
        self.qkv_proj = nn.Linear(self.hidden_size, self.conv_dim, bias=False)

        # Depthwise causal conv1d weight stored as (conv_dim, 1, kernel_size) or (conv_dim, kernel_size)
        self.conv1d = nn.Conv1d(
            in_channels=self.conv_dim,
            out_channels=self.conv_dim,
            kernel_size=self.conv_kernel_size,
            groups=self.conv_dim,
            bias=False,
        )

        # Flat forget gate parameters matching checkpoint keys
        self.f_a_proj = nn.Linear(self.hidden_size, self.head_dim, bias=False)
        self.f_b_proj = nn.Linear(self.head_dim, self.qkv_dim, bias=False)
        self.dt_bias = mx.zeros((self.qkv_dim,), dtype=mx.float32)
        self.A_log = mx.zeros((self.num_heads,), dtype=mx.float32)

        # Input beta gate & output gate
        self.b_proj = nn.Linear(self.hidden_size, self.num_heads, bias=False)
        self.g_a_proj = nn.Linear(self.hidden_size, self.head_dim, bias=False)
        self.g_b_proj = nn.Linear(self.head_dim, self.qkv_dim, bias=False)

        self.o_norm = Glm5NextRMSNormGated(self.head_dim, eps=args.rms_norm_eps)
        self.o_proj = nn.Linear(self.qkv_dim, self.hidden_size, bias=False)

    def _causal_conv1d_silu(
        self, x: mx.array, cache: Glm5LayerCache | None
    ) -> mx.array:
        b, s, c = x.shape
        k = self.conv_kernel_size
        w = self.conv1d.weight
        # Normalize weight to (C, K) regardless of (C, K, 1) or (C, 1, K)
        if w.ndim == 3:
            w = w.squeeze(-1) if w.shape[-1] == 1 else w.squeeze(1)
        w = w.astype(x.dtype)  # (C, K)

        if cache is not None and cache[0] is not None:
            conv_state = cache[0]
        else:
            conv_state = mx.zeros((b, k - 1, c), dtype=x.dtype)

        x_ext = mx.concatenate([conv_state, x], axis=1)  # (B, S + K - 1, C)
        if cache is not None:
            cache[0] = x_ext[:, -(k - 1) :, :]

        if s == 1:
            return _conv1d_step_silu_compiled(x_ext, w.T)

        out = mx.zeros_like(x)
        for j in range(k):
            out = out + x_ext[:, j : j + s, :] * w[:, j]
        return nn.silu(out)

    def _forget_gate(self, hidden_states: mx.array) -> mx.array:
        fg = self.f_b_proj(self.f_a_proj(hidden_states))
        if self.gate_lower_bound is None:
            return _forget_gate_softplus_compiled(fg, self.dt_bias, self.A_log)
        b, s, _ = hidden_states.shape
        g = (fg.astype(mx.float32) + self.dt_bias.astype(mx.float32)).reshape(
            b, s, self.num_heads, self.head_dim
        )
        decay_rate = mx.exp(self.A_log.astype(mx.float32)).reshape(1, 1, self.num_heads, 1)
        return float(self.gate_lower_bound) * mx.sigmoid(decay_rate * g)

    def _kda_recurrent(
        self,
        q: mx.array,
        k: mx.array,
        v: mx.array,
        g: mx.array,
        beta: mx.array,
        state: mx.array | None,
    ) -> tuple[mx.array, mx.array]:
        b, s, h, d = q.shape
        qf = _l2norm_fp32(q.astype(mx.float32)) * (d ** -0.5)
        kf = _l2norm_fp32(k.astype(mx.float32))
        vf = v.astype(mx.float32)
        gf = g.astype(mx.float32)
        bf = beta.astype(mx.float32)

        if state is None:
            state = mx.zeros((b, h, d, d), dtype=mx.float32)
        else:
            state = state.astype(mx.float32)

        outs = []
        for t in range(s):
            q_t = qf[:, t]                      # (B, H, D)
            k_t = kf[:, t]                      # (B, H, D)
            v_t = vf[:, t]                      # (B, H, D)
            g_t = mx.exp(gf[:, t])[..., None]   # (B, H, D, 1)
            b_t = bf[:, t][..., None]           # (B, H, 1)

            state = state * g_t
            kv_mem = mx.sum(state * k_t[..., None], axis=-2)  # (B, H, D)
            delta = (v_t - kv_mem) * b_t
            state = state + k_t[..., None] * delta[..., None, :]
            out_t = mx.sum(state * q_t[..., None], axis=-2)
            outs.append(out_t)

        out = mx.stack(outs, axis=1).astype(q.dtype)
        return out, state

    def __call__(
        self,
        hidden_states: mx.array,
        cache: Glm5LayerCache | None = None,
        xh_qkv: mx.array | None = None,
    ) -> mx.array:
        b, s, _ = hidden_states.shape
        if (
            xh_qkv is not None
            and isinstance(self.qkv_proj, EXL3Linear)
            and (b * s) <= self.qkv_proj.gemv_threshold
        ):
            qkv_bias = self.qkv_proj["bias"] if "bias" in self.qkv_proj else None
            mixed_qkv = exl3_gemv_post_had(
                xh_qkv,
                self.qkv_proj["trellis"],
                self.qkv_proj["svh"],
                codebook=self.qkv_proj.codebook,
                bias=qkv_bias,
                out_dtype=hidden_states.dtype,
                block_major=self.qkv_proj.block_major,
            )
        else:
            mixed_qkv = self.qkv_proj(hidden_states)

        # Mega-fused Metal KDA path (fuses conv1d+silu, forget_gate, beta, L2-norm,
        # register-resident KDA state update, o_norm, AND optional o_proj pre-Hadamard!)
        if self.head_dim % 32 == 0 and self.conv_kernel_size >= 2:
            w = self.conv1d.weight
            if w.ndim == 3:
                w = w.reshape(self.conv_dim, self.conv_kernel_size) if w.shape[-1] == 1 else w.squeeze(1)
            fg_raw = self.f_b_proj(self.f_a_proj(hidden_states))
            beta_raw = self.b_proj(hidden_states)
            gate = self.g_b_proj(self.g_a_proj(hidden_states))
            conv_state = cache[0] if cache is not None else None
            state = cache[1] if cache is not None else None

            fuse_o_prehad = (
                isinstance(self.o_proj, EXL3Linear)
                and self.head_dim == 128
                and (b * s) <= self.o_proj.gemv_threshold
            )
            suh_o = self.o_proj["suh"] if fuse_o_prehad else None
            record_steps = bool(cache is not None and getattr(cache, "record_steps", False) and s > 1)
            kda_res = kda_mega_fused_metal(
                mixed_qkv,
                conv_state,
                w,
                fg_raw,
                self.dt_bias,
                self.A_log,
                beta_raw,
                gate,
                self.o_norm.weight,
                state,
                num_heads=self.num_heads,
                head_dim=self.head_dim,
                conv_kernel_size=self.conv_kernel_size,
                gate_lower_bound=self.gate_lower_bound,
                rms_norm_eps=self.o_norm.eps,
                suh_o=suh_o,
                save_step_states=record_steps,
            )
            if record_steps:
                out, new_conv_state, new_state, step_conv, step_kda = kda_res
                cache._step_conv_states = step_conv
                cache._step_kda_states = step_kda
            else:
                out, new_conv_state, new_state = kda_res
            if cache is not None:
                cache[0] = new_conv_state
                cache[1] = new_state
                cache.offset += s
            if fuse_o_prehad:
                o_bias = self.o_proj["bias"] if "bias" in self.o_proj else None
                return exl3_gemv_post_had(
                    out,
                    self.o_proj["trellis"],
                    self.o_proj["svh"],
                    codebook=self.o_proj.codebook,
                    bias=o_bias,
                    out_dtype=hidden_states.dtype,
                    block_major=self.o_proj.block_major,
                )
            return self.o_proj(out)

        mixed_qkv = self._causal_conv1d_silu(mixed_qkv, cache)

        q, k, v = mx.split(mixed_qkv, 3, axis=-1)
        q = q.reshape(b, s, self.num_heads, self.head_dim)
        k = k.reshape(b, s, self.num_heads, self.head_dim)
        v = v.reshape(b, s, self.num_heads, self.head_dim)

        g = self._forget_gate(hidden_states)
        beta = mx.sigmoid(self.b_proj(hidden_states).astype(mx.float32))

        state = cache[1] if cache is not None else None
        core_out, new_state = self._kda_recurrent(q, k, v, g, beta, state)
        if cache is not None:
            cache[1] = new_state
            cache.offset += s

        gate = self.g_b_proj(self.g_a_proj(hidden_states)).reshape(b, s, self.num_heads, self.head_dim)
        out = self.o_norm(core_out, gate).reshape(b, s, self.qkv_dim)
        return self.o_proj(out)


# ---------------------------------------------------------------------------
# KPool-DSA NoPE Multi-head Latent Attention (11 / 45 layers)
# ---------------------------------------------------------------------------

class Glm5NextIndexer(nn.Module):
    """Learned KPool-compressed DSA indexer matching checkpoint keys."""

    def __init__(self, args: Glm5NextModelArgs):
        super().__init__()
        self.n_heads = args.index_n_heads
        self.head_dim = args.index_head_dim
        self.index_topk = args.index_topk
        self.index_kpool = args.index_kpool
        self.always_select_tail = args.index_kpool_always_select_tail
        self.softmax_scale = self.head_dim ** -0.5

        self.wq_b = nn.Linear(args.q_lora_rank, self.n_heads * self.head_dim, bias=False)
        self.wk = nn.Linear(args.hidden_size, self.head_dim, bias=False)
        self.k_norm = nn.LayerNorm(self.head_dim, eps=1e-6)
        self.weights_proj = nn.Linear(args.hidden_size, self.n_heads, bias=False)
        self.index_kpool_compress_ape = mx.zeros((self.index_kpool, self.head_dim), dtype=mx.float16)
        self.index_kpool_compress_gate = mx.zeros((self.head_dim, args.hidden_size), dtype=mx.float16)

    def update_kpool(
        self,
        kg_new: mx.array,
        prev_k_groups: mx.array | None,
        prev_tail: mx.array | None,
    ) -> tuple[mx.array | None, mx.array | None]:
        """Append new key/gate pairs to KPool compressed groups and tail buffer."""
        b = kg_new.shape[0]
        g = self.index_kpool
        kg = mx.concatenate([prev_tail, kg_new], axis=1) if prev_tail is not None else kg_new

        n_complete = kg.shape[1] // g
        rem = kg.shape[1] % g
        new_tail = kg[:, n_complete * g :, :] if rem > 0 else None

        if n_complete > 0:
            groups = kg[:, : n_complete * g, :].reshape(b, n_complete, g, 2 * self.head_dim)
            g_keys = groups[..., : self.head_dim]
            g_gates = groups[..., self.head_dim :].astype(mx.float32)
            w = mx.softmax(g_gates + self.index_kpool_compress_ape.astype(mx.float32), axis=2)
            k_comp = mx.sum(w.astype(g_keys.dtype) * g_keys, axis=2)  # (B, n_complete, D_idx)
            k_groups = mx.concatenate([prev_k_groups, k_comp], axis=1) if prev_k_groups is not None else k_comp
        else:
            k_groups = prev_k_groups
        return k_groups, new_tail

    def __call__(
        self,
        hidden_states: mx.array,
        q_resid: mx.array,
        past_len: int,
        cache: Glm5LayerCache | None,
    ) -> mx.array | None:
        """Update compressed key pool cache; return top-k KV indices if total_len > index_topk."""
        b, s, _ = hidden_states.shape
        g = self.index_kpool
        total_len = past_len + s

        ik = self.k_norm(self.wk(hidden_states))                                      # (B, S, D_idx)
        ig = hidden_states @ self.index_kpool_compress_gate.astype(hidden_states.dtype).T  # (B, S, D_idx)
        kg_new = mx.concatenate([ik, ig], axis=-1)                                    # (B, S, 2*D_idx)

        prev_k_groups = cache[1] if cache is not None else None
        prev_tail = cache[2] if cache is not None else None
        k_groups, new_tail = self.update_kpool(kg_new, prev_k_groups, prev_tail)

        if cache is not None:
            if getattr(cache, "record_steps", False):
                cache._last_kg_new = kg_new
                cache._last_indexer = self
            cache[1] = k_groups
            cache[2] = new_tail

        # Fast exact path: when total_len <= index_topk, every causal token is within budget
        if total_len <= self.index_topk or k_groups is None:
            return None

        # Score complete groups against queries
        iq = self.wq_b(q_resid).reshape(b, s, self.n_heads, self.head_dim).astype(mx.float32)
        # (B, S, H_idx, D_idx) @ (B, 1, D_idx, G_tot) -> (B, S, H_idx, G_tot)
        kg_f = k_groups.astype(mx.float32).swapaxes(-1, -2)[:, None, :, :]
        raw = mx.maximum(mx.matmul(iq, kg_f) * self.softmax_scale, 0.0)
        head_w = self.weights_proj(hidden_states).astype(mx.float32) * (self.n_heads ** -0.5)
        scores = mx.matmul(head_w[:, :, None, :], raw).squeeze(-2)  # (B, S, G_tot)

        # Causal mask over complete groups: query at pos can attend to groups < (pos + 1) // g
        q_pos = mx.arange(past_len, total_len, dtype=mx.int32)[None, :, None]
        complete_groups = (q_pos + 1) // g
        g_ids = mx.arange(k_groups.shape[1], dtype=mx.int32)[None, None, :]
        scores = mx.where(g_ids < complete_groups, scores, mx.array(-1e9, dtype=mx.float32))

        group_budget = min(self.index_topk // g, k_groups.shape[1])
        top_g = mx.argpartition(-scores, kth=group_budget - 1, axis=-1)[..., :group_budget]
        offsets = mx.arange(g, dtype=mx.int32)
        kv_idx = (top_g[..., None] * g + offsets).reshape(b, s, group_budget * g)

        if self.always_select_tail and g > 1:
            tail_idx = complete_groups * g + offsets[:-1]
            tail_idx = mx.where(tail_idx <= q_pos, tail_idx, mx.array(-1, dtype=mx.int32))
            kv_idx = mx.concatenate([kv_idx, tail_idx], axis=-1)

        return kv_idx


class Glm5NextAttention(nn.Module):
    """NoPE Multi-head Latent Attention with KPool-DSA indexer."""

    def __init__(self, args: Glm5NextModelArgs, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.num_heads = args.num_attention_heads
        self.q_lora_rank = args.q_lora_rank
        self.kv_lora_rank = args.kv_lora_rank
        self.qk_nope_head_dim = args.qk_nope_head_dim
        self.qk_rope_head_dim = args.qk_rope_head_dim
        self.qk_head_dim = self.qk_nope_head_dim + self.qk_rope_head_dim
        self.v_head_dim = args.v_head_dim
        self.scale = self.qk_head_dim ** -0.5

        self.q_a_proj = nn.Linear(args.hidden_size, self.q_lora_rank, bias=args.attention_bias)
        self.q_a_layernorm = nn.RMSNorm(self.q_lora_rank, eps=args.rms_norm_eps)
        self.q_b_proj = nn.Linear(self.q_lora_rank, self.num_heads * self.qk_head_dim, bias=False)

        self.kv_a_proj_with_mqa = nn.Linear(
            args.hidden_size,
            self.kv_lora_rank + self.qk_rope_head_dim,
            bias=args.attention_bias,
        )
        self.kv_a_layernorm = nn.RMSNorm(self.kv_lora_rank, eps=args.rms_norm_eps)
        self.kv_b_proj = nn.Linear(
            self.kv_lora_rank,
            self.num_heads * (self.qk_nope_head_dim + self.v_head_dim),
            bias=False,
        )
        self.o_proj = nn.Linear(
            self.num_heads * self.v_head_dim,
            args.hidden_size,
            bias=args.attention_bias,
        )

        self.skip_topk = (
            layer_idx < len(args.indexer_types) and args.indexer_types[layer_idx] == "shared"
        )
        self.indexer = None if self.skip_topk else Glm5NextIndexer(args)

    def _expand_kv(self, k_pass: mx.array) -> tuple[mx.array, mx.array]:
        b, l, _ = k_pass.shape
        kv = self.kv_b_proj(k_pass).reshape(b, l, self.num_heads, self.qk_nope_head_dim + self.v_head_dim)
        kv = kv.transpose(0, 2, 1, 3)  # (B, H, L, Dk + Dv)
        k = kv[..., : self.qk_nope_head_dim]
        v = kv[..., self.qk_nope_head_dim :]
        return k, v

    def __call__(
        self,
        hidden_states: mx.array,
        cache: Glm5LayerCache | None = None,
        prev_topk_indices: mx.array | None = None,
    ) -> tuple[mx.array, mx.array | None]:
        b, s, _ = hidden_states.shape
        past_len = cache.offset if cache is not None else 0

        if (
            isinstance(self.q_a_proj, EXL3Linear)
            and isinstance(self.kv_a_proj_with_mqa, EXL3Linear)
            and (b * s) <= self.q_a_proj.gemv_threshold
        ):
            xh_q, xh_kv = hadamard_128_dual(
                hidden_states, self.q_a_proj["suh"], self.kv_a_proj_with_mqa["suh"]
            )
            qa_bias = self.q_a_proj["bias"] if "bias" in self.q_a_proj else None
            kva_bias = self.kv_a_proj_with_mqa["bias"] if "bias" in self.kv_a_proj_with_mqa else None
            q_a_out = exl3_gemv_post_had(
                xh_q,
                self.q_a_proj["trellis"],
                self.q_a_proj["svh"],
                codebook=self.q_a_proj.codebook,
                bias=qa_bias,
                out_dtype=hidden_states.dtype,
                block_major=self.q_a_proj.block_major,
            ).reshape(b, s, self.q_lora_rank)
            kv_latent = exl3_gemv_post_had(
                xh_kv,
                self.kv_a_proj_with_mqa["trellis"],
                self.kv_a_proj_with_mqa["svh"],
                codebook=self.kv_a_proj_with_mqa.codebook,
                bias=kva_bias,
                out_dtype=hidden_states.dtype,
                block_major=self.kv_a_proj_with_mqa.block_major,
            ).reshape(b, s, self.kv_lora_rank + self.qk_rope_head_dim)
            q_resid = self.q_a_layernorm(q_a_out)
        else:
            q_resid = self.q_a_layernorm(self.q_a_proj(hidden_states))
            kv_latent = self.kv_a_proj_with_mqa(hidden_states)

        q = self.q_b_proj(q_resid).reshape(b, s, self.num_heads, self.qk_head_dim).transpose(0, 2, 1, 3)
        k_pass_new = self.kv_a_layernorm(kv_latent[..., : self.kv_lora_rank])

        if cache is not None:
            if cache[0] is not None:
                k_pass = mx.concatenate([cache[0], k_pass_new], axis=1)
            else:
                k_pass = k_pass_new
            cache[0] = k_pass
            cache.offset += s
        else:
            k_pass = k_pass_new

        if self.indexer is not None:
            topk_indices = self.indexer(hidden_states, q_resid, past_len, cache)
        else:
            topk_indices = prev_topk_indices

        total_len = k_pass.shape[1]

        # Absorbed NoPE MLA decode / MTP verify fast path (s <= 8):
        # Absorbs W_UK into q and W_UV after attention so kv_b_proj is NEVER expanded
        # over all L cached tokens — constant O(s) kv_b_proj cost regardless of context!
        if (s == 1 or (s <= 8 and (topk_indices is None or b == 1))) and self.qk_rope_head_dim == 0:
            # kv_b_proj.weight: (H * (Dk + Dv), kv_lora_rank) -> split W_UK, W_UV
            w_kv = self.kv_b_proj.weight.reshape(
                self.num_heads, self.qk_nope_head_dim + self.v_head_dim, self.kv_lora_rank
            )
            w_uk = w_kv[:, : self.qk_nope_head_dim, :]   # (H, Dk, R)
            w_uv = w_kv[:, self.qk_nope_head_dim :, :]   # (H, Dv, R)

            # q: (B, H, s, Dk) -> q_abs: (B, H, s, R)
            q_abs = mx.matmul(q, w_uk[None, ...])

            if topk_indices is not None and b == 1:
                if s == 1:
                    idx = topk_indices[0, 0]
                    valid = idx >= 0
                    safe_idx = mx.maximum(idx, 0)
                    c_sel = mx.take(k_pass, safe_idx, axis=1)[:, None, :, :]  # (1, 1, K_sel, R)
                    mask = mx.where(valid, 0.0, -1e9).astype(q_abs.dtype)[None, None, None, :]
                    ctx_latent = mx.fast.scaled_dot_product_attention(
                        q_abs, c_sel, c_sel, scale=self.scale, mask=mask
                    )
                else:
                    parts = []
                    for ti in range(s):
                        idx = topk_indices[0, ti]
                        valid = idx >= 0
                        safe_idx = mx.maximum(idx, 0)
                        c_sel = mx.take(k_pass, safe_idx, axis=1)[:, None, :, :]
                        mask = mx.where(valid, 0.0, -1e9).astype(q_abs.dtype)[None, None, None, :]
                        parts.append(
                            mx.fast.scaled_dot_product_attention(
                                q_abs[:, :, ti : ti + 1, :], c_sel, c_sel, scale=self.scale, mask=mask
                            )
                        )
                    ctx_latent = mx.concatenate(parts, axis=2)
            else:
                c_all = k_pass[:, None, :, :]  # (B, 1, L, R)
                ctx_latent = mx.fast.scaled_dot_product_attention(
                    q_abs, c_all, c_all, scale=self.scale, mask="causal" if s > 1 else None
                )

            # ctx_latent: (B, H, s, R) @ W_UV.T: (1, H, R, Dv) -> (B, H, s, Dv)
            out = mx.matmul(ctx_latent, w_uv.swapaxes(-1, -2)[None, ...])
        else:
            k, v = self._expand_kv(k_pass)
            if topk_indices is not None:
                q_pos = mx.arange(past_len, total_len, dtype=mx.int32)[:, None]
                k_pos = mx.arange(total_len, dtype=mx.int32)[None, :]
                causal = k_pos <= q_pos
                sel = mx.zeros((b, s, total_len), dtype=mx.bool_)
                safe_idx = mx.maximum(topk_indices, 0)
                valid_idx = topk_indices >= 0
                b_idx = mx.arange(b)[:, None, None]
                s_idx = mx.arange(s)[None, :, None]
                sel = sel.at[b_idx, s_idx, safe_idx].add(valid_idx)
                allowed = (sel > 0) & causal[None, :, :]
                mask = mx.where(allowed[:, None, :, :], 0.0, -1e9).astype(q.dtype)
                out = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale, mask=mask)
            elif s > 1:
                out = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale, mask="causal")
            else:
                out = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale)

        out = out.transpose(0, 2, 1, 3).reshape(b, s, self.num_heads * self.v_head_dim)
        return self.o_proj(out), topk_indices


# ---------------------------------------------------------------------------
# Decoder Layer, Text Backbone, and Top-level Model
# ---------------------------------------------------------------------------

class Glm5NextDecoderLayer(nn.Module):
    """Single GLM-5.3-Flash decoder block with mHC hyper-connections."""

    def __init__(self, args: Glm5NextModelArgs, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.block_type = args.layer_types[layer_idx]
        self.hc_mult = args.hc_mult
        self.hc_sinkhorn_iters = args.hc_sinkhorn_iters
        self.hc_eps = args.hc_eps
        self.rms_norm_eps = args.rms_norm_eps

        self.input_layernorm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)
        self.post_attention_layernorm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)

        if self.block_type == "linear_attention":
            self.self_attn = Glm5NextLinearAttention(args, layer_idx)
        else:
            self.self_attn = Glm5NextAttention(args, layer_idx)

        if args.mlp_layer_types[layer_idx] == "sparse":
            self.mlp = Glm5NextMoE(args)
        else:
            self.mlp = Glm5NextMLP(args.hidden_size, args.intermediate_size, swiglu_limit=args.swiglu_limit)

        # Flat mHC parameter names matching Mia-AiLab/GLM-5.3-Flash-EXL3 checkpoints directly
        hc_dim = (2 + self.hc_mult) * self.hc_mult
        self.hc_attn_fn = mx.zeros((hc_dim, self.hc_mult * args.hidden_size), dtype=mx.float16)
        self.hc_attn_base = mx.zeros((hc_dim,), dtype=mx.float32)
        self.hc_attn_scale = mx.ones((3,), dtype=mx.float32)

        self.hc_ffn_fn = mx.zeros((hc_dim, self.hc_mult * args.hidden_size), dtype=mx.float16)
        self.hc_ffn_base = mx.zeros((hc_dim,), dtype=mx.float32)
        self.hc_ffn_scale = mx.ones((3,), dtype=mx.float32)

    def __call__(
        self,
        hidden_streams: mx.array,
        cache: Glm5LayerCache | None = None,
        prev_topk_indices: mx.array | None = None,
    ) -> tuple[mx.array, mx.array | None]:
        # 1. Attention sub-block with fused mHC + RMSNorm
        residual = hidden_streams
        post, comb, h = mhc_fused_compute_rmsnorm_metal(
            hidden_streams,
            self.hc_attn_fn,
            self.hc_attn_base,
            self.hc_attn_scale,
            self.input_layernorm.weight,
            hc_mult=self.hc_mult,
            sinkhorn_iters=self.hc_sinkhorn_iters,
            hc_eps=self.hc_eps,
            rms_norm_eps=self.rms_norm_eps,
        )
        topk_indices = None
        if self.block_type == "linear_attention":
            h = self.self_attn(h, cache=cache)
        else:
            h, topk_indices = self.self_attn(h, cache=cache, prev_topk_indices=prev_topk_indices)

        # 2. Fused attn mHC apply + ffn mHC compute + post_attention_layernorm -> MLP/MoE
        residual, post, comb, h = mhc_apply_and_next_rmsnorm_metal(
            residual,
            h,
            post,
            comb,
            self.hc_ffn_fn,
            self.hc_ffn_base,
            self.hc_ffn_scale,
            self.post_attention_layernorm.weight,
            hc_mult=self.hc_mult,
            sinkhorn_iters=self.hc_sinkhorn_iters,
            hc_eps=self.hc_eps,
            rms_norm_eps=self.rms_norm_eps,
        )
        h = self.mlp(h)
        hidden_streams = _mhc_apply(residual, h, post, comb)

        return hidden_streams, topk_indices


class Glm5NextLanguageModel(nn.Module):
    """Text backbone matching `model.language_model.*` checkpoint prefix."""

    def __init__(self, args: Glm5NextModelArgs):
        super().__init__()
        self.args = args
        self.embed_tokens = nn.Embedding(args.vocab_size, args.hidden_size)
        self.layers = [Glm5NextDecoderLayer(args, i) for i in range(args.num_hidden_layers)]
        self.norm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)

    def __call__(
        self,
        inputs: mx.array,
        cache: list[Glm5LayerCache] | None = None,
    ) -> mx.array:
        x = self.embed_tokens(inputs).astype(mx.float32)  # (B, S, D)
        b, s, d = x.shape
        # Expand into hc_mult fp32 residual streams: (B, S, hc_mult, D)
        streams = mx.broadcast_to(x[:, :, None, :], (b, s, self.args.hc_mult, d))

        if cache is None:
            cache = [None] * len(self.layers)

        if not self.layers:
            h = mx.mean(streams, axis=2).astype(mx.float16)
            return self.norm(h)

        def _attn_suh_pre(lyr: Glm5NextDecoderLayer) -> mx.array | None:
            if (
                lyr.block_type == "linear_attention"
                and isinstance(lyr.self_attn.qkv_proj, EXL3Linear)
                and (b * s) <= lyr.self_attn.qkv_proj.gemv_threshold
            ):
                return lyr.self_attn.qkv_proj["suh"]
            return None

        # Chain fused (mhc_apply + next mhc_compute + next RMSNorm [+ next qkv pre-Hadamard]) across ALL 90 sites!
        layer0 = self.layers[0]
        suh0 = _attn_suh_pre(layer0)
        res0 = mhc_fused_compute_rmsnorm_metal(
            streams,
            layer0.hc_attn_fn,
            layer0.hc_attn_base,
            layer0.hc_attn_scale,
            layer0.input_layernorm.weight,
            hc_mult=layer0.hc_mult,
            sinkhorn_iters=layer0.hc_sinkhorn_iters,
            hc_eps=layer0.hc_eps,
            rms_norm_eps=layer0.rms_norm_eps,
            suh_pre=suh0,
        )
        if suh0 is not None:
            post, comb, h, xh_qkv = res0
        else:
            post, comb, h = res0
            xh_qkv = None

        topk_indices = None
        num_layers = len(self.layers)
        for idx, (layer, layer_cache) in enumerate(zip(self.layers, cache)):
            # Attention sub-block
            if layer.block_type == "linear_attention":
                h = layer.self_attn(h, cache=layer_cache, xh_qkv=xh_qkv)
                topk_indices = None
            else:
                h, topk_indices = layer.self_attn(h, cache=layer_cache, prev_topk_indices=topk_indices)

            # Transition: attn mhc_apply + ffn mhc_compute + post_attention_layernorm
            streams, post, comb, h = mhc_apply_and_next_rmsnorm_metal(
                streams,
                h,
                post,
                comb,
                layer.hc_ffn_fn,
                layer.hc_ffn_base,
                layer.hc_ffn_scale,
                layer.post_attention_layernorm.weight,
                hc_mult=layer.hc_mult,
                sinkhorn_iters=layer.hc_sinkhorn_iters,
                hc_eps=layer.hc_eps,
                rms_norm_eps=layer.rms_norm_eps,
            )

            # MLP / MoE sub-block
            h = layer.mlp(h)

            if idx + 1 < num_layers:
                next_layer = self.layers[idx + 1]
                suh_next = _attn_suh_pre(next_layer)
                # Transition: ffn mhc_apply + next layer attn mhc_compute + next input_layernorm [+ next qkv preHad]
                res_n = mhc_apply_and_next_rmsnorm_metal(
                    streams,
                    h,
                    post,
                    comb,
                    next_layer.hc_attn_fn,
                    next_layer.hc_attn_base,
                    next_layer.hc_attn_scale,
                    next_layer.input_layernorm.weight,
                    hc_mult=next_layer.hc_mult,
                    sinkhorn_iters=next_layer.hc_sinkhorn_iters,
                    hc_eps=next_layer.hc_eps,
                    rms_norm_eps=next_layer.rms_norm_eps,
                    suh_pre=suh_next,
                )
                if suh_next is not None:
                    streams, post, comb, h, xh_qkv = res_n
                else:
                    streams, post, comb, h = res_n
                    xh_qkv = None
            else:
                streams = _mhc_apply(streams, h, post, comb)

        # Unweighted mean collapse across mHC streams + final RMSNorm (cast to fp16 for EXL3 lm_head)
        h = mx.mean(streams, axis=2).astype(mx.float16)
        return self.norm(h)


class _Glm5NextMTPSharedHead(nn.Module):
    """Matches `layers.<N>.shared_head.norm` inside native GLM-5.3-Flash MTP checkpoints."""

    def __init__(self, args: Glm5NextModelArgs):
        super().__init__()
        self.norm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)


class Glm5NextMTPLayer(nn.Module):
    """Native GLM-5.3-Flash Multi-Token Prediction (MTP) decoder block (`layers.45`).

    Single residual stream (no mHC): fuses `enorm(embed(next_token))` + `hnorm(hidden)`
    via `eh_proj`, applies KPool-DSA NoPE MLA + sparse MoE, and outputs normalized hidden
    states projected through the main model's shared `lm_head`.
    """

    def __init__(self, args: Glm5NextModelArgs):
        super().__init__()
        self.enorm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)
        self.hnorm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)
        self.eh_proj = nn.Linear(2 * args.hidden_size, args.hidden_size, bias=False)
        self.input_layernorm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)
        self.self_attn = Glm5NextAttention(args, layer_idx=args.num_hidden_layers)
        self.post_attention_layernorm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)
        if args.n_routed_experts > 0:
            self.mlp = Glm5NextMoE(args)
        else:
            self.mlp = Glm5NextMLP(args.hidden_size, args.intermediate_size, swiglu_limit=args.swiglu_limit)
        self.shared_head = _Glm5NextMTPSharedHead(args)

    def __call__(
        self,
        hidden_states: mx.array,
        next_embeds: mx.array,
        cache: Glm5LayerCache | None = None,
    ) -> tuple[mx.array, mx.array]:
        en = self.enorm(next_embeds)
        hn = self.hnorm(hidden_states)
        h = self.eh_proj(mx.concatenate([en, hn], axis=-1))
        attn_out, _ = self.self_attn(self.input_layernorm(h), cache=cache)
        h = h + attn_out
        h = h + self.mlp(self.post_attention_layernorm(h))
        normed = self.shared_head.norm(h)
        return h, normed


class _Glm5NextContainer(nn.Module):
    """Matches `model.language_model.*` prefix used by multimodal Glm5Next checkpoints."""

    def __init__(self, args: Glm5NextModelArgs):
        super().__init__()
        self.language_model = Glm5NextLanguageModel(args)


class Glm5NextModel(nn.Module):
    """Top-level mlx-lm compatible GLM-5.3-Flash model with optional native MTP head."""

    def __init__(self, args: Glm5NextModelArgs):
        super().__init__()
        self.args = args
        self.model_type = args.model_type
        self.model = _Glm5NextContainer(args)
        if not args.tie_word_embeddings:
            self.lm_head = nn.Linear(args.hidden_size, args.vocab_size, bias=False)
        self.mtp: Glm5NextMTPLayer | None = None

    @property
    def layers(self):
        return self.model.language_model.layers

    @property
    def has_mtp(self) -> bool:
        return self.mtp is not None

    def enable_mtp(self) -> None:
        """Instantiate the native `layers.<N>` MTP module before weight loading/patching."""
        if self.mtp is None:
            self.mtp = Glm5NextMTPLayer(self.args)

    def make_cache(self) -> list[Glm5LayerCache]:
        caches: list[Glm5LayerCache] = []
        for ltype in self.args.layer_types:
            if ltype == "linear_attention":
                caches.append(Glm5LayerCache(size=2))  # [conv_state, recurrent_state]
            else:
                caches.append(Glm5LayerCache(size=3))  # [k_pass_latent, k_groups, tail]
        return caches

    def make_mtp_cache(self) -> Glm5LayerCache:
        return Glm5LayerCache(size=3)  # [k_pass_latent, k_groups, tail]

    def project_logits(self, hidden_states: mx.array) -> mx.array:
        if self.args.tie_word_embeddings:
            return self.model.language_model.embed_tokens.as_linear(hidden_states)
        return self.lm_head(hidden_states)

    def forward_with_hidden(
        self,
        inputs: mx.array,
        cache: list[Glm5LayerCache] | None = None,
    ) -> tuple[mx.array, mx.array]:
        """Run main backbone and return `(logits, final_normed_hidden)`."""
        hidden = self.model.language_model(inputs, cache=cache)
        return self.project_logits(hidden), hidden

    def mtp_step(
        self,
        hidden_states: mx.array,
        next_tokens: mx.array,
        mtp_cache: Glm5LayerCache | None = None,
        *,
        last_only: bool = False,
    ) -> tuple[mx.array, mx.array]:
        """Run native MTP layer on `(hidden_states, next_tokens)` -> `(logits, normed_hidden)`."""
        if self.mtp is None:
            raise RuntimeError("MTP layer is not enabled/loaded on this Glm5NextModel")
        next_embeds = self.model.language_model.embed_tokens(next_tokens).astype(hidden_states.dtype)
        _h, normed = self.mtp(hidden_states, next_embeds, cache=mtp_cache)
        proj_in = normed[:, -1:, :] if last_only else normed
        return self.project_logits(proj_in), normed

    def __call__(
        self,
        inputs: mx.array,
        cache: list[Glm5LayerCache] | None = None,
    ) -> mx.array:
        out = self.model.language_model(inputs, cache=cache)
        return self.project_logits(out)

    def normalize_weight_key(self, key: str) -> str | None:
        """Map checkpoint weight/EXL3 prefixes onto MLX module paths; return None to skip."""
        if key.startswith("model.visual."):
            return None
        mtp_idx = self.args.num_hidden_layers
        for mtp_prefix in (
            f"model.language_model.layers.{mtp_idx}.",
            f"model.layers.{mtp_idx}.",
        ):
            if key.startswith(mtp_prefix):
                if self.mtp is None:
                    return None
                return "mtp." + key[len(mtp_prefix) :]
        if ".shared_head." in key and not key.startswith("mtp."):
            return None
        if key.startswith("model.layers.") or key in (
            "model.embed_tokens.weight",
            "model.norm.weight",
        ):
            return "model.language_model." + key[len("model.") :]
        return key

    def sanitize(self, weights: dict[str, mx.array]) -> dict[str, mx.array]:
        """Normalize vision/MTP keys, conv1d layout, and fp16 projection dtypes."""
        cleaned: dict[str, mx.array] = {}
        for k, v in weights.items():
            mapped = self.normalize_weight_key(k)
            if mapped is None:
                continue
            k = mapped
            # Normalize PyTorch Conv1d (C, 1, K) -> MLX Conv1d (C, K, 1)
            if k.endswith(".conv1d.weight") and v.ndim == 3 and v.shape[1] == 1:
                v = v.swapaxes(1, 2)
            # Align bfloat16 weights and hc_*_fn projections to float16 for fast Metal GEMV
            if v.dtype == mx.bfloat16 or k.endswith(("_attn_fn", "_ffn_fn")):
                v = v.astype(mx.float16)
            cleaned[k] = v
        return cleaned
