"""Fused Metal kernels for Qwen4-35B-A3B (`qwen4_moe`) acceleration on Apple Silicon.

Implements:
  1. `qwen4_gdn_mega_fused_metal`: Single-pass register-resident Metal kernel for
     Qwen4 Gated DeltaNet (30/40 layers). Fuses causal conv1d + SiLU, Q/K L2-norm,
     scalar per-head forget gate + beta gate, grouped-value delta recurrence (16 K/Q
     heads -> 32 V heads), gated RMSNorm (`sigmoid` or `silu`), optional `out_proj`
     pre-Hadamard-128, and optional per-step state capture for O(1) speculative MTP
     rollback.
  2. `qwen4_grouped_rmsnorm_metal` & `qwen4_hc_inject_and_norm_metal`: Fuses
     4-stream hyper-connection residual injection + next site's grouped `(1 + w)`
     RMSNorm in a single pass over the 8192-element residual stream.
  3. `qwen4_hc_mix_collapse_metal`: Fuses `mean_s(sigmoid(w_up) * normed)` across
     the 4 hyper-connection streams (+ optional `suh` pre-Hadamard-128 fusion).
  4. `qsa_sparse_attention_metal`: Indexed sparse top-k block GQA Metal kernel
     for Qwen Sparse Attention (QSA) when `kv_len > indexer_budget` (2048).
"""

from __future__ import annotations

from functools import lru_cache
import mlx.core as mx


_QWEN4_METAL_HEADER = r"""
#include <metal_stdlib>
#include <metal_simdgroup>
using namespace metal;

inline void fwht_128_simd(thread float& v0, thread float& v1, thread float& v2, thread float& v3, uint lane) {
    float s0 = v0 + v1;
    float d0 = v0 - v1;
    float s1 = v2 + v3;
    float d1 = v2 - v3;
    float h0 = s0 + s1;
    float h1 = d0 + d1;
    float h2 = s0 - s1;
    float h3 = d0 - d1;

    #pragma unroll
    for (uint stride = 1; stride < 32; stride <<= 1) {
        float p0 = simd_shuffle_xor(h0, stride);
        float p1 = simd_shuffle_xor(h1, stride);
        float p2 = simd_shuffle_xor(h2, stride);
        float p3 = simd_shuffle_xor(h3, stride);
        float sign = (lane & stride) ? -1.0f : 1.0f;
        h0 = sign * h0 + p0;
        h1 = sign * h1 + p1;
        h2 = sign * h2 + p2;
        h3 = sign * h3 + p3;
    }

    constexpr float inv_sqrt_128 = 0.08838834764831845f;
    v0 = h0 * inv_sqrt_128;
    v1 = h1 * inv_sqrt_128;
    v2 = h2 * inv_sqrt_128;
    v3 = h3 * inv_sqrt_128;
}
"""


# ---------------------------------------------------------------------------
# 1. Mega-Fused Qwen4 Gated DeltaNet (GDN) kernel (decode + verify + short prefill)
# ---------------------------------------------------------------------------

@lru_cache(maxsize=64)
def _get_qwen4_gdn_mega_kernel(
    num_k_heads: int,
    num_v_heads: int,
    head_dim: int,
    conv_k: int,
    output_gate_type: str,
    rms_norm_eps: float,
    has_prehad: bool,
    save_step_states: bool,
    packed_qkvzab: bool = False,
):
    if head_dim % 32 != 0:
        raise ValueError(f"qwen4_gdn_mega_fused_metal requires head_dim % 32 == 0, got {head_dim}")
    if num_v_heads % num_k_heads != 0:
        raise ValueError(f"num_v_heads ({num_v_heads}) must be divisible by num_k_heads ({num_k_heads})")
    dk_grp_n = 4
    if head_dim % dk_grp_n != 0:
        raise ValueError(f"head_dim={head_dim} must be divisible by {dk_grp_n}")
    dk_t = head_dim // dk_grp_n
    v_per_k = num_v_heads // num_k_heads
    inv_sqrt_d = head_dim ** -0.5
    d_warps = head_dim // 32
    key_dim = num_k_heads * head_dim
    val_dim = num_v_heads * head_dim
    conv_dim = 2 * key_dim + val_dim
    qkvzab_dim = conv_dim + val_dim + 2 * num_v_heads

    if output_gate_type == "sigmoid":
        gate_expr = "(1.0f / (1.0f + exp(-gv)))"
    else:
        gate_expr = "(gv / (1.0f + exp(-gv)))"

    if has_prehad and head_dim == 128:
        prehad_code = """
            if (tid < 32u) {
                uint ob = (tok * HV + h) * D + tid * 4u;
                uint sb = h * D + tid * 4u;
                float y0 = s_out[tid * 4u + 0u] * float(suh_o[sb + 0u]);
                float y1 = s_out[tid * 4u + 1u] * float(suh_o[sb + 1u]);
                float y2 = s_out[tid * 4u + 2u] * float(suh_o[sb + 2u]);
                float y3 = s_out[tid * 4u + 3u] * float(suh_o[sb + 3u]);
                fwht_128_simd(y0, y1, y2, y3, tid);
                out[ob + 0u] = T(y0);
                out[ob + 1u] = T(y1);
                out[ob + 2u] = T(y2);
                out[ob + 3u] = T(y3);
            }
        """
    else:
        prehad_code = """
            if (dk_grp == 0u) {
                out[(tok * HV + h) * D + dv] = T(s_out[dv]);
            }
        """

    step_save_code = """
            if (dk_grp < 3u && (dk_grp == 2u || (h % V_PER_K) == 0u)) {
                #pragma unroll
                for (uint j = 0u; j < CKM1; ++j) {
                    conv_state_out[((t * B + b) * CKM1 + j) * CONV_DIM + chan] = T(cbuf[j]);
                }
            }
            #pragma unroll
            for (uint i = 0u; i < DK_T; ++i) {
                uint dk = dk_grp * DK_T + i;
                state_out[(t * B * HV + bh) * D * D + dk * D + dv] = st[i];
            }
    """ if save_step_states else ""

    final_write_code = "" if save_step_states else """
        if (dk_grp < 3u && (dk_grp == 2u || (h % V_PER_K) == 0u)) {
            #pragma unroll
            for (uint j = 0u; j < CKM1; ++j) {
                conv_state_out[(b * CKM1 + j) * CONV_DIM + chan] = T(cbuf[j]);
            }
        }
        #pragma unroll
        for (uint i = 0u; i < DK_T; ++i) {
            uint dk = dk_grp * DK_T + i;
            state_out[state_bh_base + dk * D + dv] = st[i];
        }
    """

    if packed_qkvzab:
        inputs = [
            "qkvzab",
            "conv_state_in",
            "conv_w",
            "dt_bias",
            "a_log",
            "o_norm_w",
            "state_in",
        ]
        bs_code = "uint B = uint(qkvzab_shape[0]); uint S = uint(qkvzab_shape[1]);"
        load_cur = f"float cur = float(qkvzab[tok * {qkvzab_dim}u + chan]);"
        load_a = f"float a_in = float(qkvzab[tok * {qkvzab_dim}u + {conv_dim + val_dim}u + h]) + dt_b;"
        load_b = f"float b_in = float(qkvzab[tok * {qkvzab_dim}u + {conv_dim + val_dim + num_v_heads}u + h]);"
        load_z = f"float gv = float(qkvzab[tok * {qkvzab_dim}u + {conv_dim}u + h * D + dv]);"
    else:
        inputs = [
            "mixed_qkv",
            "conv_state_in",
            "conv_w",
            "a_raw",
            "b_raw",
            "dt_bias",
            "a_log",
            "gate_z",
            "o_norm_w",
            "state_in",
        ]
        bs_code = "uint B = uint(mixed_qkv_shape[0]); uint S = uint(mixed_qkv_shape[1]);"
        load_cur = "float cur = float(mixed_qkv[tok * CONV_DIM + chan]);"
        load_a = "float a_in = float(a_raw[tok * HV + h]) + dt_b;"
        load_b = "float b_in = float(b_raw[tok * HV + h]);"
        load_z = "float gv = float(gate_z[(tok * HV + h) * D + dv]);"
    if has_prehad and head_dim == 128:
        inputs.append("suh_o")

    sum_warps_w = " + ".join(f"s_w[{w}u]" for w in range(d_warps))
    sum_warps_w2 = " + ".join(f"s_w2[{w}u]" for w in range(d_warps))

    source = f"""
        constexpr uint HK = {num_k_heads}u;
        constexpr uint HV = {num_v_heads}u;
        constexpr uint V_PER_K = {v_per_k}u;
        constexpr uint D = {head_dim}u;
        constexpr uint KEY_DIM = HK * D;
        constexpr uint VAL_DIM = HV * D;
        constexpr uint CONV_DIM = 2u * KEY_DIM + VAL_DIM;
        constexpr uint DK_G = {dk_grp_n}u;
        constexpr uint DK_T = {dk_t}u;
        constexpr uint CK = {conv_k}u;
        constexpr uint CKM1 = {conv_k - 1}u;
        constexpr float INV_SQRT_D = {inv_sqrt_d}f;
        constexpr float RMS_EPS = {rms_norm_eps}f;

        uint dv     = thread_position_in_threadgroup.x; // 0..D-1
        uint dk_grp = thread_position_in_threadgroup.y; // 0..3
        uint tid    = dk_grp * D + dv;
        uint lane   = dv & 31u;
        uint d_warp = dv >> 5;

        uint bh = threadgroup_position_in_grid.x;
        {bs_code}
        uint b  = bh / HV;
        uint h  = bh % HV;
        uint kh = h / V_PER_K;

        // Load recurrent state S[b, h, dk, dv] into registers ONCE across all S steps
        uint state_bh_base = bh * D * D;
        float st[DK_T];
        #pragma unroll
        for (uint i = 0u; i < DK_T; ++i) {{
            uint dk = dk_grp * DK_T + i;
            st[i] = float(state_in[state_bh_base + dk * D + dv]);
        }}

        // Causal conv1d channel index for Q (dk_grp=0), K (dk_grp=1), V (dk_grp=2)
        uint chan = 0u;
        if (dk_grp == 0u)      chan = kh * D + dv;
        else if (dk_grp == 1u) chan = KEY_DIM + kh * D + dv;
        else if (dk_grp == 2u) chan = 2u * KEY_DIM + h * D + dv;

        float cw[CK];
        float cbuf[CKM1];
        if (dk_grp < 3u) {{
            #pragma unroll
            for (uint j = 0u; j < CK; ++j) cw[j] = float(conv_w[chan * CK + j]);
            #pragma unroll
            for (uint j = 0u; j < CKM1; ++j) cbuf[j] = float(conv_state_in[(b * CKM1 + j) * CONV_DIM + chan]);
        }}

        float decay_rate = exp(float(a_log[h]));
        float dt_b = float(dt_bias[h]);
        float on_w = (dk_grp == 0u) ? float(o_norm_w[dv]) : 0.0f;

        threadgroup float s_q[D];
        threadgroup float s_k[D];
        threadgroup float s_v[D];
        threadgroup float s_out[D];
        threadgroup float s_red[DK_G][D];
        threadgroup float s_w[{d_warps}];
        threadgroup float s_w2[{d_warps}];

        for (uint t = 0u; t < S; ++t) {{
            uint tok = b * S + t;

            // 1. Causal conv1d + SiLU on Q (grp 0), K (grp 1), V (grp 2)
            if (dk_grp < 3u) {{
                {load_cur}
                float acc = cur * cw[CKM1];
                #pragma unroll
                for (uint j = 0u; j < CKM1; ++j) acc = fma(cbuf[j], cw[j], acc);
                #pragma unroll
                for (uint j = 0u; j < CKM1 - 1u; ++j) cbuf[j] = cbuf[j + 1u];
                cbuf[CKM1 - 1u] = cur;
                float val = acc / (1.0f + exp(-acc));
                if (dk_grp == 0u) s_q[dv] = val;
                else if (dk_grp == 1u) s_k[dv] = val;
                else s_v[dv] = val;
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // 2. L2-normalize s_q (grp 0) and s_k (grp 1) in parallel (eps=1e-6 after sum)
            if (dk_grp == 0u) {{
                float qv = s_q[dv];
                float qs = simd_sum(qv * qv);
                if (lane == 0u) s_w[d_warp] = qs;
            }} else if (dk_grp == 1u) {{
                float kv = s_k[dv];
                float ks = simd_sum(kv * kv);
                if (lane == 0u) s_w2[d_warp] = ks;
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (dk_grp == 0u) {{
                float qtot = {sum_warps_w};
                s_q[dv] = (s_q[dv] * rsqrt(qtot + 1e-6f)) * INV_SQRT_D;
            }} else if (dk_grp == 1u) {{
                float ktot = {sum_warps_w2};
                s_k[dv] = s_k[dv] * rsqrt(ktot + 1e-6f);
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // 3. Scalar per-head decay g = exp(-exp(A_log[h]) * softplus(a + dt_bias))
            {load_a}
            float a_sp = (a_in > 20.0f) ? a_in : log(1.0f + exp(a_in));
            float g_val = exp(-decay_rate * a_sp);

            // Decay state in registers & compute kv_mem = sum_dk(S[dk, dv] * k[dk])
            float p_kv = 0.0f;
            #pragma unroll
            for (uint i = 0u; i < DK_T; ++i) {{
                uint dk = dk_grp * DK_T + i;
                st[i] *= g_val;
                p_kv = fma(st[i], s_k[dk], p_kv);
            }}
            s_red[dk_grp][dv] = p_kv;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float kv_mem = s_red[0][dv] + s_red[1][dv] + s_red[2][dv] + s_red[3][dv];
            {load_b}
            float beta_val = 1.0f / (1.0f + exp(-b_in));
            float delta = (s_v[dv] - kv_mem) * beta_val;

            // 4. Delta update S += k * delta^T & read core_out = sum_dk(S[dk, dv] * q[dk])
            float p_out = 0.0f;
            #pragma unroll
            for (uint i = 0u; i < DK_T; ++i) {{
                uint dk = dk_grp * DK_T + i;
                st[i] = fma(s_k[dk], delta, st[i]);
                p_out = fma(st[i], s_q[dk], p_out);
            }}
            s_red[dk_grp][dv] = p_out;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // 5. Fused RMSNormGated (norm(out) * weight * gate_act(z))
            if (dk_grp == 0u) {{
                float o_val = s_red[0][dv] + s_red[1][dv] + s_red[2][dv] + s_red[3][dv];
                float os = simd_sum(o_val * o_val);
                if (lane == 0u) s_w[d_warp] = os;
                s_out[dv] = o_val;
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (dk_grp == 0u) {{
                float ot = {sum_warps_w};
                float inv_r = rsqrt(ot / float(D) + RMS_EPS);
                {load_z}
                s_out[dv] = (s_out[dv] * inv_r) * on_w * {gate_expr};
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // 6. Optional fused out_proj pre-Hadamard-128 & optional step-state save
            {prehad_code}
            {step_save_code}
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }}

        {final_write_code}
    """
    return mx.fast.metal_kernel(
        name=(
            f"qwen4_gdn_mega_k{num_k_heads}_v{num_v_heads}_d{head_dim}_ck{conv_k}"
            f"_{output_gate_type}_ph{int(has_prehad and head_dim == 128)}_ss{int(save_step_states)}_pq{int(packed_qkvzab)}"
        ),
        input_names=inputs,
        output_names=["out", "conv_state_out", "state_out"],
        header=_QWEN4_METAL_HEADER,
        source=source,
    )


def qwen4_gdn_mega_fused_metal(
    mixed_qkv: mx.array,
    conv_state: mx.array | None,
    conv_w: mx.array,
    a_raw: mx.array | None,
    b_raw: mx.array | None,
    dt_bias: mx.array,
    a_log: mx.array,
    gate_z: mx.array | None,
    o_norm_w: mx.array,
    state: mx.array | None,
    *,
    num_k_heads: int = 16,
    num_v_heads: int = 32,
    head_dim: int = 128,
    conv_kernel_size: int = 4,
    output_gate_type: str = "sigmoid",
    rms_norm_eps: float = 1e-6,
    suh_o: mx.array | None = None,
    save_step_states: bool = False,
    packed_qkvzab: bool = False,
):
    """Mega-fused Qwen4 Gated DeltaNet for decode, speculative verify, and prefill."""
    b, s, _last = mixed_qkv.shape
    val_dim = num_v_heads * head_dim
    conv_dim = 2 * num_k_heads * head_dim + val_dim
    dtype = mixed_qkv.dtype

    if conv_state is None:
        conv_state_in = mx.zeros((b, conv_kernel_size - 1, conv_dim), dtype=dtype)
    else:
        conv_state_in = conv_state if conv_state.dtype == dtype else conv_state.astype(dtype)

    if state is None:
        state_in = mx.zeros((b, num_v_heads, head_dim, head_dim), dtype=mx.float32)
    else:
        state_in = state if state.dtype == mx.float32 else state.astype(mx.float32)

    dt_b_f = dt_bias if dt_bias.dtype == mx.float32 else dt_bias.astype(mx.float32)
    a_log_f = a_log if a_log.dtype == mx.float32 else a_log.astype(mx.float32)
    o_nw_f = o_norm_w if o_norm_w.dtype == mx.float32 else o_norm_w.astype(mx.float32)

    use_prehad = suh_o is not None and head_dim == 128
    kernel = _get_qwen4_gdn_mega_kernel(
        num_k_heads,
        num_v_heads,
        head_dim,
        conv_kernel_size,
        output_gate_type,
        rms_norm_eps,
        use_prehad,
        save_step_states,
        packed_qkvzab=packed_qkvzab,
    )

    if packed_qkvzab:
        inputs = [mixed_qkv, conv_state_in, conv_w, dt_b_f, a_log_f, o_nw_f, state_in]
    else:
        assert a_raw is not None and b_raw is not None and gate_z is not None
        inputs = [
            mx.contiguous(mixed_qkv),
            conv_state_in,
            conv_w,
            mx.contiguous(a_raw),
            mx.contiguous(b_raw),
            dt_b_f,
            a_log_f,
            mx.contiguous(gate_z),
            o_nw_f,
            state_in,
        ]
    if use_prehad:
        inputs.append(suh_o)

    conv_out_shape = (
        (s, b, conv_kernel_size - 1, conv_dim)
        if save_step_states
        else (b, conv_kernel_size - 1, conv_dim)
    )
    state_out_shape = (
        (s, b, num_v_heads, head_dim, head_dim)
        if save_step_states
        else (b, num_v_heads, head_dim, head_dim)
    )

    out, conv_state_out, state_out = kernel(
        inputs=inputs,
        template=[("T", dtype)],
        grid=(b * num_v_heads * head_dim, 4, 1),
        threadgroup=(head_dim, 4, 1),
        output_shapes=[(b, s, val_dim), conv_out_shape, state_out_shape],
        output_dtypes=[dtype, dtype, mx.float32],
    )
    if save_step_states:
        return out, conv_state_out[-1], state_out[-1], conv_state_out, state_out
    return out, conv_state_out, state_out


# ---------------------------------------------------------------------------
# 2. Fused Qwen4 Grouped (1+w) RMSNorm & Hyper-Connection Inject + Next Norm
# ---------------------------------------------------------------------------

@lru_cache(maxsize=16)
def _get_qwen4_hc_inject_and_norm_kernel(hc_count: int, hidden_size: int, eps: float):
    # 1 threadgroup (256 threads = 8 warps) per (row, stream), keeping all values in registers
    n_threads = 256
    n_warps = 8
    per_thr = hidden_size // n_threads
    assert hidden_size % n_threads == 0
    sum_w = " + ".join(f"s_w[{i}]" for i in range(n_warps))
    source = f"""
        constexpr uint HC = {hc_count}u;
        constexpr uint D = {hidden_size}u;
        constexpr uint PT = {per_thr}u;
        constexpr float EPS = {eps}f;

        uint tid  = thread_position_in_threadgroup.x; // 0..255
        uint lane = tid & 31u;
        uint warp = tid >> 5;

        uint grp  = threadgroup_position_in_grid.x;   // 0..rows*HC-1
        uint row  = grp / HC;
        uint strm = grp % HC;

        float inj_w = float(inj[row * HC + strm]);
        uint h_base = (row * HC + strm) * D;
        uint b_base = row * D;
        uint w_base = strm * D;

        // Pass 1: update hyper_out in registers + store hyper_out, accumulate sum-of-squares
        float vals[PT];
        float ss = 0.0f;
        #pragma unroll
        for (uint i = 0u; i < PT; ++i) {{
            uint d = tid + i * {n_threads}u;
            float v = fma(float(block_out[b_base + d]), inj_w, float(hyper_in[h_base + d]));
            vals[i] = v;
            hyper_out[h_base + d] = T(v);
            ss = fma(v, v, ss);
        }}

        ss = simd_sum(ss);
        threadgroup float s_w[{n_warps}];
        if (lane == 0u) s_w[warp] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float inv_r = rsqrt(({sum_w}) / float(D) + EPS);

        // Pass 2: normalize directly from registers (zero DRAM re-read of hyper_out!)
        #pragma unroll
        for (uint i = 0u; i < PT; ++i) {{
            uint d = tid + i * {n_threads}u;
            float w = 1.0f + float(norm_w[w_base + d]);
            normed_out[h_base + d] = T(vals[i] * inv_r * w);
        }}
    """
    return mx.fast.metal_kernel(
        name=f"qwen4_hc_inj_norm_reg_h{hc_count}_d{hidden_size}",
        input_names=["hyper_in", "block_out", "inj", "norm_w"],
        output_names=["hyper_out", "normed_out"],
        header=_QWEN4_METAL_HEADER,
        source=source,
    )


@lru_cache(maxsize=16)
def _get_qwen4_hc_inject_and_norm_h4_kernel(hc_count: int, hidden_size: int, eps: float):
    """Vectorized half4 (nt=64, 2 warps, 8 half4s/thread) inject + grouped (1+w) RMSNorm."""
    n_threads = 64
    n_warps = 2
    pt4 = (hidden_size // 4) // n_threads
    assert hidden_size % (4 * n_threads) == 0
    inv_d = 1.0 / float(hidden_size)
    source = f"""
        constexpr uint HC = {hc_count}u;
        constexpr uint D4 = {hidden_size // 4}u;
        constexpr uint PT4 = {pt4}u;
        constexpr float INV_D = {inv_d}f;
        constexpr float EPS = {eps}f;

        uint tid  = thread_position_in_threadgroup.x; // 0..63 (2 warps)
        uint lane = tid & 31u;
        uint warp = tid >> 5;

        uint grp  = threadgroup_position_in_grid.x;   // 0..rows*HC-1
        uint row  = grp / HC;
        uint strm = grp - row * HC;

        float inj_w = float(inj[row * HC + strm]);
        const device half4* hp = (const device half4*)(hyper_in + (row * HC + strm) * {hidden_size}u);
        const device half4* bp = (const device half4*)(block_out + row * {hidden_size}u);
        const device half4* wp = (const device half4*)(norm_w + strm * {hidden_size}u);
        device half4* ho = (device half4*)(hyper_out + (row * HC + strm) * {hidden_size}u);
        device half4* no = (device half4*)(normed_out + (row * HC + strm) * {hidden_size}u);

        float4 vals[PT4];
        float ss = 0.0f;
        #pragma unroll
        for (uint i = 0u; i < PT4; ++i) {{
            uint idx = tid + i * {n_threads}u;
            float4 v = fma(float4(bp[idx]), inj_w, float4(hp[idx]));
            vals[i] = v;
            ho[idx] = half4(v);
            ss += dot(v, v);
        }}

        ss = simd_sum(ss);
        threadgroup float s_w[{n_warps}];
        if (lane == 0u) s_w[warp] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float inv_r = rsqrt((s_w[0] + s_w[1]) * INV_D + EPS);

        #pragma unroll
        for (uint i = 0u; i < PT4; ++i) {{
            uint idx = tid + i * {n_threads}u;
            float4 w = float4(1.0f) + float4(wp[idx]);
            no[idx] = half4(vals[i] * inv_r * w);
        }}
    """
    return mx.fast.metal_kernel(
        name=f"qwen4_hc_inj_norm_h4_h{hc_count}_d{hidden_size}",
        input_names=["hyper_in", "block_out", "inj", "norm_w"],
        output_names=["hyper_out", "normed_out"],
        source=source,
    )


def qwen4_hc_inject_and_norm_metal(
    hyper_in: mx.array,
    block_out: mx.array,
    inj: mx.array,
    norm_w: mx.array,
    *,
    hc_count: int = 4,
    hidden_size: int = 2048,
    eps: float = 1e-6,
) -> tuple[mx.array, mx.array]:
    """Fused residual stream inject + next hyper-connection grouped (1+w) RMSNorm (zero extra casts)."""
    orig_shape = hyper_in.shape
    rows = 1
    for s in orig_shape[:-1]:
        rows *= s
    dtype = hyper_in.dtype
    blk = block_out if block_out.dtype == dtype else block_out.astype(dtype)
    if (
        dtype == mx.float16
        and norm_w.dtype == mx.float16
        and hidden_size % 256 == 0
    ):
        kernel = _get_qwen4_hc_inject_and_norm_h4_kernel(hc_count, hidden_size, eps)
        hyper_out, normed_out = kernel(
            inputs=[
                hyper_in.reshape(rows, hc_count * hidden_size),
                blk.reshape(rows, hidden_size),
                inj.reshape(rows, hc_count),
                norm_w,
            ],
            grid=(rows * hc_count * 64, 1, 1),
            threadgroup=(64, 1, 1),
            output_shapes=[(rows, hc_count * hidden_size), (rows, hc_count * hidden_size)],
            output_dtypes=[dtype, dtype],
        )
        return hyper_out.reshape(orig_shape), normed_out.reshape(orig_shape)
    kernel = _get_qwen4_hc_inject_and_norm_kernel(hc_count, hidden_size, eps)
    hyper_out, normed_out = kernel(
        inputs=[
            hyper_in.reshape(rows, hc_count * hidden_size),
            blk.reshape(rows, hidden_size),
            inj.reshape(rows, hc_count),
            norm_w,
        ],
        template=[("T", dtype)],
        grid=(rows * hc_count * 256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(rows, hc_count * hidden_size), (rows, hc_count * hidden_size)],
        output_dtypes=[dtype, dtype],
    )
    return hyper_out.reshape(orig_shape), normed_out.reshape(orig_shape)


@lru_cache(maxsize=16)
def _get_qwen4_grouped_rmsnorm_kernel(num_groups: int, group_size: int, eps: float):
    n_threads = 256
    n_warps = 8
    per_thr = group_size // n_threads
    assert group_size % n_threads == 0
    sum_w = " + ".join(f"s_w[{i}]" for i in range(n_warps))
    source = f"""
        constexpr uint NG = {num_groups}u;
        constexpr uint D = {group_size}u;
        constexpr uint PT = {per_thr}u;
        constexpr float EPS = {eps}f;

        uint tid  = thread_position_in_threadgroup.x;
        uint lane = tid & 31u;
        uint warp = tid >> 5;

        uint grp  = threadgroup_position_in_grid.x;
        uint row  = grp / NG;
        uint g    = grp % NG;

        uint base = (row * NG + g) * D;
        uint w_base = g * D;

        float vals[PT];
        float ss = 0.0f;
        #pragma unroll
        for (uint i = 0u; i < PT; ++i) {{
            uint d = tid + i * {n_threads}u;
            float v = float(x[base + d]);
            vals[i] = v;
            ss = fma(v, v, ss);
        }}

        ss = simd_sum(ss);
        threadgroup float s_w[{n_warps}];
        if (lane == 0u) s_w[warp] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float inv_r = rsqrt(({sum_w}) / float(D) + EPS);

        #pragma unroll
        for (uint i = 0u; i < PT; ++i) {{
            uint d = tid + i * {n_threads}u;
            float w = 1.0f + float(norm_w[w_base + d]);
            out[base + d] = T(vals[i] * inv_r * w);
        }}
    """
    return mx.fast.metal_kernel(
        name=f"qwen4_grp_rmsnorm_reg_g{num_groups}_d{group_size}",
        input_names=["x", "norm_w"],
        output_names=["out"],
        header=_QWEN4_METAL_HEADER,
        source=source,
    )


def qwen4_grouped_rmsnorm_metal(
    x: mx.array,
    norm_w: mx.array,
    *,
    group_size: int,
    eps: float = 1e-6,
) -> mx.array:
    """Fast grouped (1+w) RMSNorm in a single Metal dispatch (zero extra casts)."""
    orig_shape = x.shape
    last_dim = orig_shape[-1]
    num_groups = last_dim // group_size
    rows = 1
    for s in orig_shape[:-1]:
        rows *= s
    dtype = x.dtype
    kernel = _get_qwen4_grouped_rmsnorm_kernel(num_groups, group_size, eps)
    (out,) = kernel(
        inputs=[x.reshape(rows, last_dim), norm_w],
        template=[("T", dtype)],
        grid=(rows * num_groups * 256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(rows, last_dim)],
        output_dtypes=[dtype],
    )
    return out.reshape(orig_shape)


# ---------------------------------------------------------------------------
# 3. Fused Hyper-Connection Stream Mix Collapse (+ optional pre-Hadamard-128)
# ---------------------------------------------------------------------------

@lru_cache(maxsize=16)
def _get_qwen4_hc_mix_collapse_kernel(hc_count: int, hidden_size: int, has_prehad: bool):
    inv_hc = 1.0 / float(hc_count)
    if has_prehad:
        # 1 SIMD group (32 threads) per (row, block_of_128)
        source = f"""
            constexpr uint HC = {hc_count}u;
            constexpr uint D = {hidden_size}u;
            constexpr uint NBLK = {hidden_size // 128}u;
            constexpr float INV_HC = {inv_hc}f;

            uint lane = thread_position_in_threadgroup.x; // 0..31
            uint blk  = threadgroup_position_in_grid.x;   // 0..rows*NBLK-1
            uint row  = blk / NBLK;
            uint b128 = blk % NBLK;

            uint d0 = b128 * 128u + lane * 4u;
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            #pragma unroll
            for (uint s = 0u; s < HC; ++s) {{
                uint off = (row * HC + s) * D + d0;
                float u0 = float(w_up[off + 0u]);
                float u1 = float(w_up[off + 1u]);
                float u2 = float(w_up[off + 2u]);
                float u3 = float(w_up[off + 3u]);
                a0 = fma(float(normed[off + 0u]), 1.0f / (1.0f + exp(-u0)), a0);
                a1 = fma(float(normed[off + 1u]), 1.0f / (1.0f + exp(-u1)), a1);
                a2 = fma(float(normed[off + 2u]), 1.0f / (1.0f + exp(-u2)), a2);
                a3 = fma(float(normed[off + 3u]), 1.0f / (1.0f + exp(-u3)), a3);
            }}
            a0 *= INV_HC; a1 *= INV_HC; a2 *= INV_HC; a3 *= INV_HC;
            uint ob = row * D + d0;
            mixed[ob + 0u] = T(a0);
            mixed[ob + 1u] = T(a1);
            mixed[ob + 2u] = T(a2);
            mixed[ob + 3u] = T(a3);

            float h0 = a0 * float(suh[d0 + 0u]);
            float h1 = a1 * float(suh[d0 + 1u]);
            float h2 = a2 * float(suh[d0 + 2u]);
            float h3 = a3 * float(suh[d0 + 3u]);
            fwht_128_simd(h0, h1, h2, h3, lane);
            mixed_h[ob + 0u] = T(h0);
            mixed_h[ob + 1u] = T(h1);
            mixed_h[ob + 2u] = T(h2);
            mixed_h[ob + 3u] = T(h3);
        """
        return mx.fast.metal_kernel(
            name=f"qwen4_hc_mix_col_ph_h{hc_count}_d{hidden_size}",
            input_names=["w_up", "normed", "suh"],
            output_names=["mixed", "mixed_h"],
            header=_QWEN4_METAL_HEADER,
            source=source,
        )

    source = f"""
        constexpr uint HC = {hc_count}u;
        constexpr uint D = {hidden_size}u;
        constexpr float INV_HC = {inv_hc}f;

        uint idx = thread_position_in_grid.x;
        uint rows = uint(normed_shape[0]);
        if (idx >= rows * D) return;
        uint row = idx / D;
        uint d   = idx % D;

        float acc = 0.0f;
        #pragma unroll
        for (uint s = 0u; s < HC; ++s) {{
            uint off = (row * HC + s) * D + d;
            float u = float(w_up[off]);
            acc = fma(float(normed[off]), 1.0f / (1.0f + exp(-u)), acc);
        }}
        mixed[idx] = T(acc * INV_HC);
    """
    return mx.fast.metal_kernel(
        name=f"qwen4_hc_mix_col_h{hc_count}_d{hidden_size}",
        input_names=["w_up", "normed"],
        output_names=["mixed"],
        header=_QWEN4_METAL_HEADER,
        source=source,
    )


def qwen4_hc_mix_collapse_metal(
    w_up: mx.array,
    normed: mx.array,
    *,
    hc_count: int = 4,
    hidden_size: int = 2048,
    suh_pre: mx.array | None = None,
):
    """Fused `mean_s(sigmoid(w_up) * normed)` across streams (+ optional H_128 pre-transform)."""
    lead = normed.shape[:-1]
    rows = 1
    for s in lead:
        rows *= s
    dtype = normed.dtype
    w_flat = mx.contiguous(w_up.astype(dtype).reshape(rows, hc_count * hidden_size))
    n_flat = mx.contiguous(normed.reshape(rows, hc_count * hidden_size))

    if suh_pre is not None and hidden_size % 128 == 0:
        kernel = _get_qwen4_hc_mix_collapse_kernel(hc_count, hidden_size, True)
        nblk = hidden_size // 128
        mixed, mixed_h = kernel(
            inputs=[w_flat, n_flat, mx.contiguous(suh_pre)],
            template=[("T", dtype)],
            grid=(rows * nblk * 32, 1, 1),
            threadgroup=(32, 1, 1),
            output_shapes=[(rows, hidden_size), (rows, hidden_size)],
            output_dtypes=[dtype, dtype],
        )
        return mixed.reshape(*lead, hidden_size), mixed_h.reshape(*lead, hidden_size)

    kernel = _get_qwen4_hc_mix_collapse_kernel(hc_count, hidden_size, False)
    (mixed,) = kernel(
        inputs=[w_flat, n_flat],
        template=[("T", dtype)],
        grid=(rows * hidden_size, 1, 1),
        threadgroup=(min(256, hidden_size), 1, 1),
        output_shapes=[(rows, hidden_size)],
        output_dtypes=[dtype],
    )
    return mixed.reshape(*lead, hidden_size)


@lru_cache(maxsize=32)
def _get_hc_up_mix_collapse_q8_kernel(hc_count: int, hidden_size: int, m_rows: int, is_fp16: bool):
    """Fused 8-bit QuantizedLinear W_up (256->8192) + sigmoid + 4-stream mean collapse.

    Register-caches `mix` + `xs` once across all 4 column passes, uses 128-bit `uint4` loads
    reinterpreted as `uchar4` (zero bit-shift overhead) and factored `sc * dot(q, x) + bi * xs`.
    """
    assert hc_count == 4 and hidden_size % 8 == 0
    if is_fp16:
        preload = "\n".join(
            f"""        const device half4* xm_{m} = (const device half4*)(mix + {m}u * 256u + k_base);
        float4 x0_{m} = float4(xm_{m}[0]); float4 x1_{m} = float4(xm_{m}[1]);
        float4 x2_{m} = float4(xm_{m}[2]); float4 x3_{m} = float4(xm_{m}[3]);
        float xs_{m} = (x0_{m}.x+x0_{m}.y+x0_{m}.z+x0_{m}.w) + (x1_{m}.x+x1_{m}.y+x1_{m}.z+x1_{m}.w)
                     + (x2_{m}.x+x2_{m}.y+x2_{m}.z+x2_{m}.w) + (x3_{m}.x+x3_{m}.y+x3_{m}.z+x3_{m}.w);"""
            for m in range(m_rows)
        )
    else:
        preload = "\n".join(
            f"""        const device T* xm_{m} = mix + {m}u * 256u + k_base;
        float4 x0_{m} = float4(float(xm_{m}[0]), float(xm_{m}[1]), float(xm_{m}[2]), float(xm_{m}[3]));
        float4 x1_{m} = float4(float(xm_{m}[4]), float(xm_{m}[5]), float(xm_{m}[6]), float(xm_{m}[7]));
        float4 x2_{m} = float4(float(xm_{m}[8]), float(xm_{m}[9]), float(xm_{m}[10]), float(xm_{m}[11]));
        float4 x3_{m} = float4(float(xm_{m}[12]), float(xm_{m}[13]), float(xm_{m}[14]), float(xm_{m}[15]));
        float xs_{m} = (x0_{m}.x+x0_{m}.y+x0_{m}.z+x0_{m}.w) + (x1_{m}.x+x1_{m}.y+x1_{m}.z+x1_{m}.w)
                     + (x2_{m}.x+x2_{m}.y+x2_{m}.z+x2_{m}.w) + (x3_{m}.x+x3_{m}.y+x3_{m}.z+x3_{m}.w);"""
            for m in range(m_rows)
        )
    q_decl = """            float4 q0 = float4(wp[0]); float4 q1 = float4(wp[1]);
            float4 q2 = float4(wp[2]); float4 q3 = float4(wp[3]);"""
    unroll_acc = "\n".join(
        f"""                {{
                    float d = dot(q0, x0_{m}) + dot(q1, x1_{m}) + dot(q2, x2_{m}) + dot(q3, x3_{m});
                    float dot_m = fma(sc, d, bi * xs_{m});
                    dot_m += simd_shuffle_xor(dot_m, 8);
                    dot_m += simd_shuffle_xor(dot_m, 4);
                    dot_m += simd_shuffle_xor(dot_m, 2);
                    dot_m += simd_shuffle_xor(dot_m, 1);
                    if (h_lane == 0u) {{
                        float sig = 1.0f / (1.0f + exp(-dot_m));
                        s_stream[col_i][{m}][s] = sig * float(normed[{m}u * {hc_count * hidden_size}u + row]);
                    }}
                }}"""
        for m in range(m_rows)
    )
    source = f"""
        constexpr int HC = {hc_count};
        constexpr int HID = {hidden_size};
        constexpr int M = {m_rows};
        constexpr uint COLS = 8u;

        uint tid = thread_position_in_threadgroup.x; // 0..127 (4 warps = 4 streams)
        uint lane = tid & 31u;
        uint s = tid >> 5;                           // 0..3 stream
        uint h_lane = lane & 15u;                    // 0..15 (16 uint4s = 256 weights!)
        uint sub_c = lane >> 4;                      // 0..1 (2 columns per warp in parallel!)
        uint c_base = threadgroup_position_in_grid.x * COLS;
        uint grp = h_lane >> 2;                      // 0..3 (group_size=64)
        uint k_base = h_lane * 16u;
{preload}
        threadgroup float s_stream[COLS][M][HC];
        const device uchar4* w_q4 = (const device uchar4*)w_q;

        #pragma unroll
        for (uint ci = 0u; ci < 4u; ++ci) {{
            uint col_i = ci * 2u + sub_c;
            uint row = s * HID + c_base + col_i;
            const device uchar4* wp = w_q4 + row * 64u + h_lane * 4u;
{q_decl}
            float sc = float(scales[row * 4u + grp]);
            float bi = float(biases[row * 4u + grp]);
{unroll_acc}
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < COLS * uint(M)) {{
            uint ci = tid / uint(M);
            uint m = tid - ci * uint(M);
            float v = 0.25f * (s_stream[ci][m][0] + s_stream[ci][m][1] + s_stream[ci][m][2] + s_stream[ci][m][3]);
            mixed[m * HID + c_base + ci] = T(v);
        }}
    """
    return mx.fast.metal_kernel(
        name=f"qwen4_hc_up_mix_q8_v5_hc{hc_count}_h{hidden_size}_m{m_rows}_f{int(is_fp16)}",
        input_names=["mix", "normed", "w_q", "scales", "biases"],
        output_names=["mixed"],
        source=source,
    )


def qwen4_hc_up_mix_collapse_q8_metal(
    mix: mx.array,
    normed: mx.array,
    w_q: mx.array,
    scales: mx.array,
    biases: mx.array,
    *,
    hc_count: int = 4,
    hidden_size: int = 2048,
) -> mx.array:
    """Fused 8-bit `W_up(mix)` + `sigmoid` + 4-stream mean collapse (eliminates `(M, 8192)` DRAM trip)."""
    orig_lead = mix.shape[:-1]
    rows = 1
    for d in orig_lead:
        rows *= d
    kernel = _get_hc_up_mix_collapse_q8_kernel(hc_count, hidden_size, rows, mix.dtype == mx.float16)
    (mixed,) = kernel(
        inputs=[mix.reshape(rows, 256), normed.reshape(rows, hc_count * hidden_size), w_q, scales, biases],
        template=[("T", mix.dtype)],
        grid=((hidden_size // 8) * 128, 1, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(rows, hidden_size)],
        output_dtypes=[mix.dtype],
    )
    return mixed.reshape(*orig_lead, hidden_size)


@lru_cache(maxsize=32)
def _get_hc_down_inj_q8_kernel(in_dim: int, lowrank: int, hc_count: int, m_rows: int, is_fp16: bool):
    """Fused 8-bit QuantizedLinear down_inj_proj (8192->260 or 256) + silu/2*sigmoid split.

    Zero threadgroup barriers: each SIMD warp owns 2 rows (M=1, reuses x across 2 rows) or
    1 row (M>=2, minimal registers) with factored `sc * dot(q, x) + bi * xs` and 128-bit `uint4` loads.
    """
    assert in_dim == 8192 and hc_count in (0, 4) and (lowrank + hc_count) % 4 == 0
    inv_hc = 0.25
    has_inj = hc_count > 0
    outputs = ["mix", "inj"] if has_inj else ["mix"]

    if m_rows == 1:
        # 2 rows per warp, 2 warps per TG (64 threads) -> 65 TGs (260 rows) or 64 TGs (256 rows).
        # Reads normed ONCE per 2 rows -> fastest M=1 (0.75ms across 80 HCs, 0.00000 diff!).
        x_load = (
            """
            const device half4* xm = (const device half4*)(normed + k_base);
            float4 x0 = float4(xm[0]); float4 x1 = float4(xm[1]);
            float4 x2 = float4(xm[2]); float4 x3 = float4(xm[3]);"""
            if is_fp16
            else """
            const device T* xm = normed + k_base;
            float4 x0 = float4(float(xm[0]), float(xm[1]), float(xm[2]), float(xm[3]));
            float4 x1 = float4(float(xm[4]), float(xm[5]), float(xm[6]), float(xm[7]));
            float4 x2 = float4(float(xm[8]), float(xm[9]), float(xm[10]), float(xm[11]));
            float4 x3 = float4(float(xm[12]), float(xm[13]), float(xm[14]), float(xm[15]));"""
        )
        store_code = (
            f"""
            if (r0 < {lowrank}u) mix[r0] = T(v0 * s0); else inj[r0 - {lowrank}u] = T(2.0f * s0);
            if (r1 < {lowrank}u) mix[r1] = T(v1 * s1); else inj[r1 - {lowrank}u] = T(2.0f * s1);"""
            if has_inj
            else """
            mix[r0] = T(v0 * s0);
            mix[r1] = T(v1 * s1);"""
        )
        source = f"""
            uint tid = thread_position_in_threadgroup.x; // 0..63 (2 warps)
            uint lane = tid & 31u;
            uint warp = tid >> 5;
            uint r0 = (threadgroup_position_in_grid.x * 2u + warp) * 2u;
            uint r1 = r0 + 1u;
            const device uchar4* w0 = ((const device uchar4*)w_q) + r0 * 2048u;
            const device uchar4* w1 = ((const device uchar4*)w_q) + r1 * 2048u;
            const device auto* sc0_r = scales + r0 * 128u; const device auto* bi0_r = biases + r0 * 128u;
            const device auto* sc1_r = scales + r1 * 128u; const device auto* bi1_r = biases + r1 * 128u;
            float a0 = 0.0f, a1 = 0.0f;
            for (uint step = 0u; step < 16u; ++step) {{
                uint idx16 = step * 32u + lane;
                uint grp = idx16 >> 2;
                uint k_base = idx16 * 16u;
                const device uchar4* wp0 = w0 + idx16 * 4u;
                const device uchar4* wp1 = w1 + idx16 * 4u;
                float sc0 = float(sc0_r[grp]); float bi0 = float(bi0_r[grp]);
                float sc1 = float(sc1_r[grp]); float bi1 = float(bi1_r[grp]);
                {x_load}
                float xs = (x0.x+x0.y+x0.z+x0.w) + (x1.x+x1.y+x1.z+x1.w)
                         + (x2.x+x2.y+x2.z+x2.w) + (x3.x+x3.y+x3.z+x3.w);
                float d0 = dot(float4(wp0[0]), x0) + dot(float4(wp0[1]), x1)
                         + dot(float4(wp0[2]), x2) + dot(float4(wp0[3]), x3);
                float d1 = dot(float4(wp1[0]), x0) + dot(float4(wp1[1]), x1)
                         + dot(float4(wp1[2]), x2) + dot(float4(wp1[3]), x3);
                a0 = fma(sc0, d0, fma(bi0, xs, a0));
                a1 = fma(sc1, d1, fma(bi1, xs, a1));
            }}
            a0 = simd_sum(a0); a1 = simd_sum(a1);
            if (lane == 0u) {{
                float v0 = a0 * {inv_hc}f, v1 = a1 * {inv_hc}f;
                float s0 = 1.0f / (1.0f + exp(-v0)), s1 = 1.0f / (1.0f + exp(-v1));
                {store_code}
            }}
        """
    else:
        # 1 row per warp, 4 warps per TG (128 threads) -> 65 TGs (260 rows) or 64 TGs (256 rows).
        # Zero barrier, minimal register pressure across M=2..8 rows!
        init_a = "\n".join(f"            float acc_{m} = 0.0f;" for m in range(m_rows))
        q_decl = """                float4 q0 = float4(wp[0]); float4 q1 = float4(wp[1]);
                float4 q2 = float4(wp[2]); float4 q3 = float4(wp[3]);"""
        if is_fp16:
            body_m = "\n".join(
                f"""                {{
                    const device half4* xm = (const device half4*)(normed + {m}u * 8192u + k_base);
                    float4 x0 = float4(xm[0]); float4 x1 = float4(xm[1]);
                    float4 x2 = float4(xm[2]); float4 x3 = float4(xm[3]);
                    float xs = (x0.x+x0.y+x0.z+x0.w) + (x1.x+x1.y+x1.z+x1.w)
                             + (x2.x+x2.y+x2.z+x2.w) + (x3.x+x3.y+x3.z+x3.w);
                    float d = dot(q0, x0) + dot(q1, x1) + dot(q2, x2) + dot(q3, x3);
                    acc_{m} = fma(sc, d, fma(bi, xs, acc_{m}));
                }}"""
                for m in range(m_rows)
            )
        else:
            body_m = "\n".join(
                f"""                {{
                    const device T* xm = normed + {m}u * 8192u + k_base;
                    float4 x0 = float4(float(xm[0]), float(xm[1]), float(xm[2]), float(xm[3]));
                    float4 x1 = float4(float(xm[4]), float(xm[5]), float(xm[6]), float(xm[7]));
                    float4 x2 = float4(float(xm[8]), float(xm[9]), float(xm[10]), float(xm[11]));
                    float4 x3 = float4(float(xm[12]), float(xm[13]), float(xm[14]), float(xm[15]));
                    float xs = (x0.x+x0.y+x0.z+x0.w) + (x1.x+x1.y+x1.z+x1.w)
                             + (x2.x+x2.y+x2.z+x2.w) + (x3.x+x3.y+x3.z+x3.w);
                    float d = dot(q0, x0) + dot(q1, x1) + dot(q2, x2) + dot(q3, x3);
                    acc_{m} = fma(sc, d, fma(bi, xs, acc_{m}));
                }}"""
                for m in range(m_rows)
            )
        out_m = "\n".join(
            (
                f"""            acc_{m} = simd_sum(acc_{m});
            if (lane == 0u) {{
                float v = acc_{m} * {inv_hc}f;
                float sig = 1.0f / (1.0f + exp(-v));
                if (r < {lowrank}u) mix[{m}u * {lowrank}u + r] = T(v * sig);
                else inj[{m}u * {hc_count}u + (r - {lowrank}u)] = T(2.0f * sig);
            }}"""
                if has_inj
                else f"""            acc_{m} = simd_sum(acc_{m});
            if (lane == 0u) {{
                float v = acc_{m} * {inv_hc}f;
                float sig = 1.0f / (1.0f + exp(-v));
                mix[{m}u * {lowrank}u + r] = T(v * sig);
            }}"""
            )
            for m in range(m_rows)
        )
        source = f"""
            uint tid = thread_position_in_threadgroup.x; // 0..127 (4 warps)
            uint lane = tid & 31u;
            uint warp = tid >> 5;
            uint r = threadgroup_position_in_grid.x * 4u + warp;
            const device uchar4* w_row = ((const device uchar4*)w_q) + r * 2048u;
            const device auto* sc_row = scales + r * 128u;
            const device auto* bi_row = biases + r * 128u;
{init_a}
            for (uint step = 0u; step < 16u; ++step) {{
                uint idx16 = step * 32u + lane;
                uint grp = idx16 >> 2;
                uint k_base = idx16 * 16u;
                const device uchar4* wp = w_row + idx16 * 4u;
{q_decl}
                float sc = float(sc_row[grp]);
                float bi = float(bi_row[grp]);
{body_m}
            }}
{out_m}
        """

    return mx.fast.metal_kernel(
        name=f"qwen4_hc_down_inj_q8_v4_lr{lowrank}_hc{hc_count}_m{m_rows}_f{int(is_fp16)}",
        input_names=["normed", "w_q", "scales", "biases"],
        output_names=outputs,
        source=source,
    )


def qwen4_hc_down_inj_q8_metal(
    normed: mx.array,
    w_q: mx.array,
    scales: mx.array,
    biases: mx.array,
    *,
    lowrank: int = 256,
    hc_count: int = 4,
) -> tuple[mx.array, mx.array]:
    """Fused 8-bit `down_inj_proj(normed)` + split into `(mix, inj)` in a single Metal dispatch."""
    orig_lead = normed.shape[:-1]
    rows = 1
    for d in orig_lead:
        rows *= d
    in_dim = normed.shape[-1]
    kernel = _get_hc_down_inj_q8_kernel(in_dim, lowrank, hc_count, rows, normed.dtype == mx.float16)
    n_tgs = (lowrank + hc_count) // 4
    tg_size = 64 if rows == 1 else 128
    mix, inj = kernel(
        inputs=[normed.reshape(rows, in_dim), w_q, scales, biases],
        template=[("T", normed.dtype)],
        grid=(n_tgs * tg_size, 1, 1),
        threadgroup=(tg_size, 1, 1),
        output_shapes=[(rows, lowrank), (rows, hc_count)],
        output_dtypes=[normed.dtype, normed.dtype],
    )
    return mix.reshape(*orig_lead, lowrank), inj.reshape(*orig_lead, hc_count)


def qwen4_hc_down_only_q8_metal(
    normed: mx.array,
    w_q: mx.array,
    scales: mx.array,
    biases: mx.array,
    *,
    lowrank: int = 256,
) -> mx.array:
    """Fused 8-bit `input_mix_weight_down(normed) * 0.25` + SiLU for `use_combine=False` mixer."""
    orig_lead = normed.shape[:-1]
    rows = 1
    for d in orig_lead:
        rows *= d
    in_dim = normed.shape[-1]
    kernel = _get_hc_down_inj_q8_kernel(in_dim, lowrank, 0, rows, normed.dtype == mx.float16)
    n_tgs = lowrank // 4
    tg_size = 64 if rows == 1 else 128
    (mix,) = kernel(
        inputs=[normed.reshape(rows, in_dim), w_q, scales, biases],
        template=[("T", normed.dtype)],
        grid=(n_tgs * tg_size, 1, 1),
        threadgroup=(tg_size, 1, 1),
        output_shapes=[(rows, lowrank)],
        output_dtypes=[normed.dtype],
    )
    return mix.reshape(*orig_lead, lowrank)


@lru_cache(maxsize=32)
def _get_hc_inject_norm_down_inj_q8_kernel(
    in_dim: int, lowrank: int, hc_count: int, m_rows: int, eps: float, is_fp16: bool
):
    """Mega-fused HC residual inject + grouped RMSNorm + 8-bit down_inj_proj (8192->260) + silu/sigmoid split!

    Eliminates the separate `hc_inject_and_norm` kernel launch (80 launches/token) and computes
    `normed` on-the-fly from L1/L2-hot `streams + branch * prev_inj`, while TG 0 writes `streams_out`
    and `normed` for the subsequent `up_mix_collapse` step.
    """
    assert in_dim == 8192 and hc_count == 4 and (lowrank + hc_count) % 2 == 0
    inv_hc = 1.0 / float(hc_count)
    init_acc = "\n".join(
        f"        float a0_{m} = 0.0f; float a1_{m} = 0.0f;" for m in range(m_rows)
    )
    if is_fp16:
        step1_body = "\n".join(
            f"""
        {{
            float ss = 0.0f;
            float pinj = float(prev_inj[{m} * 4u + warp]);
            const device half4* st4 = (const device half4*)(streams + {m} * 8192u + warp * 2048u);
            const device half4* br4 = (const device half4*)(branch + {m} * 2048u);
            device half4* so4 = (device half4*)(streams_out + {m} * 8192u + warp * 2048u);
            for (uint j = 0u; j < 16u; ++j) {{
                uint idx = j * 32u + lane;
                float4 v = fma(float4(br4[idx]), pinj, float4(st4[idx]));
                ss = fma(v.x, v.x, fma(v.y, v.y, fma(v.z, v.z, fma(v.w, v.w, ss))));
                if (tgid == 0u) so4[idx] = half4(v);
            }}
            ss = simd_sum(ss);
            float ir = rsqrt(ss * (1.0f / 2048.0f) + {eps}f);
            if (lane == 0u) s_ir[{m}][warp] = ir;
            if (tgid == 0u) {{
                const device half4* nw4 = (const device half4*)(norm_w + warp * 2048u);
                device half4* no4 = (device half4*)(normed + {m} * 8192u + warp * 2048u);
                for (uint j = 0u; j < 16u; ++j) {{
                    uint idx = j * 32u + lane;
                    float4 v = float4(so4[idx]) * ir * (1.0f + float4(nw4[idx]));
                    no4[idx] = half4(v);
                }}
            }}
        }}"""
            for m in range(m_rows)
        )
        fma_acc = "\n".join(
            f"""
            {{
                float ir = s_ir[{m}][s_k];
                float pinj = float(prev_inj[{m} * 4u + s_k]);
                const device half4* st4 = (const device half4*)(streams + {m} * 8192u + k_base);
                const device half4* br4 = (const device half4*)(branch + {m} * 2048u + c_k);
                float4 x0 = fma(float4(br4[0]), pinj, float4(st4[0])) * ir * nw0;
                float4 x1 = fma(float4(br4[1]), pinj, float4(st4[1])) * ir * nw1;
                float4 x2 = fma(float4(br4[2]), pinj, float4(st4[2])) * ir * nw2;
                float4 x3 = fma(float4(br4[3]), pinj, float4(st4[3])) * ir * nw3;
                a0_{m} = fma(w00.x, x0.x, fma(w00.y, x0.y, fma(w00.z, x0.z, fma(w00.w, x0.w, a0_{m}))));
                a0_{m} = fma(w01.x, x1.x, fma(w01.y, x1.y, fma(w01.z, x1.z, fma(w01.w, x1.w, a0_{m}))));
                a0_{m} = fma(w02.x, x2.x, fma(w02.y, x2.y, fma(w02.z, x2.z, fma(w02.w, x2.w, a0_{m}))));
                a0_{m} = fma(w03.x, x3.x, fma(w03.y, x3.y, fma(w03.z, x3.z, fma(w03.w, x3.w, a0_{m}))));
                a1_{m} = fma(w10.x, x0.x, fma(w10.y, x0.y, fma(w10.z, x0.z, fma(w10.w, x0.w, a1_{m}))));
                a1_{m} = fma(w11.x, x1.x, fma(w11.y, x1.y, fma(w11.z, x1.z, fma(w11.w, x1.w, a1_{m}))));
                a1_{m} = fma(w12.x, x2.x, fma(w12.y, x2.y, fma(w12.z, x2.z, fma(w12.w, x2.w, a1_{m}))));
                a1_{m} = fma(w13.x, x3.x, fma(w13.y, x3.y, fma(w13.z, x3.z, fma(w13.w, x3.w, a1_{m}))));
            }}"""
            for m in range(m_rows)
        )
        load_nw = """
            const device half4* nwk = (const device half4*)(norm_w + k_base);
            float4 nw0 = 1.0f + float4(nwk[0]); float4 nw1 = 1.0f + float4(nwk[1]);
            float4 nw2 = 1.0f + float4(nwk[2]); float4 nw3 = 1.0f + float4(nwk[3]);"""
    else:
        step1_body = "\n".join(
            f"""
        {{
            float ss = 0.0f;
            float pinj = float(prev_inj[{m} * 4u + warp]);
            const device T* stp = streams + {m} * 8192u + warp * 2048u;
            const device T* brp = branch + {m} * 2048u;
            device T* sop = streams_out + {m} * 8192u + warp * 2048u;
            for (uint c = lane; c < 2048u; c += 32u) {{
                float v = fma(float(brp[c]), pinj, float(stp[c]));
                ss = fma(v, v, ss);
                if (tgid == 0u) sop[c] = T(v);
            }}
            ss = simd_sum(ss);
            float ir = rsqrt(ss * (1.0f / 2048.0f) + {eps}f);
            if (lane == 0u) s_ir[{m}][warp] = ir;
            if (tgid == 0u) {{
                const device T* nwp = norm_w + warp * 2048u;
                device T* nop = normed + {m} * 8192u + warp * 2048u;
                for (uint c = lane; c < 2048u; c += 32u) {{
                    nop[c] = T(float(sop[c]) * ir * (1.0f + float(nwp[c])));
                }}
            }}
        }}"""
            for m in range(m_rows)
        )
        fma_acc = "\n".join(
            f"""
            {{
                float ir = s_ir[{m}][s_k];
                float pinj = float(prev_inj[{m} * 4u + s_k]);
                const device T* stp = streams + {m} * 8192u + k_base;
                const device T* brp = branch + {m} * 2048u + c_k;
                float4 x0 = float4(fma(float(brp[0]), pinj, float(stp[0])), fma(float(brp[1]), pinj, float(stp[1])), fma(float(brp[2]), pinj, float(stp[2])), fma(float(brp[3]), pinj, float(stp[3]))) * ir * nw0;
                float4 x1 = float4(fma(float(brp[4]), pinj, float(stp[4])), fma(float(brp[5]), pinj, float(stp[5])), fma(float(brp[6]), pinj, float(stp[6])), fma(float(brp[7]), pinj, float(stp[7]))) * ir * nw1;
                float4 x2 = float4(fma(float(brp[8]), pinj, float(stp[8])), fma(float(brp[9]), pinj, float(stp[9])), fma(float(brp[10]), pinj, float(stp[10])), fma(float(brp[11]), pinj, float(stp[11]))) * ir * nw2;
                float4 x3 = float4(fma(float(brp[12]), pinj, float(stp[12])), fma(float(brp[13]), pinj, float(stp[13])), fma(float(brp[14]), pinj, float(stp[14])), fma(float(brp[15]), pinj, float(stp[15]))) * ir * nw3;
                a0_{m} = fma(w00.x, x0.x, fma(w00.y, x0.y, fma(w00.z, x0.z, fma(w00.w, x0.w, a0_{m}))));
                a0_{m} = fma(w01.x, x1.x, fma(w01.y, x1.y, fma(w01.z, x1.z, fma(w01.w, x1.w, a0_{m}))));
                a0_{m} = fma(w02.x, x2.x, fma(w02.y, x2.y, fma(w02.z, x2.z, fma(w02.w, x2.w, a0_{m}))));
                a0_{m} = fma(w03.x, x3.x, fma(w03.y, x3.y, fma(w03.z, x3.z, fma(w03.w, x3.w, a0_{m}))));
                a1_{m} = fma(w10.x, x0.x, fma(w10.y, x0.y, fma(w10.z, x0.z, fma(w10.w, x0.w, a1_{m}))));
                a1_{m} = fma(w11.x, x1.x, fma(w11.y, x1.y, fma(w11.z, x1.z, fma(w11.w, x1.w, a1_{m}))));
                a1_{m} = fma(w12.x, x2.x, fma(w12.y, x2.y, fma(w12.z, x2.z, fma(w12.w, x2.w, a1_{m}))));
                a1_{m} = fma(w13.x, x3.x, fma(w13.y, x3.y, fma(w13.z, x3.z, fma(w13.w, x3.w, a1_{m}))));
            }}"""
            for m in range(m_rows)
        )
        load_nw = """
            const device T* nwk = norm_w + k_base;
            float4 nw0 = 1.0f + float4(float(nwk[0]), float(nwk[1]), float(nwk[2]), float(nwk[3]));
            float4 nw1 = 1.0f + float4(float(nwk[4]), float(nwk[5]), float(nwk[6]), float(nwk[7]));
            float4 nw2 = 1.0f + float4(float(nwk[8]), float(nwk[9]), float(nwk[10]), float(nwk[11]));
            float4 nw3 = 1.0f + float4(float(nwk[12]), float(nwk[13]), float(nwk[14]), float(nwk[15]));"""

    red_store = "\n".join(
        f"""
        a0_{m} = simd_sum(a0_{m}); a1_{m} = simd_sum(a1_{m});
        if (lane == 0u) {{ s_w[0][warp][{m}] = a0_{m}; s_w[1][warp][{m}] = a1_{m}; }}"""
        for m in range(m_rows)
    )
    write_out = "\n".join(
        f"""
            float v_{m} = (s_w[ri][0][{m}] + s_w[ri][1][{m}] + s_w[ri][2][{m}] + s_w[ri][3][{m}]) * {inv_hc}f;
            float sig_{m} = 1.0f / (1.0f + exp(-v_{m}));
            if (r < {lowrank}u) {{
                mix[{m} * {lowrank}u + r] = T(v_{m} * sig_{m});
            }} else {{
                inj[{m} * {hc_count}u + (r - {lowrank}u)] = T(2.0f * sig_{m});
            }}"""
        for m in range(m_rows)
    )
    source = f"""
        uint tid = thread_position_in_threadgroup.x; // 0..127 (4 warps = 4 streams)
        uint lane = tid & 31u;
        uint warp = tid >> 5;
        uint tgid = threadgroup_position_in_grid.x;
        uint r0 = tgid * 2u;
        uint r1 = r0 + 1u;

        threadgroup float s_ir[{m_rows}][4];
        {step1_body}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const device uint4* w0_q4 = (const device uint4*)(w_q + r0 * 2048u);
        const device uint4* w1_q4 = (const device uint4*)(w_q + r1 * 2048u);
        const device auto* sc0_row = scales + r0 * 128u;
        const device auto* bi0_row = biases + r0 * 128u;
        const device auto* sc1_row = scales + r1 * 128u;
        const device auto* bi1_row = biases + r1 * 128u;

{init_acc}
        #pragma unroll
        for (uint i = 0u; i < 4u; ++i) {{
            uint idx4 = i * 128u + tid;
            uint grp = idx4 >> 2;
            uint k_base = idx4 * 16u;
            uint s_k = k_base >> 11;
            uint c_k = k_base & 2047u;
            uint4 u0 = w0_q4[idx4];
            uint4 u1 = w1_q4[idx4];
            float sc0 = float(sc0_row[grp]); float bi0 = float(bi0_row[grp]);
            float sc1 = float(sc1_row[grp]); float bi1 = float(bi1_row[grp]);

            float4 w00 = fma(float4(u0.x & 0xFFu, (u0.x >> 8u) & 0xFFu, (u0.x >> 16u) & 0xFFu, u0.x >> 24u), sc0, bi0);
            float4 w01 = fma(float4(u0.y & 0xFFu, (u0.y >> 8u) & 0xFFu, (u0.y >> 16u) & 0xFFu, u0.y >> 24u), sc0, bi0);
            float4 w02 = fma(float4(u0.z & 0xFFu, (u0.z >> 8u) & 0xFFu, (u0.z >> 16u) & 0xFFu, u0.z >> 24u), sc0, bi0);
            float4 w03 = fma(float4(u0.w & 0xFFu, (u0.w >> 8u) & 0xFFu, (u0.w >> 16u) & 0xFFu, u0.w >> 24u), sc0, bi0);
            float4 w10 = fma(float4(u1.x & 0xFFu, (u1.x >> 8u) & 0xFFu, (u1.x >> 16u) & 0xFFu, u1.x >> 24u), sc1, bi1);
            float4 w11 = fma(float4(u1.y & 0xFFu, (u1.y >> 8u) & 0xFFu, (u1.y >> 16u) & 0xFFu, u1.y >> 24u), sc1, bi1);
            float4 w12 = fma(float4(u1.z & 0xFFu, (u1.z >> 8u) & 0xFFu, (u1.z >> 16u) & 0xFFu, u1.z >> 24u), sc1, bi1);
            float4 w13 = fma(float4(u1.w & 0xFFu, (u1.w >> 8u) & 0xFFu, (u1.w >> 16u) & 0xFFu, u1.w >> 24u), sc1, bi1);
            {load_nw}
            {fma_acc}
        }}

        threadgroup float s_w[2][4][{m_rows}];
        {red_store}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < 2u) {{
            uint ri = tid;
            uint r = r0 + ri;
            {write_out}
        }}
    """
    eps_tag = str(eps).replace("-", "m").replace(".", "p")
    return mx.fast.metal_kernel(
        name=f"qwen4_hc_inj_norm_di_q8_lr{lowrank}_hc{hc_count}_m{m_rows}_e{eps_tag}_f{int(is_fp16)}",
        input_names=["streams", "branch", "prev_inj", "norm_w", "w_q", "scales", "biases"],
        output_names=["streams_out", "normed", "mix", "inj"],
        source=source,
    )


def qwen4_hc_inject_norm_down_inj_q8_metal(
    streams: mx.array,
    branch: mx.array,
    prev_inj: mx.array,
    norm_w: mx.array,
    w_q: mx.array,
    scales: mx.array,
    biases: mx.array,
    *,
    lowrank: int = 256,
    hc_count: int = 4,
    hidden_size: int = 2048,
    eps: float = 1e-6,
) -> tuple[mx.array, mx.array, mx.array, mx.array]:
    """Mega-fused inject + grouped RMSNorm + 8-bit down_inj_proj + silu/sigmoid split (1 launch)."""
    orig_lead = branch.shape[:-1]
    rows = 1
    for d in orig_lead:
        rows *= d
    hc_dim = hc_count * hidden_size
    kernel = _get_hc_inject_norm_down_inj_q8_kernel(
        hc_dim, lowrank, hc_count, rows, eps, streams.dtype == mx.float16
    )
    streams_out, normed, mix, inj = kernel(
        inputs=[
            streams.reshape(rows, hc_dim),
            branch.reshape(rows, hidden_size),
            prev_inj.reshape(rows, hc_count),
            norm_w,
            w_q,
            scales,
            biases,
        ],
        template=[("T", streams.dtype)],
        grid=(((lowrank + hc_count) // 2) * 128, 1, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(rows, hc_dim), (rows, hc_dim), (rows, lowrank), (rows, hc_count)],
        output_dtypes=[streams.dtype, streams.dtype, streams.dtype, streams.dtype],
    )
    return (
        streams_out.reshape(*orig_lead, hc_dim),
        normed.reshape(*orig_lead, hc_dim),
        mix.reshape(*orig_lead, lowrank),
        inj.reshape(*orig_lead, hc_count),
    )


@lru_cache(maxsize=8)
def _get_moe_router_topk_kernel(num_experts: int, top_k: int, norm_topk: bool):
    """Single-dispatch FP32 softmax + exact top-K + optional renormalization for 256-expert router."""
    assert num_experts == 256 and top_k <= 16
    norm_code = (
        f"""
            float denom = 0.0f;
            #pragma unroll
            for (uint k = 0u; k < {top_k}u; ++k) denom += s_w[k];
            float inv_d = 1.0f / (denom + 1e-20f);
            weights[row * {top_k}u + tid] = T(s_w[tid] * inv_d);
        """
        if norm_topk
        else f"weights[row * {top_k}u + tid] = T(s_w[tid]);"
    )
    source = f"""
        uint tid = thread_position_in_threadgroup.x; // 0..255
        uint lane = tid & 31u;
        uint warp = tid >> 5;                        // 0..7
        uint row = threadgroup_position_in_grid.x;

        float x = float(logits[row * 256u + tid]);

        // 1. Numerically stable FP32 softmax across all 256 experts
        float wm = simd_max(x);
        threadgroup float s_red[8];
        threadgroup uint s_u[8];
        if (lane == 0u) s_red[warp] = wm;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float max_v = max(max(max(s_red[0], s_red[1]), max(s_red[2], s_red[3])),
                          max(max(s_red[4], s_red[5]), max(s_red[6], s_red[7])));

        float ex = exp(x - max_v);
        float ws = simd_sum(ex);
        if (lane == 0u) s_red[warp] = ws;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float sum_e = (s_red[0] + s_red[1] + s_red[2] + s_red[3]) +
                      (s_red[4] + s_red[5] + s_red[6] + s_red[7]);
        float p = ex / sum_e;

        // 2. Exact top-K selection (8 parallel reductions over 256 threads)
        threadgroup uint s_idx[{top_k}];
        threadgroup float s_w[{top_k}];
        float cur = p;
        for (uint k = 0u; k < {top_k}u; ++k) {{
            float lm = simd_max(cur);
            if (lane == 0u) s_red[warp] = lm;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float gm = max(max(max(s_red[0], s_red[1]), max(s_red[2], s_red[3])),
                           max(max(s_red[4], s_red[5]), max(s_red[6], s_red[7])));
            uint cand = (cur == gm) ? tid : 256u;
            uint lc = simd_min(cand);
            if (lane == 0u) s_u[warp] = lc;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint win = min(min(min(s_u[0], s_u[1]), min(s_u[2], s_u[3])),
                           min(min(s_u[4], s_u[5]), min(s_u[6], s_u[7])));
            if (tid == win) {{
                s_idx[k] = tid;
                s_w[k] = cur;
                cur = -1.0f;
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }}

        if (tid < {top_k}u) {{
            indices[row * {top_k}u + tid] = s_idx[tid];
            {norm_code}
        }}
    """
    return mx.fast.metal_kernel(
        name=f"qwen4_moe_router_topk_e{num_experts}_k{top_k}_n{int(norm_topk)}",
        input_names=["logits"],
        output_names=["indices", "weights"],
        source=source,
    )


def qwen4_moe_router_topk_metal(
    logits: mx.array,
    top_k: int = 8,
    norm_topk: bool = True,
) -> tuple[mx.array, mx.array]:
    """Single-dispatch fused softmax + top-K + renormalize for 256-expert router."""
    orig_lead = logits.shape[:-1]
    rows = 1
    for d in orig_lead:
        rows *= d
    kernel = _get_moe_router_topk_kernel(logits.shape[-1], top_k, norm_topk)
    indices, weights = kernel(
        inputs=[logits.reshape(rows, logits.shape[-1])],
        template=[("T", logits.dtype)],
        grid=(rows * 256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(rows, top_k), (rows, top_k)],
        output_dtypes=[mx.uint32, logits.dtype],
    )
    return indices.reshape(*orig_lead, top_k), weights.reshape(*orig_lead, top_k)


@lru_cache(maxsize=16)
def _get_moe_router_topk_dedup_kernel(num_experts: int, top_k: int, norm_topk: bool, m_rows: int):
    """Single-TG FP32 softmax + top-K + O(1) parallel expert deduplication for M=1..8 decode rows.

    Every thread `tid` (0..255) owns expert `tid`. After selecting top-K per row in exact FP32,
    a single 256-thread prefix sum packs all unique experts in ascending order into `uniq_exp[0..U-1]`
    with `uniq_slots[u, m]` (-1 if row m does not use expert u) and `uniq_weights[u, m]`.
    """
    assert num_experts == 256 and top_k <= 16 and 1 <= m_rows <= 8
    max_u = m_rows * top_k
    norm_code = (
        f"""
            float denom = 0.0f;
            #pragma unroll
            for (uint k = 0u; k < {top_k}u; ++k) denom += s_w[k];
            float inv_d = 1.0f / (denom + 1e-20f);
            #pragma unroll
            for (uint k = 0u; k < {top_k}u; ++k) s_w[k] *= inv_d;
        """
        if norm_topk
        else ""
    )
    source = f"""
        uint tid = thread_position_in_threadgroup.x; // 0..255 (1 thread per expert!)
        uint lane = tid & 31u;
        uint warp = tid >> 5;                        // 0..7

        threadgroup float s_red[8];
        threadgroup uint s_u[8];
        threadgroup float s_wv[64];
        threadgroup uint s_wi[64];
        threadgroup uint s_idx[{top_k}];
        threadgroup float s_w[{top_k}];

        int my_slot[{m_rows}];
        float my_w[{m_rows}];
        uint my_used = 0u;
        #pragma unroll
        for (uint m = 0u; m < {m_rows}u; ++m) {{
            my_slot[m] = -1;
            my_w[m] = 0.0f;
        }}

        for (uint row = 0u; row < {m_rows}u; ++row) {{
            float x = float(logits[row * 256u + tid]);
            float wm = simd_max(x);
            if (lane == 0u) s_red[warp] = wm;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float max_v = max(max(max(s_red[0], s_red[1]), max(s_red[2], s_red[3])),
                              max(max(s_red[4], s_red[5]), max(s_red[6], s_red[7])));

            float ex = exp(x - max_v);
            float ws = simd_sum(ex);
            if (lane == 0u) s_red[warp] = ws;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float sum_e = (s_red[0] + s_red[1] + s_red[2] + s_red[3]) +
                          (s_red[4] + s_red[5] + s_red[6] + s_red[7]);
            float p = ex / sum_e;

            // Step 1: Each warp finds its own top-K in ZERO threadgroup barriers!
            float cur = p;
            #pragma unroll
            for (uint k = 0u; k < {top_k}u; ++k) {{
                float lm = simd_max(cur);
                uint lc = simd_min((cur == lm) ? tid : 256u);
                if (tid == lc) {{
                    s_wv[warp * {top_k}u + k] = cur;
                    s_wi[warp * {top_k}u + k] = tid;
                    cur = -1.0f;
                }}
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // Step 2: Warp 0 merges 8 * top_k = 64 candidates into global top-K in ZERO barriers!
            if (warp == 0u) {{
                float v0 = s_wv[lane];
                uint i0 = s_wi[lane];
                float v1 = s_wv[lane + 32u];
                uint i1 = s_wi[lane + 32u];
                // Keep larger in (v0, i0), smaller in (v1, i1)
                if (v1 > v0 || (v1 == v0 && i1 < i0)) {{
                    float tv = v0; v0 = v1; v1 = tv;
                    uint ti = i0; i0 = i1; i1 = ti;
                }}
                #pragma unroll
                for (uint k = 0u; k < {top_k}u; ++k) {{
                    float gm = simd_max(v0);
                    uint win_id = simd_min((v0 == gm) ? i0 : 256u);
                    if (v0 == gm && i0 == win_id) {{
                        s_idx[k] = i0;
                        s_w[k] = v0;
                        v0 = v1; i0 = i1;
                        v1 = -1.0f; i1 = 256u;
                    }}
                }}
                if (lane == 0u) {{
                    {norm_code}
                }}
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint k = 0u; k < {top_k}u; ++k) {{
                if (s_idx[k] == tid) {{
                    my_slot[row] = int(row * {top_k}u + k);
                    my_w[row] = s_w[k];
                    my_used = 1u;
                }}
            }}
            if (tid < {top_k}u) {{
                indices[row * {top_k}u + tid] = s_idx[tid];
                weights[row * {top_k}u + tid] = T(s_w[tid]);
            }}
        }}

        // Parallel 256-thread exclusive prefix sum over `my_used` (0 or 1)
        uint w_inc = simd_prefix_inclusive_sum(my_used);
        if (lane == 31u) s_u[warp] = w_inc;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint warp_off = 0u;
        for (uint w = 0u; w < warp; ++w) warp_off += s_u[w];
        uint total_u = s_u[0] + s_u[1] + s_u[2] + s_u[3] + s_u[4] + s_u[5] + s_u[6] + s_u[7];

        if (my_used != 0u) {{
            uint u = warp_off + w_inc - 1u;
            uniq_exp[u] = tid;
            #pragma unroll
            for (uint m = 0u; m < {m_rows}u; ++m) {{
                uniq_slots[u * {m_rows}u + m] = my_slot[m];
                uniq_weights[u * {m_rows}u + m] = T(my_w[m]);
            }}
        }}
        if (tid < {max_u}u && tid >= total_u) {{
            uniq_exp[tid] = 0xFFFFFFFFu;
        }}
    """
    return mx.fast.metal_kernel(
        name=f"qwen4_moe_router_dedup_e{num_experts}_k{top_k}_n{int(norm_topk)}_m{m_rows}",
        input_names=["logits"],
        output_names=["indices", "weights", "uniq_exp", "uniq_slots", "uniq_weights"],
        source=source,
    )


def qwen4_moe_router_topk_dedup_metal(
    logits: mx.array,
    top_k: int = 8,
    norm_topk: bool = True,
) -> tuple[mx.array, mx.array, mx.array, mx.array, mx.array]:
    """Fused router softmax + top-K + ascending expert deduplication for M=1..8 rows."""
    orig_lead = logits.shape[:-1]
    rows = 1
    for d in orig_lead:
        rows *= d
    max_u = rows * top_k
    kernel = _get_moe_router_topk_dedup_kernel(logits.shape[-1], top_k, norm_topk, rows)
    indices, weights, uniq_exp, uniq_slots, uniq_weights = kernel(
        inputs=[logits.reshape(rows, logits.shape[-1])],
        template=[("T", logits.dtype)],
        grid=(256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[
            (rows, top_k),
            (rows, top_k),
            (max_u,),
            (max_u, rows),
            (max_u, rows),
        ],
        output_dtypes=[mx.uint32, logits.dtype, mx.uint32, mx.int32, logits.dtype],
    )
    return (
        indices.reshape(*orig_lead, top_k),
        weights.reshape(*orig_lead, top_k),
        uniq_exp,
        uniq_slots,
        uniq_weights,
    )


# ---------------------------------------------------------------------------
# 4. QSA Sparse Block Attention Metal Kernel (active when kv_len > budget)
# ---------------------------------------------------------------------------

_QSA_SPARSE_ATTN_SOURCE = r"""
    uint row_idx = threadgroup_position_in_grid.y;
    uint simd_gid = simdgroup_index_in_threadgroup;
    uint simd_lid = thread_index_in_simdgroup;

    constexpr int BN = 32;
    constexpr int BD = 32;
    constexpr int qk_per_thread = D_SIZE / BD;
    constexpr int v_per_thread = D_SIZE / BD;

    typedef float U;
    thread U q[qk_per_thread];
    thread U o[v_per_thread];
    threadgroup U outputs[BN * BD];
    threadgroup U max_scores[BN];
    threadgroup U sum_exp_scores[BN];

    int key_length = int(k_size[0]);
    int kv_stride = int(keys_shape[2]);
    int Q_LEN = int(queries_shape[2]);
    int query_idx = int(row_idx % Q_LEN);
    int batch_head_idx = int(row_idx / Q_LEN);
    int batch_idx = batch_head_idx / NUM_Q_HEADS;
    int q_head_idx = batch_head_idx - batch_idx * NUM_Q_HEADS;
    int kv_head_idx = q_head_idx / GQA_FACTOR;
    int query_end = int(query_ends[batch_idx * Q_LEN + query_idx]);

    const device T* qptr =
        queries + ((batch_head_idx * Q_LEN + query_idx) * D_SIZE) +
        int(simd_lid) * qk_per_thread;
    device T* optr =
        out + ((batch_head_idx * Q_LEN + query_idx) * D_SIZE) +
        int(simd_gid) * v_per_thread;

    U s = U(scale[0]);
    for (int i = 0; i < qk_per_thread; ++i) {
        q[i] = s * static_cast<U>(qptr[i]);
    }
    for (int i = 0; i < v_per_thread; ++i) {
        o[i] = 0;
    }

    int blocks_offset = (batch_idx * Q_LEN + query_idx) * TOPK_BLOCKS;
    U max_score = -3.4028234663852886e38f;
    U sum_exp_score = 0;

    for (int selected_idx = int(simd_gid); selected_idx < SELECTED_LENGTH;
         selected_idx += BN) {
        int block_slot = selected_idx / BLOCK_SIZE;
        int block_offset = selected_idx - block_slot * BLOCK_SIZE;
        int block_idx = int(block_indices[blocks_offset + block_slot]);
        int key_pos = block_idx * BLOCK_SIZE + block_offset;
        bool valid = block_idx >= 0 && key_pos < key_length && key_pos < query_end;

        U score = -3.4028234663852886e38f;
        if (valid) {
            const device T* kptr =
                keys + (((batch_idx * NUM_KV_HEADS + kv_head_idx) * kv_stride +
                         key_pos) * D_SIZE) +
                int(simd_lid) * qk_per_thread;
            score = 0;
            for (int j = 0; j < qk_per_thread; ++j) {
                score += q[j] * static_cast<U>(kptr[j]);
            }
            score = simd_sum(score);
        }

        U new_max = max(max_score, score);
        U factor = fast::exp(max_score - new_max);
        U exp_score = valid ? fast::exp(score - new_max) : U(0);
        max_score = new_max;
        sum_exp_score = sum_exp_score * factor + exp_score;

        if (valid) {
            const device T* vptr =
                values + (((batch_idx * NUM_KV_HEADS + kv_head_idx) * kv_stride +
                           key_pos) * D_SIZE) +
                int(simd_lid) * v_per_thread;
            for (int j = 0; j < v_per_thread; ++j) {
                o[j] = o[j] * factor + exp_score * static_cast<U>(vptr[j]);
            }
        } else {
            for (int j = 0; j < v_per_thread; ++j) {
                o[j] *= factor;
            }
        }
    }

    // Incomplete tail block (up to BLOCK_SIZE - 1 tokens)
    int tail_start = (query_end / BLOCK_SIZE) * BLOCK_SIZE;
    int tail_pos = tail_start + int(simd_gid);
    bool valid_tail = tail_pos < query_end && tail_pos < key_length;
    if (valid_tail) {
        const device T* kptr =
            keys + (((batch_idx * NUM_KV_HEADS + kv_head_idx) * kv_stride +
                     tail_pos) * D_SIZE) +
            int(simd_lid) * qk_per_thread;
        U score = 0;
        for (int j = 0; j < qk_per_thread; ++j) {
            score += q[j] * static_cast<U>(kptr[j]);
        }
        score = simd_sum(score);

        U new_max = max(max_score, score);
        U factor = fast::exp(max_score - new_max);
        U exp_score = fast::exp(score - new_max);
        max_score = new_max;
        sum_exp_score = sum_exp_score * factor + exp_score;

        const device T* vptr =
            values + (((batch_idx * NUM_KV_HEADS + kv_head_idx) * kv_stride +
                       tail_pos) * D_SIZE) +
            int(simd_lid) * v_per_thread;
        for (int j = 0; j < v_per_thread; ++j) {
            o[j] = o[j] * factor + exp_score * static_cast<U>(vptr[j]);
        }
    }

    if (simd_lid == 0) {
        max_scores[simd_gid] = max_score;
        sum_exp_scores[simd_gid] = sum_exp_score;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    max_score = max_scores[simd_lid];
    U new_max = simd_max(max_score);
    U factor = fast::exp(max_score - new_max);
    U total_sum = simd_sum(sum_exp_scores[simd_lid] * factor);

    for (int i = 0; i < v_per_thread; ++i) {
        outputs[simd_lid * BD + simd_gid] = o[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        o[i] = simd_sum(outputs[simd_gid * BD + simd_lid] * factor);
        o[i] = total_sum == 0 ? U(0) : (o[i] / total_sum);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (simd_lid == 0) {
        for (int i = 0; i < v_per_thread; ++i) {
            optr[i] = static_cast<T>(o[i]);
        }
    }
"""


@lru_cache(maxsize=32)
def _get_qsa_sparse_attention_kernel(
    d_size: int,
    selected_length: int,
    block_size: int,
    topk_blocks: int,
    num_q_heads: int,
    num_kv_heads: int,
):
    gqa = num_q_heads // num_kv_heads
    defs = (
        f"constexpr int D_SIZE = {d_size};\n"
        f"constexpr int SELECTED_LENGTH = {selected_length};\n"
        f"constexpr int BLOCK_SIZE = {block_size};\n"
        f"constexpr int TOPK_BLOCKS = {topk_blocks};\n"
        f"constexpr int NUM_Q_HEADS = {num_q_heads};\n"
        f"constexpr int NUM_KV_HEADS = {num_kv_heads};\n"
        f"constexpr int GQA_FACTOR = {gqa};\n"
    )
    return mx.fast.metal_kernel(
        name=(
            f"qwen4_qsa_sparse_d{d_size}_sel{selected_length}"
            f"_bs{block_size}_tk{topk_blocks}_qh{num_q_heads}_kh{num_kv_heads}"
        ),
        input_names=["queries", "keys", "values", "block_indices", "query_ends", "scale", "k_size"],
        output_names=["out"],
        header=_QWEN4_METAL_HEADER,
        source=defs + _QSA_SPARSE_ATTN_SOURCE,
    )


def qsa_sparse_attention_metal(
    queries: mx.array,
    keys: mx.array,
    values: mx.array,
    block_indices: mx.array,
    query_ends: mx.array,
    *,
    scale: float,
    block_size: int,
    kv_len: int | None = None,
) -> mx.array:
    """Fused Metal sparse block attention for QSA (`queries`: `(B, Hq, L, D)`, `keys/values`: `(B, Hkv, K_cap, D)`).

    Pass pre-allocated contiguous `(B, Hkv, cap, D)` KV cache buffers directly with `kv_len = cache.offset`
    so `mx.contiguous(keys)` / `mx.contiguous(values)` never copy the entire KV cache per decode step.
    """
    b, hq, q_len, d = queries.shape
    _, hkv, kv_cap, _ = keys.shape
    k_len = int(kv_cap) if kv_len is None else int(kv_len)
    topk_blocks = block_indices.shape[-1]
    selected_length = topk_blocks * block_size
    dtype = queries.dtype

    # Sort selected block indices along last axis for better DRAM locality
    sorted_blocks = mx.sort(block_indices.astype(mx.int32), axis=-1)
    kernel = _get_qsa_sparse_attention_kernel(
        d, selected_length, block_size, topk_blocks, hq, hkv
    )
    (out,) = kernel(
        inputs=[
            mx.contiguous(queries),
            mx.contiguous(keys),
            mx.contiguous(values),
            mx.contiguous(sorted_blocks),
            mx.contiguous(query_ends.astype(mx.int32)),
            mx.array([scale], dtype=mx.float32),
            mx.array([k_len], dtype=mx.int32),
        ],
        template=[("T", dtype)],
        grid=(32, b * hq * q_len, 32),
        threadgroup=(32, 1, 32),
        output_shapes=[(b, hq, q_len, d)],
        output_dtypes=[dtype],
    )
    return out


# ---------------------------------------------------------------------------
# Fused Metal QSA Indexer Scoring Kernel
# Replaces fp16->fp32 cast + matmul + ReLU + head sum + causal mask (7 ops -> 1)
# and reads directly from pre-allocated contiguous `blk_keys` (zero slice copy!)
# ---------------------------------------------------------------------------

@lru_cache(maxsize=16)
def _get_qsa_indexer_score_kernel(h_idx: int, d_idx: int):
    elems_per_lane = d_idx // 32
    q_total = h_idx * d_idx
    source = f"""
        constexpr int H_IDX = {h_idx};
        constexpr int D_IDX = {d_idx};
        constexpr int E_PER_LANE = {elems_per_lane};
        constexpr int Q_TOTAL = {q_total};
        constexpr int NUM_WARPS = 8;
        constexpr int BLOCKS_PER_WARP = 4;
        constexpr int BLOCKS_PER_TG = NUM_WARPS * BLOCKS_PER_WARP;

        uint tid = thread_position_in_threadgroup.x; // 0..255
        uint warp = tid >> 5;                         // 0..7
        uint lane = tid & 31u;                        // 0..31
        uint tg_x = threadgroup_position_in_grid.x;
        uint bs = threadgroup_position_in_grid.y;

        int q_len = int(queries_shape[2]);
        int b = int(bs) / q_len;
        int s = int(bs) - b * q_len;
        int num_blocks = int(n_blocks_arr[0]);
        int blk_cap = int(blk_keys_shape[2]);
        int comp_cnt = int(complete_counts[s]);
        float scale_val = scale_arr[0];

        threadgroup float q_sh[Q_TOTAL];
        for (int idx = int(tid); idx < Q_TOTAL; idx += 256) {{
            int h = idx / D_IDX;
            int d = idx - h * D_IDX;
            q_sh[idx] = float(queries[((b * H_IDX + h) * q_len + s) * D_IDX + d]);
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        int blk_base = int(tg_x) * BLOCKS_PER_TG;
        const device T* k_batch = blk_keys + (b * blk_cap) * D_IDX;
        device float* out_row = out + int(bs) * num_blocks;

        for (int it = 0; it < BLOCKS_PER_WARP; ++it) {{
            int blk = blk_base + it * NUM_WARPS + int(warp);
            if (blk >= num_blocks) continue;
            if (blk >= comp_cnt) {{
                if (lane == 0u) out_row[blk] = -INFINITY;
                continue;
            }}
            const device T* kptr = k_batch + blk * D_IDX + int(lane) * E_PER_LANE;
            float kv[E_PER_LANE];
            for (int c = 0; c < E_PER_LANE; ++c) {{
                kv[c] = float(kptr[c]);
            }}
            float total = 0.0f;
            for (int h = 0; h < H_IDX; ++h) {{
                int q_off = h * D_IDX + int(lane) * E_PER_LANE;
                float dot = 0.0f;
                for (int c = 0; c < E_PER_LANE; ++c) {{
                    dot += q_sh[q_off + c] * kv[c];
                }}
                dot = simd_sum(dot);
                total += (dot > 0.0f) ? dot : 0.0f;
            }}
            if (lane == 0u) {{
                out_row[blk] = total * scale_val;
            }}
        }}
    """
    return mx.fast.metal_kernel(
        name=f"qsa_indexer_score_h{h_idx}_d{d_idx}",
        input_names=["queries", "blk_keys", "complete_counts", "scale_arr", "n_blocks_arr"],
        output_names=["out"],
        source=source,
    )


def qsa_indexer_score_metal(
    queries: mx.array,
    blk_keys: mx.array,
    complete_counts: mx.array,
    *,
    num_blocks: int,
    scale: float,
) -> mx.array:
    """Fused FP16/BF16 QSA indexer block scoring (`sum_h ReLU(q_h @ k_blk^T) * scale` + causal mask).

    Reads directly from the pre-allocated contiguous `blk_keys` buffer `(B, 1, blk_cap, D_idx)`
    with zero slice copy and zero fp32 cast allocation.
    """
    b, h_idx, q_len, d_idx = (int(x) for x in queries.shape)
    dtype = queries.dtype
    n_tgs_x = (int(num_blocks) + 31) // 32
    kernel = _get_qsa_indexer_score_kernel(h_idx, d_idx)
    (out,) = kernel(
        inputs=[
            mx.contiguous(queries),
            mx.contiguous(blk_keys),
            mx.contiguous(complete_counts.astype(mx.int32)),
            mx.array([scale], dtype=mx.float32),
            mx.array([int(num_blocks)], dtype=mx.int32),
        ],
        template=[("T", dtype)],
        grid=(n_tgs_x * 256, b * q_len, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(b, q_len, int(num_blocks))],
        output_dtypes=[mx.float32],
    )
    return out


# ---------------------------------------------------------------------------
# Fast Coarse-to-Fine MTP Rescore (replaces 0.30ms argpartition + 0.15ms take/qmm
# with ~0.05ms zero-atomic Metal top-K + direct 6-bit g64 lm_head dot product!)
# ---------------------------------------------------------------------------

@lru_cache(maxsize=8)
def _get_coarse_strided_top2_kernel(num_tgs: int, top_per_tg: int):
    """Stage 1: Block-interleaved TGs scan coarse logits -> writes top-`top_per_tg` indices directly.

    Each TG owns 4-token blocks strided by `num_tgs * 4` (e.g., 128 tokens for 32 TGs), so
    ASCII/punctuation tokens (0..255) are distributed evenly across all 32 TGs (only 8 per TG)
    while keeping 4-element coalesced loads. `32 TGs * 2 = 64` candidates -> ZERO Stage-2 merge!
    """
    source = f"""
        uint tg = threadgroup_position_in_grid.x;
        uint tid = thread_position_in_threadgroup.x; // 0..255
        uint warp = tid >> 5;
        uint vocab = uint(c_logits_shape[0]);
        uint sub4 = tid & 3u;
        uint blk_base = tid >> 2; // 0..63
        uint block_stride = {num_tgs * 4}u;

        float v0 = -1e30f; uint i0 = 0u;
        float v1 = -1e30f; uint i1 = 0u;
        for (uint b = blk_base; ; b += 64u) {{
            uint i = b * block_stride + tg * 4u + sub4;
            if (i >= vocab) break;
            float v = float(c_logits[i]);
            if (v > v0) {{
                v1 = v0; i1 = i0;
                v0 = v; i0 = i;
            }} else if (v > v1) {{
                v1 = v; i1 = i;
            }}
        }}

        threadgroup float s_v[8];
        threadgroup uint s_i[8];

        float cur_v = v0;
        uint cur_i = i0;
        uint used_second = 0u;

        #pragma unroll
        for (uint k = 0u; k < {top_per_tg}u; ++k) {{
            float wm = simd_max(cur_v);
            uint win_lane = simd_min((cur_v == wm) ? tid : 256u);
            if (tid == win_lane) {{
                s_v[warp] = cur_v;
                s_i[warp] = cur_i;
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float gm = max(max(max(s_v[0], s_v[1]), max(s_v[2], s_v[3])),
                           max(max(s_v[4], s_v[5]), max(s_v[6], s_v[7])));
            uint gw = 0u;
            for (uint w = 0u; w < 8u; ++w) {{
                if (s_v[w] == gm) {{ gw = w; break; }}
            }}
            uint best_idx = s_i[gw];
            if (tid == 0u) {{
                top_ids[tg * {top_per_tg}u + k] = best_idx;
            }}
            if (cur_i == best_idx && cur_v == gm) {{
                if (used_second == 0u) {{
                    cur_v = v1; cur_i = i1; used_second = 1u;
                }} else {{
                    cur_v = -1e30f;
                }}
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }}
    """
    return mx.fast.metal_kernel(
        name=f"qwen4_coarse_strided_top{top_per_tg}_tg{num_tgs}",
        input_names=["c_logits"],
        output_names=["top_ids"],
        source=source,
    )


@lru_cache(maxsize=4)
def _get_rescore_argmax_prob_kernel(num_cand: int):
    """Stage 3: 1-TG 64-thread kernel returns (best_tok_int32, best_prob_f32) in ~3us."""
    assert num_cand == 64
    source = """
        uint tid = thread_position_in_threadgroup.x; // 0..63 (2 warps)
        uint lane = tid & 31u;
        uint warp = tid >> 5;
        float sc = scores[tid];
        uint id = top_ids[tid];

        float wm = simd_max(sc);
        uint wl = simd_min((sc == wm) ? tid : 64u);
        threadgroup float s_m[2];
        threadgroup uint s_i[2];
        threadgroup float s_sum[2];
        if (tid == wl) {
            s_m[warp] = sc;
            s_i[warp] = id;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float gm = max(s_m[0], s_m[1]);
        uint best_id = (s_m[0] >= s_m[1]) ? s_i[0] : s_i[1];

        float ex = exp(sc - gm);
        float ws = simd_sum(ex);
        if (lane == 0u) s_sum[warp] = ws;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float denom = s_sum[0] + s_sum[1];
            best_tok[0] = int(best_id);
            best_prob[0] = 1.0f / max(denom, 1.0f);
        }
    """
    return mx.fast.metal_kernel(
        name="qwen4_rescore_argmax_prob_64",
        input_names=["scores", "top_ids"],
        output_names=["best_tok", "best_prob"],
        source=source,
    )


@lru_cache(maxsize=8)
def _get_rescore_q6_g64_kernel(hidden_size: int, is_fp16: bool, has_bias: bool):
    """Stage 2: Direct 6-bit g64 dot product on candidate rows (ZERO mx.take copies!)."""
    assert hidden_size % 64 == 0
    num_groups = hidden_size // 64
    u32_per_row = num_groups * 12  # 6 bits * 64 / 32 = 12 uint32 per group
    assert num_groups == 32
    x_load = (
        """
        const device half4* xp = (const device half4*)(x + g * 64u + sub * 16u);
        float4 x0 = float4(xp[0]); float4 x1 = float4(xp[1]);
        float4 x2 = float4(xp[2]); float4 x3 = float4(xp[3]);"""
        if is_fp16
        else """
        const device T* xp = x + g * 64u + sub * 16u;
        float4 x0 = float4(float(xp[0]), float(xp[1]), float(xp[2]), float(xp[3]));
        float4 x1 = float4(float(xp[4]), float(xp[5]), float(xp[6]), float(xp[7]));
        float4 x2 = float4(float(xp[8]), float(xp[9]), float(xp[10]), float(xp[11]));
        float4 x3 = float4(float(xp[12]), float(xp[13]), float(xp[14]), float(xp[15]));"""
    )
    bias_add = " + float(bias[row])" if has_bias else ""
    inputs = ["x", "wq", "sc", "bi", "top_ids"] + (["bias"] if has_bias else [])
    source = f"""
        uint c = threadgroup_position_in_grid.x;
        uint row = top_ids[c];
        uint tid = thread_position_in_threadgroup.x; // 0..127 (4 warps)
        uint lane = tid & 31u;
        uint warp = tid >> 5;
        uint g = tid >> 2;   // 0..31
        uint sub = tid & 3u; // 0..3

        float s = float(sc[row * 32u + g]);
        float b = float(bi[row * 32u + g]);
        const device uint32_t* wp = wq + row * {u32_per_row}u + g * 12u + sub * 3u;
        uint32_t w0 = wp[0];
        uint32_t w1 = wp[1];
        uint32_t w2 = wp[2];
        {x_load}
        float4 q0 = float4(w0 & 63u, (w0 >> 6u) & 63u, (w0 >> 12u) & 63u, (w0 >> 18u) & 63u);
        float4 q1 = float4((w0 >> 24u) & 63u, ((w0 >> 30u) | (w1 << 2u)) & 63u, (w1 >> 4u) & 63u, (w1 >> 10u) & 63u);
        float4 q2 = float4((w1 >> 16u) & 63u, (w1 >> 22u) & 63u, ((w1 >> 28u) | (w2 << 4u)) & 63u, (w2 >> 2u) & 63u);
        float4 q3 = float4((w2 >> 8u) & 63u, (w2 >> 14u) & 63u, (w2 >> 20u) & 63u, (w2 >> 26u) & 63u);
        float xs = (x0.x+x0.y+x0.z+x0.w) + (x1.x+x1.y+x1.z+x1.w)
                 + (x2.x+x2.y+x2.z+x2.w) + (x3.x+x3.y+x3.z+x3.w);
        float d = dot(q0, x0) + dot(q1, x1) + dot(q2, x2) + dot(q3, x3);
        float acc = fma(s, d, b * xs);
        acc = simd_sum(acc);
        threadgroup float s_w[4];
        if (lane == 0u) s_w[warp] = acc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {{
            scores[c] = (s_w[0] + s_w[1] + s_w[2] + s_w[3]){bias_add};
        }}
    """
    return mx.fast.metal_kernel(
        name=f"qwen4_rescore_q6_g64_v2_h{hidden_size}_f{int(is_fp16)}_b{int(has_bias)}",
        input_names=inputs,
        output_names=["scores"],
        source=source,
    )


@lru_cache(maxsize=4)
def _get_select_top64_from_128_kernel():
    """Stage 1.5: 1-TG 128-thread (4 warps) extracts per-warp top-16 = 64 candidates in 0 barriers."""
    source = """
        uint tid = thread_position_in_threadgroup.x; // 0..127 (4 warps x 32)
        uint lane = tid & 31u;
        uint warp = tid >> 5;
        float cur_v = in_vals[tid];
        uint cur_i = in_ids[tid];
        #pragma unroll
        for (uint k = 0u; k < 16u; ++k) {
            float wm = simd_max(cur_v);
            uint wl = simd_min((cur_v == wm) ? lane : 32u);
            if (lane == wl) {
                top_ids[warp * 16u + k] = cur_i;
                cur_v = -1e30f;
            }
        }
    """
    return mx.fast.metal_kernel(
        name="qwen4_select_top64_from128_w16",
        input_names=["in_vals", "in_ids"],
        output_names=["top_ids"],
        source=source,
    )


@lru_cache(maxsize=8)
def _get_coarse_strided_top2_val_kernel(num_tgs: int, top_per_tg: int):
    """Stage 1: Block-interleaved TGs scan coarse logits -> writes top-`top_per_tg` (val, idx)."""
    source = f"""
        uint tg = threadgroup_position_in_grid.x;
        uint tid = thread_position_in_threadgroup.x; // 0..255
        uint warp = tid >> 5;
        uint vocab = uint(c_logits_shape[0]);
        uint sub4 = tid & 3u;
        uint blk_base = tid >> 2; // 0..63
        uint block_stride = {num_tgs * 4}u;

        float v0 = -1e30f; uint i0 = 0u;
        float v1 = -1e30f; uint i1 = 0u;
        for (uint b = blk_base; ; b += 64u) {{
            uint i = b * block_stride + tg * 4u + sub4;
            if (i >= vocab) break;
            float v = float(c_logits[i]);
            if (v > v0) {{
                v1 = v0; i1 = i0;
                v0 = v; i0 = i;
            }} else if (v > v1) {{
                v1 = v; i1 = i;
            }}
        }}

        threadgroup float s_v[8];
        threadgroup uint s_i[8];

        float cur_v = v0;
        uint cur_i = i0;
        uint used_second = 0u;

        #pragma unroll
        for (uint k = 0u; k < {top_per_tg}u; ++k) {{
            float wm = simd_max(cur_v);
            uint win_lane = simd_min((cur_v == wm) ? tid : 256u);
            if (tid == win_lane) {{
                s_v[warp] = cur_v;
                s_i[warp] = cur_i;
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float gm = max(max(max(s_v[0], s_v[1]), max(s_v[2], s_v[3])),
                           max(max(s_v[4], s_v[5]), max(s_v[6], s_v[7])));
            uint gw = 0u;
            for (uint w = 0u; w < 8u; ++w) {{
                if (s_v[w] == gm) {{ gw = w; break; }}
            }}
            uint best_idx = s_i[gw];
            if (tid == 0u) {{
                out_vals[tg * {top_per_tg}u + k] = gm;
                out_ids[tg * {top_per_tg}u + k] = best_idx;
            }}
            if (cur_i == best_idx && cur_v == gm) {{
                if (used_second == 0u) {{
                    cur_v = v1; cur_i = i1; used_second = 1u;
                }} else {{
                    cur_v = -1e30f;
                }}
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }}
    """
    return mx.fast.metal_kernel(
        name=f"qwen4_coarse_strided_top{top_per_tg}_val_tg{num_tgs}",
        input_names=["c_logits"],
        output_names=["out_vals", "out_ids"],
        source=source,
    )


def qwen4_coarse_top_rescore_q6_metal(
    c_logits: mx.array,
    x_last: mx.array,
    wq: mx.array,
    sc: mx.array,
    bi: mx.array,
    *,
    bias: mx.array | None = None,
    top_k: int = 64,
    return_prob: bool = False,
):
    """Fused strided 64x2=128 -> top-64 coarse selection + direct 6-bit g64 rescore -> (tok[, prob])."""
    num_tgs = 64
    top_per_tg = 2  # 64 * 2 = 128 candidates (only 4 ASCII tokens/TG!) -> zero-barrier top-64!
    k1 = _get_coarse_strided_top2_val_kernel(num_tgs, top_per_tg)
    out_vals, out_ids = k1(
        inputs=[c_logits],
        template=[("T", c_logits.dtype)],
        grid=(num_tgs * 256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(num_tgs * top_per_tg,), (num_tgs * top_per_tg,)],
        output_dtypes=[mx.float32, mx.uint32],
    )
    k15 = _get_select_top64_from_128_kernel()
    (top_ids,) = k15(
        inputs=[out_vals, out_ids],
        grid=(128, 1, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(64,)],
        output_dtypes=[mx.uint32],
    )
    num_cand = 64
    x1d = x_last.reshape(-1)
    k2 = _get_rescore_q6_g64_kernel(x1d.shape[0], x1d.dtype == mx.float16, bias is not None)
    k2_in = [x1d, wq, sc, bi, top_ids] + ([bias] if bias is not None else [])
    (scores,) = k2(
        inputs=k2_in,
        template=[("T", x1d.dtype)],
        grid=(num_cand * 128, 1, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(num_cand,)],
        output_dtypes=[mx.float32],
    )
    k3 = _get_rescore_argmax_prob_kernel(num_cand)
    best_tok, best_prob = k3(
        inputs=[scores, top_ids],
        grid=(64, 1, 1),
        threadgroup=(64, 1, 1),
        output_shapes=[(1,), (1,)],
        output_dtypes=[mx.int32, mx.float32],
    )
    tok_s = best_tok.reshape(())
    if return_prob:
        return tok_s, best_prob.reshape(())
    return tok_s


def qwen4_coarse_top64_rescore_q6_metal(
    c_logits: mx.array,
    x_last: mx.array,
    wq: mx.array,
    sc: mx.array,
    bi: mx.array,
    *,
    bias: mx.array | None = None,
) -> tuple[mx.array, mx.array]:
    """Fused strided 64x2=128 coarse selection + direct 6-bit g64 rescore -> `(top_ids[128], q6_scores[128])`.

    Skips Stage-1.5 narrowing (1 fewer Metal dispatch) and rescores all 128 strided candidates
    with exact 6-bit `lm_head` weights in ~0.07ms (~20/20 top-20 recall, zero `mx.argpartition`
    over 248K vocab) so `temp > 0` MTP drafting hits exact-6-bit acceptance at coarse-head speed.
    """
    num_tgs = 64
    top_per_tg = 2
    num_cand = num_tgs * top_per_tg  # 128
    k1 = _get_coarse_strided_top2_kernel(num_tgs, top_per_tg)
    (top_ids,) = k1(
        inputs=[c_logits],
        template=[("T", c_logits.dtype)],
        grid=(num_tgs * 256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(num_cand,)],
        output_dtypes=[mx.uint32],
    )
    x1d = x_last.reshape(-1)
    k2 = _get_rescore_q6_g64_kernel(x1d.shape[0], x1d.dtype == mx.float16, bias is not None)
    k2_in = [x1d, wq, sc, bi, top_ids] + ([bias] if bias is not None else [])
    (scores,) = k2(
        inputs=k2_in,
        template=[("T", x1d.dtype)],
        grid=(num_cand * 128, 1, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(num_cand,)],
        output_dtypes=[mx.float32],
    )
    return top_ids.astype(mx.int32), scores


@lru_cache(maxsize=8)
def _get_batch_coarse_strided_top2_kernel(num_tgs: int, top_per_tg: int):
    source = f"""
        uint tg = threadgroup_position_in_grid.x;
        uint row_m = threadgroup_position_in_grid.y;
        uint tid = thread_position_in_threadgroup.x;
        uint warp = tid >> 5;
        uint vocab = uint(c_logits_shape[1]);
        uint sub4 = tid & 3u;
        uint blk_base = tid >> 2;
        uint block_stride = {num_tgs * 4}u;
        const device T* row_c = c_logits + row_m * vocab;

        float v0 = -1e30f; uint i0 = 0u;
        float v1 = -1e30f; uint i1 = 0u;
        for (uint b = blk_base; ; b += 64u) {{
            uint i = b * block_stride + tg * 4u + sub4;
            if (i >= vocab) break;
            float v = float(row_c[i]);
            if (v > v0) {{ v1 = v0; i1 = i0; v0 = v; i0 = i; }}
            else if (v > v1) {{ v1 = v; i1 = i; }}
        }}
        threadgroup float s_v[8];
        threadgroup uint s_i[8];
        float cur_v = v0; uint cur_i = i0; uint used_second = 0u;
        #pragma unroll
        for (uint k = 0u; k < {top_per_tg}u; ++k) {{
            float wm = simd_max(cur_v);
            uint win_lane = simd_min((cur_v == wm) ? tid : 256u);
            if (tid == win_lane) {{ s_v[warp] = cur_v; s_i[warp] = cur_i; }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float gm = max(max(max(s_v[0], s_v[1]), max(s_v[2], s_v[3])),
                           max(max(s_v[4], s_v[5]), max(s_v[6], s_v[7])));
            uint gw = 0u;
            for (uint w = 0u; w < 8u; ++w) {{ if (s_v[w] == gm) {{ gw = w; break; }} }}
            uint best_idx = s_i[gw];
            if (tid == 0u) {{
                out_ids[row_m * {num_tgs * top_per_tg}u + tg * {top_per_tg}u + k] = best_idx;
            }}
            if (cur_i == best_idx && cur_v == gm) {{
                if (used_second == 0u) {{ cur_v = v1; cur_i = i1; used_second = 1u; }}
                else {{ cur_v = -1e30f; }}
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }}
    """
    return mx.fast.metal_kernel(
        name=f"qwen4_batch_coarse_top{top_per_tg}_tg{num_tgs}",
        input_names=["c_logits"],
        output_names=["out_ids"],
        source=source,
    )


@lru_cache(maxsize=4)
def _get_batch_rescore_q6_g64_kernel():
    source = """
        uint tid = thread_position_in_threadgroup.x; // 0..127 (128 * 16 = 2048)
        uint lane = tid & 31u;
        uint warp = tid >> 5;
        uint cand = threadgroup_position_in_grid.x;
        uint row_m = threadgroup_position_in_grid.y;
        uint num_c = uint(top_ids_shape[1]);
        uint tok_id = top_ids[row_m * num_c + cand];
        const device uint32_t* w_row = wq + tok_id * 384u;
        const device half* s_row = sc + tok_id * 32u;
        const device half* b_row = bi + tok_id * 32u;
        const device half* x_row = x + row_m * 2048u;

        uint idx16 = tid;
        uint g = idx16 >> 2;
        uint sub = idx16 & 3u;
        const device uint32_t* wp = w_row + g * 12u + sub * 3u;
        uint32_t w0 = wp[0], w1 = wp[1], w2 = wp[2];
        float4 q0 = float4(w0 & 63u, (w0 >> 6u) & 63u, (w0 >> 12u) & 63u, (w0 >> 18u) & 63u);
        float4 q1 = float4((w0 >> 24u) & 63u, ((w0 >> 30u) | (w1 << 2u)) & 63u, (w1 >> 4u) & 63u, (w1 >> 10u) & 63u);
        float4 q2 = float4((w1 >> 16u) & 63u, (w1 >> 22u) & 63u, ((w1 >> 28u) | (w2 << 4u)) & 63u, (w2 >> 2u) & 63u);
        float4 q3 = float4((w2 >> 8u) & 63u, (w2 >> 14u) & 63u, (w2 >> 20u) & 63u, (w2 >> 26u) & 63u);
        const device half4* xp = (const device half4*)(x_row + idx16 * 16u);
        float4 x0 = float4(xp[0]), x1 = float4(xp[1]), x2 = float4(xp[2]), x3 = float4(xp[3]);
        float xs = (x0.x+x0.y+x0.z+x0.w)+(x1.x+x1.y+x1.z+x1.w)+(x2.x+x2.y+x2.z+x2.w)+(x3.x+x3.y+x3.z+x3.w);
        float acc = fma(float(s_row[g]), dot(q0,x0)+dot(q1,x1)+dot(q2,x2)+dot(q3,x3), float(b_row[g]) * xs);
        acc = simd_sum(acc);
        threadgroup float sw[4];
        if (lane == 0u) sw[warp] = acc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) scores[row_m * num_c + cand] = sw[0] + sw[1] + sw[2] + sw[3];
    """
    return mx.fast.metal_kernel(
        name="qwen4_batch_rescore_q6_g64_d2048",
        input_names=["x", "wq", "sc", "bi", "top_ids"],
        output_names=["scores"],
        source=source,
    )


@lru_cache(maxsize=4)
def _get_batch_argmax_128_kernel():
    source = """
        uint tid = thread_position_in_threadgroup.x; // 0..127
        uint lane = tid & 31u;
        uint warp = tid >> 5;
        uint row_m = threadgroup_position_in_grid.x;
        float v = scores[row_m * 128u + tid];
        uint idx = top_ids[row_m * 128u + tid];
        float wm = simd_max(v);
        uint wl = simd_min((v == wm) ? lane : 32u);
        threadgroup float sv[4];
        threadgroup uint si[4];
        if (lane == wl) { sv[warp] = v; si[warp] = idx; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float bv = sv[0]; uint bi = si[0];
            for (uint w = 1u; w < 4u; ++w) { if (sv[w] > bv) { bv = sv[w]; bi = si[w]; } }
            best_tok[row_m] = int(bi);
        }
    """
    return mx.fast.metal_kernel(
        name="qwen4_batch_argmax_128",
        input_names=["scores", "top_ids"],
        output_names=["best_tok"],
        source=source,
    )


def qwen4_coarse_top_rescore_q6_batch_metal(
    c_logits: mx.array,
    x_rows: mx.array,
    wq: mx.array,
    sc: mx.array,
    bi: mx.array,
) -> mx.array:
    """Batched `(M, V)` coarse 2-bit -> strided 64x2=128 exact 6-bit g64 rescore -> `(M,)` int32 argmax."""
    m_rows = int(c_logits.shape[0])
    if m_rows == 1:
        tok_s = qwen4_coarse_top_rescore_q6_metal(
            c_logits[0], x_rows[0], wq, sc, bi, top_k=64, return_prob=False
        )
        return tok_s.reshape(1)
    k1 = _get_batch_coarse_strided_top2_kernel(64, 2)
    (top_ids,) = k1(
        inputs=[c_logits],
        template=[("T", c_logits.dtype)],
        grid=(64 * 256, m_rows, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(m_rows, 128)],
        output_dtypes=[mx.uint32],
    )
    k2 = _get_batch_rescore_q6_g64_kernel()
    (scores,) = k2(
        inputs=[x_rows, wq, sc, bi, top_ids],
        grid=(128 * 128, m_rows, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(m_rows, 128)],
        output_dtypes=[mx.float32],
    )
    k3 = _get_batch_argmax_128_kernel()
    (best_tok,) = k3(
        inputs=[scores, top_ids],
        grid=(m_rows * 128, 1, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(m_rows,)],
        output_dtypes=[mx.int32],
    )
    return best_tok


# ---------------------------------------------------------------------------
# Fused Q6 g64 Shared Expert Gate+Up+SwiGLU+SigmoidGate (kills 40 swiglu launches!)
# ---------------------------------------------------------------------------

@lru_cache(maxsize=16)
def _get_shared_gu_swiglu_q6_kernel(m_rows: int, is_fp16: bool):
    """Fused 6-bit g64 `sh_gu_sgate(x)` (1025, 2048) + SwiGLU + sigmoid(s_gate).

    Reads `x` ONCE for both `gate[ch]` and `up[ch]` (branch-free hot loop on TG 0..127),
    and TG 128 warp 0 computes row 1024 (`sigmoid(s_gate[m])`) directly!
    """
    init_g = "\n".join(f"            float g_{m} = 0.0f, u_{m} = 0.0f;" for m in range(m_rows))
    init_s = "\n".join(f"            float s_{m} = 0.0f;" for m in range(m_rows))
    if is_fp16:
        body_gu = "\n".join(
            f"""            {{
                const device half4* xp = (const device half4*)(x + {m}u * 2048u + k_base);
                float4 x0 = float4(xp[0]), x1 = float4(xp[1]), x2 = float4(xp[2]), x3 = float4(xp[3]);
                float xs = (x0.x+x0.y+x0.z+x0.w)+(x1.x+x1.y+x1.z+x1.w)+(x2.x+x2.y+x2.z+x2.w)+(x3.x+x3.y+x3.z+x3.w);
                g_{m} = fma(sg, dot(qg0,x0)+dot(qg1,x1)+dot(qg2,x2)+dot(qg3,x3), fma(bg, xs, g_{m}));
                u_{m} = fma(su, dot(qu0,x0)+dot(qu1,x1)+dot(qu2,x2)+dot(qu3,x3), fma(bu, xs, u_{m}));
            }}"""
            for m in range(m_rows)
        )
        body_sg = "\n".join(
            f"""            {{
                const device half4* xp = (const device half4*)(x + {m}u * 2048u + k_base);
                float4 x0 = float4(xp[0]), x1 = float4(xp[1]), x2 = float4(xp[2]), x3 = float4(xp[3]);
                float xs = (x0.x+x0.y+x0.z+x0.w)+(x1.x+x1.y+x1.z+x1.w)+(x2.x+x2.y+x2.z+x2.w)+(x3.x+x3.y+x3.z+x3.w);
                s_{m} = fma(sg, dot(qg0,x0)+dot(qg1,x1)+dot(qg2,x2)+dot(qg3,x3), fma(bg, xs, s_{m}));
            }}"""
            for m in range(m_rows)
        )
    else:
        body_gu = "\n".join(
            f"""            {{
                const device T* xp = x + {m}u * 2048u + k_base;
                float4 x0 = float4(float(xp[0]),float(xp[1]),float(xp[2]),float(xp[3]));
                float4 x1 = float4(float(xp[4]),float(xp[5]),float(xp[6]),float(xp[7]));
                float4 x2 = float4(float(xp[8]),float(xp[9]),float(xp[10]),float(xp[11]));
                float4 x3 = float4(float(xp[12]),float(xp[13]),float(xp[14]),float(xp[15]));
                float xs = (x0.x+x0.y+x0.z+x0.w)+(x1.x+x1.y+x1.z+x1.w)+(x2.x+x2.y+x2.z+x2.w)+(x3.x+x3.y+x3.z+x3.w);
                g_{m} = fma(sg, dot(qg0,x0)+dot(qg1,x1)+dot(qg2,x2)+dot(qg3,x3), fma(bg, xs, g_{m}));
                u_{m} = fma(su, dot(qu0,x0)+dot(qu1,x1)+dot(qu2,x2)+dot(qu3,x3), fma(bu, xs, u_{m}));
            }}"""
            for m in range(m_rows)
        )
        body_sg = "\n".join(
            f"""            {{
                const device T* xp = x + {m}u * 2048u + k_base;
                float4 x0 = float4(float(xp[0]),float(xp[1]),float(xp[2]),float(xp[3]));
                float4 x1 = float4(float(xp[4]),float(xp[5]),float(xp[6]),float(xp[7]));
                float4 x2 = float4(float(xp[8]),float(xp[9]),float(xp[10]),float(xp[11]));
                float4 x3 = float4(float(xp[12]),float(xp[13]),float(xp[14]),float(xp[15]));
                float xs = (x0.x+x0.y+x0.z+x0.w)+(x1.x+x1.y+x1.z+x1.w)+(x2.x+x2.y+x2.z+x2.w)+(x3.x+x3.y+x3.z+x3.w);
                s_{m} = fma(sg, dot(qg0,x0)+dot(qg1,x1)+dot(qg2,x2)+dot(qg3,x3), fma(bg, xs, s_{m}));
            }}"""
            for m in range(m_rows)
        )
    out_gu = "\n".join(
        f"""        g_{m} = simd_sum(g_{m}); u_{m} = simd_sum(u_{m});
        if (lane == 0u) {{
            float gv = g_{m};
            sh_act[{m}u * 512u + ch] = T((gv / (1.0f + exp(-gv))) * u_{m});
        }}"""
        for m in range(m_rows)
    )
    out_sg = "\n".join(
        f"""        s_{m} = simd_sum(s_{m});
        if (lane == 0u) s_sig[{m}u] = T(1.0f / (1.0f + exp(-s_{m})));"""
        for m in range(m_rows)
    )
    source = f"""
        uint tid = thread_position_in_threadgroup.x; // 0..127 (4 warps)
        uint lane = tid & 31u;
        uint warp = tid >> 5;
        uint tg = threadgroup_position_in_grid.x;

        if (tg == 128u) {{
            if (warp > 0u) return;
            const device uint32_t* wgp = wq + 1024u * 384u;
{init_s}
            #pragma unroll
            for (uint step = 0u; step < 4u; ++step) {{
                uint idx16 = step * 32u + lane;
                uint g = idx16 >> 2;
                uint sub = idx16 & 3u;
                uint k_base = idx16 * 16u;
                const device uint32_t* pg = wgp + g * 12u + sub * 3u;
                uint32_t w0 = pg[0], w1 = pg[1], w2 = pg[2];
                float4 qg0 = float4(w0 & 63u, (w0 >> 6u) & 63u, (w0 >> 12u) & 63u, (w0 >> 18u) & 63u);
                float4 qg1 = float4((w0 >> 24u) & 63u, ((w0 >> 30u) | (w1 << 2u)) & 63u, (w1 >> 4u) & 63u, (w1 >> 10u) & 63u);
                float4 qg2 = float4((w1 >> 16u) & 63u, (w1 >> 22u) & 63u, ((w1 >> 28u) | (w2 << 4u)) & 63u, (w2 >> 2u) & 63u);
                float4 qg3 = float4((w2 >> 8u) & 63u, (w2 >> 14u) & 63u, (w2 >> 20u) & 63u, (w2 >> 26u) & 63u);
                float sg = float(sc[1024u * 32u + g]);
                float bg = float(bi[1024u * 32u + g]);
{body_sg}
            }}
{out_sg}
            return;
        }}

        uint ch = tg * 4u + warp;
        uint row_u = ch + 512u;
        const device uint32_t* wgp = wq + ch * 384u;
        const device uint32_t* wup = wq + row_u * 384u;
{init_g}
        #pragma unroll
        for (uint step = 0u; step < 4u; ++step) {{
            uint idx16 = step * 32u + lane;
            uint g = idx16 >> 2;
            uint sub = idx16 & 3u;
            uint k_base = idx16 * 16u;
            const device uint32_t* pg = wgp + g * 12u + sub * 3u;
            uint32_t w0 = pg[0], w1 = pg[1], w2 = pg[2];
            float4 qg0 = float4(w0 & 63u, (w0 >> 6u) & 63u, (w0 >> 12u) & 63u, (w0 >> 18u) & 63u);
            float4 qg1 = float4((w0 >> 24u) & 63u, ((w0 >> 30u) | (w1 << 2u)) & 63u, (w1 >> 4u) & 63u, (w1 >> 10u) & 63u);
            float4 qg2 = float4((w1 >> 16u) & 63u, (w1 >> 22u) & 63u, ((w1 >> 28u) | (w2 << 4u)) & 63u, (w2 >> 2u) & 63u);
            float4 qg3 = float4((w2 >> 8u) & 63u, (w2 >> 14u) & 63u, (w2 >> 20u) & 63u, (w2 >> 26u) & 63u);
            float sg = float(sc[ch * 32u + g]);
            float bg = float(bi[ch * 32u + g]);

            const device uint32_t* pu = wup + g * 12u + sub * 3u;
            uint32_t u0 = pu[0], u1 = pu[1], u2 = pu[2];
            float4 qu0 = float4(u0 & 63u, (u0 >> 6u) & 63u, (u0 >> 12u) & 63u, (u0 >> 18u) & 63u);
            float4 qu1 = float4((u0 >> 24u) & 63u, ((u0 >> 30u) | (u1 << 2u)) & 63u, (u1 >> 4u) & 63u, (u1 >> 10u) & 63u);
            float4 qu2 = float4((u1 >> 16u) & 63u, (u1 >> 22u) & 63u, ((u1 >> 28u) | (u2 << 4u)) & 63u, (u2 >> 2u) & 63u);
            float4 qu3 = float4((u2 >> 8u) & 63u, (u2 >> 14u) & 63u, (u2 >> 20u) & 63u, (u2 >> 26u) & 63u);
            float su = float(sc[row_u * 32u + g]);
            float bu = float(bi[row_u * 32u + g]);
{body_gu}
        }}
{out_gu}
    """
    return mx.fast.metal_kernel(
        name=f"qwen4_shared_gu_swiglu_q6_m{m_rows}_f{int(is_fp16)}",
        input_names=["x", "wq", "sc", "bi"],
        output_names=["sh_act", "s_sig"],
        source=source,
    )


def qwen4_shared_gu_swiglu_q6_metal(
    x: mx.array, wq: mx.array, sc: mx.array, bi: mx.array
) -> tuple[mx.array, mx.array]:
    """Single-dispatch Q6 g64 `sh_gu_sgate(x)` + SwiGLU + sigmoid(s_gate) -> `(sh_act[M,512], s_sig[M])`."""
    orig_lead = x.shape[:-1]
    rows = 1
    for d in orig_lead:
        rows *= d
    k = _get_shared_gu_swiglu_q6_kernel(rows, x.dtype == mx.float16)
    sh_act, s_sig = k(
        inputs=[x.reshape(rows, 2048), wq, sc, bi],
        template=[("T", x.dtype)],
        grid=(129 * 128, 1, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(rows, 512), (rows,)],
        output_dtypes=[x.dtype, x.dtype],
    )
    return sh_act, s_sig


@lru_cache(maxsize=16)
def _get_shared_gu_and_router_q6_kernel(m_rows: int):
    """Fused Q6 g64 `sh_gu_sgate + SwiGLU + sigmoid(s_gate)` AND FP16 router GEMV `(256, 2048)`."""
    init_g = "\n".join(f"            float g_{m} = 0.0f, u_{m} = 0.0f;" for m in range(m_rows))
    init_s = "\n".join(f"            float s_{m} = 0.0f;" for m in range(m_rows))
    init_r = "\n".join(f"            float r_{m} = 0.0f;" for m in range(m_rows))
    body_gu = "\n".join(
        f"""            {{
                const device half4* xp = (const device half4*)(x + {m}u * 2048u + k_base);
                float4 x0 = float4(xp[0]), x1 = float4(xp[1]), x2 = float4(xp[2]), x3 = float4(xp[3]);
                float xs = (x0.x+x0.y+x0.z+x0.w)+(x1.x+x1.y+x1.z+x1.w)+(x2.x+x2.y+x2.z+x2.w)+(x3.x+x3.y+x3.z+x3.w);
                g_{m} = fma(sg, dot(qg0,x0)+dot(qg1,x1)+dot(qg2,x2)+dot(qg3,x3), fma(bg, xs, g_{m}));
                u_{m} = fma(su, dot(qu0,x0)+dot(qu1,x1)+dot(qu2,x2)+dot(qu3,x3), fma(bu, xs, u_{m}));
            }}"""
        for m in range(m_rows)
    )
    body_sg = "\n".join(
        f"""            {{
                const device half4* xp = (const device half4*)(x + {m}u * 2048u + k_base);
                float4 x0 = float4(xp[0]), x1 = float4(xp[1]), x2 = float4(xp[2]), x3 = float4(xp[3]);
                float xs = (x0.x+x0.y+x0.z+x0.w)+(x1.x+x1.y+x1.z+x1.w)+(x2.x+x2.y+x2.z+x2.w)+(x3.x+x3.y+x3.z+x3.w);
                s_{m} = fma(sg, dot(qg0,x0)+dot(qg1,x1)+dot(qg2,x2)+dot(qg3,x3), fma(bg, xs, s_{m}));
            }}"""
        for m in range(m_rows)
    )
    body_r = "\n".join(
        f"""            {{
                const device half4* xp = (const device half4*)(x + {m}u * 2048u + k_base);
                r_{m} += dot(w0, float4(xp[0])) + dot(w1, float4(xp[1])) + dot(w2, float4(xp[2])) + dot(w3, float4(xp[3]));
            }}"""
        for m in range(m_rows)
    )
    out_gu = "\n".join(
        f"""        g_{m} = simd_sum(g_{m}); u_{m} = simd_sum(u_{m});
        if (lane == 0u) {{
            float gv = g_{m};
            sh_act[{m}u * 512u + ch] = half((gv / (1.0f + exp(-gv))) * u_{m});
        }}"""
        for m in range(m_rows)
    )
    out_sg = "\n".join(
        f"""        s_{m} = simd_sum(s_{m});
        if (lane == 0u) s_sig[{m}u] = half(1.0f / (1.0f + exp(-s_{m})));"""
        for m in range(m_rows)
    )
    out_r = "\n".join(
        f"""        r_{m} = simd_sum(r_{m});
        if (lane == 0u) r_logits[{m}u * 256u + e] = half(r_{m});"""
        for m in range(m_rows)
    )
    source = f"""
        uint tid = thread_position_in_threadgroup.x; // 0..127 (4 warps)
        uint lane = tid & 31u;
        uint warp = tid >> 5;
        uint tg = threadgroup_position_in_grid.x;

        if (tg >= 128u && tg < 192u) {{
            uint e = (tg - 128u) * 4u + warp;
            const device half4* wr = (const device half4*)(rw + e * 2048u);
{init_r}
            #pragma unroll
            for (uint step = 0u; step < 4u; ++step) {{
                uint idx16 = step * 32u + lane;
                uint k_base = idx16 * 16u;
                const device half4* wp = wr + idx16 * 4u;
                float4 w0 = float4(wp[0]), w1 = float4(wp[1]), w2 = float4(wp[2]), w3 = float4(wp[3]);
{body_r}
            }}
{out_r}
            return;
        }}
        if (tg == 192u) {{
            if (warp > 0u) return;
            const device uint32_t* wgp = wq + 1024u * 384u;
{init_s}
            #pragma unroll
            for (uint step = 0u; step < 4u; ++step) {{
                uint idx16 = step * 32u + lane;
                uint g = idx16 >> 2;
                uint sub = idx16 & 3u;
                uint k_base = idx16 * 16u;
                const device uint32_t* pg = wgp + g * 12u + sub * 3u;
                uint32_t w0 = pg[0], w1 = pg[1], w2 = pg[2];
                float4 qg0 = float4(w0 & 63u, (w0 >> 6u) & 63u, (w0 >> 12u) & 63u, (w0 >> 18u) & 63u);
                float4 qg1 = float4((w0 >> 24u) & 63u, ((w0 >> 30u) | (w1 << 2u)) & 63u, (w1 >> 4u) & 63u, (w1 >> 10u) & 63u);
                float4 qg2 = float4((w1 >> 16u) & 63u, (w1 >> 22u) & 63u, ((w1 >> 28u) | (w2 << 4u)) & 63u, (w2 >> 2u) & 63u);
                float4 qg3 = float4((w2 >> 8u) & 63u, (w2 >> 14u) & 63u, (w2 >> 20u) & 63u, (w2 >> 26u) & 63u);
                float sg = float(sc[1024u * 32u + g]);
                float bg = float(bi[1024u * 32u + g]);
{body_sg}
            }}
{out_sg}
            return;
        }}

        uint ch = tg * 4u + warp;
        uint row_u = ch + 512u;
        const device uint32_t* wgp = wq + ch * 384u;
        const device uint32_t* wup = wq + row_u * 384u;
{init_g}
        #pragma unroll
        for (uint step = 0u; step < 4u; ++step) {{
            uint idx16 = step * 32u + lane;
            uint g = idx16 >> 2;
            uint sub = idx16 & 3u;
            uint k_base = idx16 * 16u;
            const device uint32_t* pg = wgp + g * 12u + sub * 3u;
            uint32_t w0 = pg[0], w1 = pg[1], w2 = pg[2];
            float4 qg0 = float4(w0 & 63u, (w0 >> 6u) & 63u, (w0 >> 12u) & 63u, (w0 >> 18u) & 63u);
            float4 qg1 = float4((w0 >> 24u) & 63u, ((w0 >> 30u) | (w1 << 2u)) & 63u, (w1 >> 4u) & 63u, (w1 >> 10u) & 63u);
            float4 qg2 = float4((w1 >> 16u) & 63u, (w1 >> 22u) & 63u, ((w1 >> 28u) | (w2 << 4u)) & 63u, (w2 >> 2u) & 63u);
            float4 qg3 = float4((w2 >> 8u) & 63u, (w2 >> 14u) & 63u, (w2 >> 20u) & 63u, (w2 >> 26u) & 63u);
            float sg = float(sc[ch * 32u + g]);
            float bg = float(bi[ch * 32u + g]);

            const device uint32_t* pu = wup + g * 12u + sub * 3u;
            uint32_t u0 = pu[0], u1 = pu[1], u2 = pu[2];
            float4 qu0 = float4(u0 & 63u, (u0 >> 6u) & 63u, (u0 >> 12u) & 63u, (u0 >> 18u) & 63u);
            float4 qu1 = float4((u0 >> 24u) & 63u, ((u0 >> 30u) | (u1 << 2u)) & 63u, (u1 >> 4u) & 63u, (u1 >> 10u) & 63u);
            float4 qu2 = float4((u1 >> 16u) & 63u, (u1 >> 22u) & 63u, ((u1 >> 28u) | (u2 << 4u)) & 63u, (u2 >> 2u) & 63u);
            float4 qu3 = float4((u2 >> 8u) & 63u, (u2 >> 14u) & 63u, (u2 >> 20u) & 63u, (u2 >> 26u) & 63u);
            float su = float(sc[row_u * 32u + g]);
            float bu = float(bi[row_u * 32u + g]);
{body_gu}
        }}
{out_gu}
    """
    return mx.fast.metal_kernel(
        name=f"qwen4_shared_gu_and_router_q6_m{m_rows}",
        input_names=["x", "wq", "sc", "bi", "rw"],
        output_names=["sh_act", "s_sig", "r_logits"],
        source=source,
    )


def qwen4_shared_gu_and_router_q6_metal(
    x: mx.array, wq: mx.array, sc: mx.array, bi: mx.array, rw: mx.array
) -> tuple[mx.array, mx.array, mx.array]:
    """Single-dispatch Q6 shared gate+up+SwiGLU+sigmoid AND FP16 router GEMV (kills 40 launches)."""
    orig_lead = x.shape[:-1]
    rows = 1
    for d in orig_lead:
        rows *= d
    k = _get_shared_gu_and_router_q6_kernel(rows)
    sh_act, s_sig, r_logits = k(
        inputs=[x.reshape(rows, 2048), wq, sc, bi, rw],
        grid=(193 * 128, 1, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(rows, 512), (rows,), (rows, 256)],
        output_dtypes=[mx.float16, mx.float16, mx.float16],
    )
    return sh_act, s_sig, r_logits.reshape(*orig_lead, 256)


# ---------------------------------------------------------------------------
# Fused QSA Q/K (1+w) RMSNorm + Partial RoPE(64) + V & Gate Extract
# ---------------------------------------------------------------------------

@lru_cache(maxsize=8)
def _get_qsa_prep_rope_kernel(head_dim: int, rotary_dim: int, rope_theta: float, eps: float):
    """Single-dispatch QSA prep: Q/K (1+w) RMSNorm + partial RoPE(64) + V/gate layout transpose."""
    assert head_dim == 256 and rotary_dim == 64
    source = f"""
        constexpr uint RD = {rotary_dim}u;
        constexpr float EPS = {eps}f;

        uint tid = thread_position_in_threadgroup.x; // 0..63 (2 warps)
        uint lane = tid & 31u;
        uint warp = tid >> 5;
        uint tg = threadgroup_position_in_grid.x;
        uint rows = uint(qkv_shape[0]);
        uint stride_qkv = uint(qkv_shape[1]);
        uint r = tg / 20u;
        uint h = tg - r * 20u;
        uint pos = uint(offset[0]) + r;

        if (h >= 18u) {{
            uint vh = h - 18u;
            uint src_b = r * stride_qkv + 8192u + 512u + vh * 256u;
            uint dst_b = (vh * rows + r) * 256u;
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) {{
                uint d = tid + i * 64u;
                v_out[dst_b + d] = qkv[src_b + d];
            }}
            return;
        }}

        bool is_q = (h < 16u);
        uint src_b = is_q ? (r * stride_qkv + h * 512u) : (r * stride_qkv + 8192u + (h - 16u) * 256u);
        const device T* nw = is_q ? q_w : k_w;

        float v0 = float(qkv[src_b + tid]);
        float v1 = float(qkv[src_b + tid + 64u]);
        float v2 = float(qkv[src_b + tid + 128u]);
        float v3 = float(qkv[src_b + tid + 192u]);
        float ss = v0*v0 + v1*v1 + v2*v2 + v3*v3;
        ss = simd_sum(ss);
        threadgroup float s_w[2];
        if (lane == 0u) s_w[warp] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv_r = rsqrt((s_w[0] + s_w[1]) * (1.0f / 256.0f) + EPS);

        float n0 = v0 * inv_r * (1.0f + float(nw[tid]));
        float n1 = v1 * inv_r * (1.0f + float(nw[tid + 64u]));
        float n2 = v2 * inv_r * (1.0f + float(nw[tid + 128u]));
        float n3 = v3 * inv_r * (1.0f + float(nw[tid + 192u]));

        threadgroup float s_r[64];
        s_r[tid] = n0;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint r_pair = tid & 31u;
        float theta = float(pos) * pow({rope_theta}f, -float(2u * r_pair) / float(RD));
        float c_t = cos(theta), s_t = sin(theta);
        float a_r = s_r[r_pair], b_r = s_r[r_pair + 32u];
        float rot0 = (tid < 32u) ? (a_r * c_t - b_r * s_t) : (b_r * c_t + a_r * s_t);

        if (is_q) {{
            uint dst_b = (h * rows + r) * 256u;
            q_out[dst_b + tid] = T(rot0);
            q_out[dst_b + tid + 64u] = T(n1);
            q_out[dst_b + tid + 128u] = T(n2);
            q_out[dst_b + tid + 192u] = T(n3);
            uint g_src = src_b + 256u;
            uint g_dst = r * 4096u + h * 256u;
            gate_out[g_dst + tid] = qkv[g_src + tid];
            gate_out[g_dst + tid + 64u] = qkv[g_src + tid + 64u];
            gate_out[g_dst + tid + 128u] = qkv[g_src + tid + 128u];
            gate_out[g_dst + tid + 192u] = qkv[g_src + tid + 192u];
        }} else {{
            uint kh = h - 16u;
            uint dst_b = (kh * rows + r) * 256u;
            k_out[dst_b + tid] = T(rot0);
            k_out[dst_b + tid + 64u] = T(n1);
            k_out[dst_b + tid + 128u] = T(n2);
            k_out[dst_b + tid + 192u] = T(n3);
        }}
    """
    return mx.fast.metal_kernel(
        name=f"qwen4_qsa_prep_rope_hd{head_dim}_rd{rotary_dim}_{int(rope_theta)}",
        input_names=["qkv", "q_w", "k_w", "offset"],
        output_names=["q_out", "k_out", "v_out", "gate_out"],
        source=source,
    )


def qwen4_qsa_prep_rope_metal(
    qkv: mx.array,
    q_w: mx.array,
    k_w: mx.array,
    *,
    offset: int,
    head_dim: int = 256,
    rotary_dim: int = 64,
    rope_theta: float = 10000000.0,
    eps: float = 1e-6,
) -> tuple[mx.array, mx.array, mx.array, mx.array]:
    """Fused QSA Q/K (1+w) RMSNorm + partial RoPE(64) + V/gate extract for `b=1, 16Q/2KV/256D`."""
    b, s, d_qkv = qkv.shape
    assert b == 1
    dtype = qkv.dtype
    qw = q_w if q_w.dtype == dtype else q_w.astype(dtype)
    kw = k_w if k_w.dtype == dtype else k_w.astype(dtype)
    k = _get_qsa_prep_rope_kernel(head_dim, rotary_dim, rope_theta, eps)
    q_out, k_out, v_out, gate_out = k(
        inputs=[qkv.reshape(s, d_qkv), qw, kw, mx.array([offset], dtype=mx.int32)],
        template=[("T", dtype)],
        grid=(s * 20 * 64, 1, 1),
        threadgroup=(64, 1, 1),
        output_shapes=[(1, 16, s, 256), (1, 2, s, 256), (1, 2, s, 256), (1, s, 4096)],
        output_dtypes=[dtype, dtype, dtype, dtype],
    )
    return q_out, k_out, v_out, gate_out
