"""Fused Metal kernels for GLM-5.3-Flash (`glm5_next`) acceleration on Apple Silicon.

Implements:
  1. `mhc_sinkhorn_metal`: Fuses sigmoid/softmax + all 20 Sinkhorn-Knopp iterations
     for a 4x4 (or general hc_mult <= 8) matrix in a single Metal dispatch (eliminating
     ~6,800 tiny kernel launches per token across 90 mHC sites!).
  2. `mhc_collapse_metal`: Fuses weighted stream collapse (B, S, H, D) -> (B, S, D) fp16.
  3. `mhc_apply_metal`: Fuses doubly-stochastic stream mixing + gated block output add
     in a single read/write pass over the residual streams.
  4. `kda_fused_metal`: Single-pass register-resident Metal kernel for Kimi Delta
     Attention (KDA) handling BOTH single-token decode (S=1) and multi-token prefill
     (S>1) with only ONE DRAM read and ONE DRAM write of the (B, H, D, D) recurrent state!
"""

from __future__ import annotations

from functools import lru_cache
import mlx.core as mx


_GLM5_METAL_HEADER = r"""
#include <metal_stdlib>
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
# 1. Fused mHC Sinkhorn-Knopp kernel (all 20 iterations in registers!)
# ---------------------------------------------------------------------------

@lru_cache(maxsize=8)
def _get_mhc_sinkhorn_kernel(hc_mult: int, sinkhorn_iters: int):
    source = f"""
        constexpr int HC = {hc_mult};
        constexpr int ITERS = {sinkhorn_iters};

        uint row = thread_position_in_grid.x;
        uint rows = uint(proj_shape[0]);
        if (row >= rows) return;

        float pre_s = float(scale[0]);
        float post_s = float(scale[1]);
        float comb_s = float(scale[2]);
        float eps = float(eps_arr[0]);

        uint p_base = row * uint(2 * HC + HC * HC);

        // Pre and post gates
        for (int i = 0; i < HC; ++i) {{
            float pv = float(proj[p_base + i]) * pre_s + float(base[i]);
            pre_out[row * HC + i] = (1.0f / (1.0f + exp(-pv))) + eps;

            float qv = float(proj[p_base + HC + i]) * post_s + float(base[HC + i]);
            post_out[row * HC + i] = 2.0f / (1.0f + exp(-qv));
        }}

        // Comb matrix: row-wise softmax + eps, then Sinkhorn-Knopp in registers
        float c[HC * HC];
        for (int r = 0; r < HC; ++r) {{
            float mx_val = -1e30f;
            for (int col = 0; col < HC; ++col) {{
                int idx = r * HC + col;
                float v = float(proj[p_base + 2 * HC + idx]) * comb_s + float(base[2 * HC + idx]);
                c[idx] = v;
                mx_val = max(mx_val, v);
            }}
            float sum_e = 0.0f;
            for (int col = 0; col < HC; ++col) {{
                int idx = r * HC + col;
                c[idx] = exp(c[idx] - mx_val);
                sum_e += c[idx];
            }}
            float inv_e = 1.0f / sum_e;
            for (int col = 0; col < HC; ++col) {{
                int idx = r * HC + col;
                c[idx] = c[idx] * inv_e + eps;
            }}
        }}

        // First column normalization
        for (int col = 0; col < HC; ++col) {{
            float cs = eps;
            for (int r = 0; r < HC; ++r) cs += c[r * HC + col];
            float inv_cs = 1.0f / cs;
            for (int r = 0; r < HC; ++r) c[r * HC + col] *= inv_cs;
        }}

        // Remaining (ITERS - 1) row + col normalizations
        for (int it = 0; it < ITERS - 1; ++it) {{
            for (int r = 0; r < HC; ++r) {{
                float rs = eps;
                for (int col = 0; col < HC; ++col) rs += c[r * HC + col];
                float inv_rs = 1.0f / rs;
                for (int col = 0; col < HC; ++col) c[r * HC + col] *= inv_rs;
            }}
            for (int col = 0; col < HC; ++col) {{
                float cs = eps;
                for (int r = 0; r < HC; ++r) cs += c[r * HC + col];
                float inv_cs = 1.0f / cs;
                for (int r = 0; r < HC; ++r) c[r * HC + col] *= inv_cs;
            }}
        }}

        uint c_base = row * uint(HC * HC);
        for (int idx = 0; idx < HC * HC; ++idx) {{
            comb_out[c_base + idx] = c[idx];
        }}
    """
    return mx.fast.metal_kernel(
        name=f"glm5_mhc_sinkhorn_h{hc_mult}_i{sinkhorn_iters}",
        input_names=["proj", "base", "scale", "eps_arr"],
        output_names=["pre_out", "post_out", "comb_out"],
        header=_GLM5_METAL_HEADER,
        source=source,
    )


def mhc_sinkhorn_metal(
    proj: mx.array,
    base: mx.array,
    scale: mx.array,
    *,
    hc_mult: int,
    sinkhorn_iters: int,
    hc_eps: float,
) -> tuple[mx.array, mx.array, mx.array]:
    """Compute (pre, post, comb) for all rows in a single fused Metal kernel."""
    orig_lead = proj.shape[:-1]
    proj2d = mx.contiguous(proj.reshape(-1, proj.shape[-1]).astype(mx.float32))
    rows = proj2d.shape[0]
    eps_arr = mx.array([hc_eps], dtype=mx.float32)

    kernel = _get_mhc_sinkhorn_kernel(hc_mult, sinkhorn_iters)
    tg = min(32, max(1, rows))
    grid_x = ((rows + tg - 1) // tg) * tg
    pre, post, comb = kernel(
        inputs=[proj2d, mx.contiguous(base.astype(mx.float32)), mx.contiguous(scale.astype(mx.float32)), eps_arr],
        grid=(grid_x, 1, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[(rows, hc_mult), (rows, hc_mult), (rows, hc_mult, hc_mult)],
        output_dtypes=[mx.float32, mx.float32, mx.float32],
    )
    return (
        pre.reshape(*orig_lead, hc_mult),
        post.reshape(*orig_lead, hc_mult),
        comb.reshape(*orig_lead, hc_mult, hc_mult),
    )


# ---------------------------------------------------------------------------
# 1b. Multi-core mHC Compute:
#     Kernel 1: OUT_P (24) threadgroups compute RMSNorm + GEMV across 24 GPU cores!
#     Kernel 2: ceil(D/256) (16) threadgroups fuse Sinkhorn-Knopp + stream collapse!
# ---------------------------------------------------------------------------

@lru_cache(maxsize=16)
def _get_mhc_proj_multicore_kernel(hc_mult: int, rms_norm_eps: float):
    out_p = 2 * hc_mult + hc_mult * hc_mult
    source = f"""
        constexpr uint OUT_P = {out_p}u;
        constexpr float RMS_EPS = {rms_norm_eps}f;

        uint tid = thread_position_in_threadgroup.x;   // 0..255
        uint lane = tid & 31u;
        uint warp = tid >> 5;                          // 0..7
        uint o = threadgroup_position_in_grid.x;       // 0..OUT_P-1
        uint row = threadgroup_position_in_grid.y;

        uint flat_dim = uint(streams_shape[1]);
        uint s_base = row * flat_dim;
        const device half* fn_row = (const device half*)(fn) + o * flat_dim;

        float acc = 0.0f;
        float sq = 0.0f;
        bool calc_rms = (o == 0u);
        for (uint i = tid * 4u; i < flat_dim; i += 1024u) {{
            float4 sv = *(const device float4*)(streams + s_base + i);
            half4 fv = *(const device half4*)(fn_row + i);
            acc = fma(sv.x, float(fv.x), acc);
            acc = fma(sv.y, float(fv.y), acc);
            acc = fma(sv.z, float(fv.z), acc);
            acc = fma(sv.w, float(fv.w), acc);
            if (calc_rms) {{
                sq = fma(sv.x, sv.x, sq);
                sq = fma(sv.y, sv.y, sq);
                sq = fma(sv.z, sv.z, sq);
                sq = fma(sv.w, sv.w, sq);
            }}
        }}

        threadgroup float sw[8];
        threadgroup float sw_sq[8];
        acc = simd_sum(acc);
        if (calc_rms) sq = simd_sum(sq);
        if (lane == 0u) {{
            sw[warp] = acc;
            if (calc_rms) sw_sq[warp] = sq;
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {{
            float tot = sw[0] + sw[1] + sw[2] + sw[3] + sw[4] + sw[5] + sw[6] + sw[7];
            proj_raw[row * OUT_P + o] = tot;
            if (calc_rms) {{
                float tsq = sw_sq[0] + sw_sq[1] + sw_sq[2] + sw_sq[3]
                          + sw_sq[4] + sw_sq[5] + sw_sq[6] + sw_sq[7];
                inv_rms_out[row] = rsqrt(tsq / float(flat_dim) + RMS_EPS);
            }}
        }}
    """
    return (
        mx.fast.metal_kernel(
            name=f"glm5_mhc_proj_mc_h{hc_mult}",
            input_names=["streams", "fn"],
            output_names=["proj_raw", "inv_rms_out"],
            header=_GLM5_METAL_HEADER,
            source=source,
        ),
        out_p,
    )


@lru_cache(maxsize=16)
def _get_mhc_sinkhorn_collapse_kernel(hc_mult: int, sinkhorn_iters: int, hc_eps: float):
    out_p = 2 * hc_mult + hc_mult * hc_mult
    source = f"""
        constexpr int HC = {hc_mult};
        constexpr uint OUT_P = {out_p}u;
        constexpr int ITERS = {sinkhorn_iters};
        constexpr float HC_EPS = {hc_eps}f;

        uint tid = thread_position_in_threadgroup.x;   // 0..255
        uint d_blk = threadgroup_position_in_grid.x;
        uint row = threadgroup_position_in_grid.y;
        uint dim = uint(streams_shape[2]);

        threadgroup float s_pre[HC];

        if (tid == 0u) {{
            float ir = float(inv_rms[row]);
            float pre_s = float(scale[0]);
            float post_s = float(scale[1]);
            float comb_s = float(scale[2]);
            uint pb = row * OUT_P;

            for (int i = 0; i < HC; ++i) {{
                float pv = float(proj_raw[pb + i]) * ir * pre_s + float(base[i]);
                s_pre[i] = (1.0f / (1.0f + exp(-pv))) + HC_EPS;
                if (d_blk == 0u) {{
                    float qv = float(proj_raw[pb + HC + i]) * ir * post_s + float(base[HC + i]);
                    post_out[row * HC + i] = 2.0f / (1.0f + exp(-qv));
                }}
            }}

            if (d_blk == 0u) {{
                float c[HC * HC];
                for (int r = 0; r < HC; ++r) {{
                    float mx_val = -1e30f;
                    for (int col = 0; col < HC; ++col) {{
                        int idx = r * HC + col;
                        float v = float(proj_raw[pb + 2 * HC + idx]) * ir * comb_s + float(base[2 * HC + idx]);
                        c[idx] = v;
                        mx_val = max(mx_val, v);
                    }}
                    float sum_e = 0.0f;
                    for (int col = 0; col < HC; ++col) {{
                        int idx = r * HC + col;
                        c[idx] = exp(c[idx] - mx_val);
                        sum_e += c[idx];
                    }}
                    float inv_e = 1.0f / sum_e;
                    for (int col = 0; col < HC; ++col) {{
                        int idx = r * HC + col;
                        c[idx] = c[idx] * inv_e + HC_EPS;
                    }}
                }}

                for (int col = 0; col < HC; ++col) {{
                    float cs = HC_EPS;
                    for (int r = 0; r < HC; ++r) cs += c[r * HC + col];
                    float inv_cs = 1.0f / cs;
                    for (int r = 0; r < HC; ++r) c[r * HC + col] *= inv_cs;
                }}
                for (int it = 0; it < ITERS - 1; ++it) {{
                    for (int r = 0; r < HC; ++r) {{
                        float rs = HC_EPS;
                        for (int col = 0; col < HC; ++col) rs += c[r * HC + col];
                        float inv_rs = 1.0f / rs;
                        for (int col = 0; col < HC; ++col) c[r * HC + col] *= inv_rs;
                    }}
                    for (int col = 0; col < HC; ++col) {{
                        float cs = HC_EPS;
                        for (int r = 0; r < HC; ++r) cs += c[r * HC + col];
                        float inv_cs = 1.0f / cs;
                        for (int r = 0; r < HC; ++r) c[r * HC + col] *= inv_cs;
                    }}
                }}

                uint c_base = row * uint(HC * HC);
                for (int idx = 0; idx < HC * HC; ++idx) {{
                    comb_out[c_base + idx] = c[idx];
                }}
            }}
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint d = d_blk * 256u + tid;
        if (d < dim) {{
            uint s_base = row * uint(HC) * dim + d;
            float acc = s_pre[0] * float(streams[s_base]);
            for (int h = 1; h < HC; ++h) {{
                acc = fma(s_pre[h], float(streams[s_base + uint(h) * dim]), acc);
            }}
            collapsed_out[row * dim + d] = half(acc);
        }}
    """
    return mx.fast.metal_kernel(
        name=f"glm5_mhc_sc_mc_h{hc_mult}_i{sinkhorn_iters}",
        input_names=["streams", "proj_raw", "inv_rms", "base", "scale"],
        output_names=["post_out", "comb_out", "collapsed_out"],
        header=_GLM5_METAL_HEADER,
        source=source,
    )


def mhc_fused_compute_metal(
    streams: mx.array,
    fn: mx.array,
    base: mx.array,
    scale: mx.array,
    *,
    hc_mult: int,
    sinkhorn_iters: int,
    hc_eps: float,
    rms_norm_eps: float,
) -> tuple[mx.array, mx.array, mx.array]:
    """Multi-core RMSNorm + GEMV + Sinkhorn + Collapse for mHC."""
    b, s, hc, d = streams.shape
    rows = b * s
    if d % 4 != 0 or fn.dtype != mx.float16:
        flat = streams.reshape(b, s, -1)
        flat_norm = mx.fast.rms_norm(flat, None, rms_norm_eps).astype(fn.dtype)
        proj = flat_norm @ fn.T
        pre, post, comb = mhc_sinkhorn_metal(
            proj, base, scale, hc_mult=hc_mult, sinkhorn_iters=sinkhorn_iters, hc_eps=hc_eps
        )
        return post, comb, mhc_collapse_metal(streams, pre, out_dtype=mx.float16)

    s2d = mx.contiguous(streams.reshape(rows, hc * d).astype(mx.float32))
    proj_kernel, out_p = _get_mhc_proj_multicore_kernel(hc_mult, rms_norm_eps)
    proj_raw, inv_rms = proj_kernel(
        inputs=[s2d, mx.contiguous(fn)],
        grid=(out_p * 256, rows, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(rows, out_p), (rows,)],
        output_dtypes=[mx.float32, mx.float32],
    )

    sc_kernel = _get_mhc_sinkhorn_collapse_kernel(hc_mult, sinkhorn_iters, hc_eps)
    d_blocks = (d + 255) // 256
    post, comb, collapsed = sc_kernel(
        inputs=[
            s2d.reshape(rows, hc, d),
            proj_raw,
            inv_rms,
            mx.contiguous(base.astype(mx.float32)),
            mx.contiguous(scale.astype(mx.float32)),
        ],
        grid=(d_blocks * 256, rows, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(rows, hc), (rows, hc, hc), (rows, d)],
        output_dtypes=[mx.float32, mx.float32, mx.float16],
    )
    return (
        post.reshape(b, s, hc),
        comb.reshape(b, s, hc, hc),
        collapsed.reshape(b, s, d),
    )


# ---------------------------------------------------------------------------
# 1c. Ultra-Fused mHC Pipeline (cuts 4 sequential dispatches -> 2!):
#     - `mhc_apply_and_proj_metal`: fuses previous `mhc_apply` + next `mhc_proj`
#     - `mhc_sinkhorn_collapse_rmsnorm_metal`: 16-lane parallel SIMD Sinkhorn +
#       stream collapse + RMSNorm in a single 256-thread threadgroup!
# ---------------------------------------------------------------------------

@lru_cache(maxsize=16)
def _get_mhc_apply_and_proj_kernel(hc_mult: int, rms_norm_eps: float):
    out_p = 2 * hc_mult + hc_mult * hc_mult
    source = f"""
        constexpr uint HC = {hc_mult}u;
        constexpr uint OUT_P = {out_p}u;
        constexpr float RMS_EPS = {rms_norm_eps}f;

        uint tid = thread_position_in_threadgroup.x;   // 0..255
        uint lane = tid & 31u;
        uint warp = tid >> 5;
        uint o = threadgroup_position_in_grid.x;       // 0..OUT_P-1
        uint row = threadgroup_position_in_grid.y;

        uint dim = uint(block_out_shape[1]);
        uint flat_dim = HC * dim;
        uint r_base = row * flat_dim;
        uint b_base = row * dim;
        uint p_base = row * HC;
        uint c_base = row * (HC * HC);
        const device half* fn_row = (const device half*)(next_fn) + o * flat_dim;

        float p[HC];
        for (uint ci = 0u; ci < HC; ++ci) p[ci] = float(post[p_base + ci]);

        float ct[HC * HC];
        // Pre-transpose comb[i, j] -> ct[j * HC + i] so ns[j] = sum_i ct[j*HC+i] * r[i] + p[j]*bo
        for (uint j = 0u; j < HC; ++j) {{
            for (uint i = 0u; i < HC; ++i) {{
                ct[j * HC + i] = float(comb[c_base + i * HC + j]);
            }}
        }}

        bool is_writer = (o == 0u);
        float acc = 0.0f;
        float sq = 0.0f;

        for (uint d = tid * 4u; d < dim; d += 1024u) {{
            float4 bo = float4(
                float(block_out[b_base + d + 0u]), float(block_out[b_base + d + 1u]),
                float(block_out[b_base + d + 2u]), float(block_out[b_base + d + 3u])
            );
            float4 s[HC];
            for (uint i = 0u; i < HC; ++i) {{
                s[i] = *(const device float4*)(residual + r_base + i * dim + d);
            }}

            for (uint j = 0u; j < HC; ++j) {{
                float4 ns = float4(p[j]) * bo;
                for (uint i = 0u; i < HC; ++i) {{
                    ns = fma(float4(ct[j * HC + i]), s[i], ns);
                }}
                uint off = j * dim + d;
                if (is_writer) {{
                    *(device float4*)(new_streams + r_base + off) = ns;
                    sq = fma(ns.x, ns.x, sq);
                    sq = fma(ns.y, ns.y, sq);
                    sq = fma(ns.z, ns.z, sq);
                    sq = fma(ns.w, ns.w, sq);
                }}
                half4 fv = *(const device half4*)(fn_row + off);
                acc = fma(ns.x, float(fv.x), acc);
                acc = fma(ns.y, float(fv.y), acc);
                acc = fma(ns.z, float(fv.z), acc);
                acc = fma(ns.w, float(fv.w), acc);
            }}
        }}

        threadgroup float sw[8];
        threadgroup float sw_sq[8];
        acc = simd_sum(acc);
        if (is_writer) sq = simd_sum(sq);
        if (lane == 0u) {{
            sw[warp] = acc;
            if (is_writer) sw_sq[warp] = sq;
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {{
            proj_raw[row * OUT_P + o] = sw[0] + sw[1] + sw[2] + sw[3] + sw[4] + sw[5] + sw[6] + sw[7];
            if (is_writer) {{
                float tsq = sw_sq[0] + sw_sq[1] + sw_sq[2] + sw_sq[3]
                          + sw_sq[4] + sw_sq[5] + sw_sq[6] + sw_sq[7];
                inv_rms_out[row] = rsqrt(tsq / float(flat_dim) + RMS_EPS);
            }}
        }}
    """
    return (
        mx.fast.metal_kernel(
            name=f"glm5_mhc_apply_proj_h{hc_mult}",
            input_names=["residual", "block_out", "post", "comb", "next_fn"],
            output_names=["new_streams", "proj_raw", "inv_rms_out"],
            header=_GLM5_METAL_HEADER,
            source=source,
        ),
        out_p,
    )


@lru_cache(maxsize=32)
def _get_mhc_sinkhorn_collapse_rmsnorm_kernel(
    hc_mult: int,
    sinkhorn_iters: int,
    hc_eps: float,
    rms_norm_eps: float,
    has_prehad: bool = False,
):
    out_p = 2 * hc_mult + hc_mult * hc_mult
    if hc_mult == 4:
        sinkhorn_block = f"""
        // Warp 0 runs 16-lane parallel SIMD Sinkhorn-Knopp for 4x4 comb!
        if (warp == 0u) {{
            float ir = float(inv_rms[row]);
            uint pb = row * OUT_P;
            if (lane < 4u) {{
                float pv = float(proj_raw[pb + lane]) * ir * float(scale[0]) + float(base[lane]);
                s_pre[lane] = (1.0f / (1.0f + exp(-pv))) + HC_EPS;
                float qv = float(proj_raw[pb + 4u + lane]) * ir * float(scale[1]) + float(base[4u + lane]);
                post_out[row * 4u + lane] = 2.0f / (1.0f + exp(-qv));
            }}
            if (lane < 16u) {{
                float v = float(proj_raw[pb + 8u + lane]) * ir * float(scale[2]) + float(base[8u + lane]);
                float m = max(v, simd_shuffle_xor(v, 1));
                m = max(m, simd_shuffle_xor(m, 2));
                float e = exp(v - m);
                float se = e + simd_shuffle_xor(e, 1);
                se += simd_shuffle_xor(se, 2);
                float c = e / se + HC_EPS;

                float cs = c + simd_shuffle_xor(c, 4);
                cs += simd_shuffle_xor(cs, 8);
                c /= (cs + HC_EPS);

                #pragma unroll
                for (int it = 0; it < {sinkhorn_iters - 1}; ++it) {{
                    float rs = c + simd_shuffle_xor(c, 1);
                    rs += simd_shuffle_xor(rs, 2);
                    c /= (rs + HC_EPS);
                    float cs2 = c + simd_shuffle_xor(c, 4);
                    cs2 += simd_shuffle_xor(cs2, 8);
                    c /= (cs2 + HC_EPS);
                }}
                comb_out[row * 16u + lane] = c;
            }}
        }}
        """
    else:
        sinkhorn_block = f"""
        if (tid == 0u) {{
            float ir = float(inv_rms[row]);
            uint pb = row * OUT_P;
            for (int i = 0; i < HC; ++i) {{
                float pv = float(proj_raw[pb + i]) * ir * float(scale[0]) + float(base[i]);
                s_pre[i] = (1.0f / (1.0f + exp(-pv))) + HC_EPS;
                float qv = float(proj_raw[pb + HC + i]) * ir * float(scale[1]) + float(base[HC + i]);
                post_out[row * uint(HC) + uint(i)] = 2.0f / (1.0f + exp(-qv));
            }}
            float c[HC * HC];
            for (int r = 0; r < HC; ++r) {{
                float mx_val = -1e30f;
                for (int col = 0; col < HC; ++col) {{
                    int idx = r * HC + col;
                    float v = float(proj_raw[pb + 2 * HC + idx]) * ir * float(scale[2]) + float(base[2 * HC + idx]);
                    c[idx] = v;
                    mx_val = max(mx_val, v);
                }}
                float sum_e = 0.0f;
                for (int col = 0; col < HC; ++col) {{
                    int idx = r * HC + col;
                    c[idx] = exp(c[idx] - mx_val);
                    sum_e += c[idx];
                }}
                float inv_e = 1.0f / sum_e;
                for (int col = 0; col < HC; ++col) c[r * HC + col] = c[r * HC + col] * inv_e + HC_EPS;
            }}
            for (int col = 0; col < HC; ++col) {{
                float cs = HC_EPS;
                for (int r = 0; r < HC; ++r) cs += c[r * HC + col];
                for (int r = 0; r < HC; ++r) c[r * HC + col] /= cs;
            }}
            for (int it = 0; it < {sinkhorn_iters - 1}; ++it) {{
                for (int r = 0; r < HC; ++r) {{
                    float rs = HC_EPS;
                    for (int col = 0; col < HC; ++col) rs += c[r * HC + col];
                    for (int col = 0; col < HC; ++col) c[r * HC + col] /= rs;
                }}
                for (int col = 0; col < HC; ++col) {{
                    float cs = HC_EPS;
                    for (int r = 0; r < HC; ++r) cs += c[r * HC + col];
                    for (int r = 0; r < HC; ++r) c[r * HC + col] /= cs;
                }}
            }}
            for (int idx = 0; idx < HC * HC; ++idx) comb_out[row * uint(HC * HC) + uint(idx)] = c[idx];
        }}
        """

    prehad_d0 = """
            float x0 = hn.x * float(suh_pre[d0 + 0u]);
            float x1 = hn.y * float(suh_pre[d0 + 1u]);
            float x2 = hn.z * float(suh_pre[d0 + 2u]);
            float x3 = hn.w * float(suh_pre[d0 + 3u]);
            fwht_128_simd(x0, x1, x2, x3, lane);
            xh_out[ob + 0u] = T(x0);
            xh_out[ob + 1u] = T(x1);
            xh_out[ob + 2u] = T(x2);
            xh_out[ob + 3u] = T(x3);
    """ if has_prehad else ""

    prehad_d = """
            float x0 = hn.x * float(suh_pre[d + 0u]);
            float x1 = hn.y * float(suh_pre[d + 1u]);
            float x2 = hn.z * float(suh_pre[d + 2u]);
            float x3 = hn.w * float(suh_pre[d + 3u]);
            fwht_128_simd(x0, x1, x2, x3, lane);
            xh_out[ob + 0u] = T(x0);
            xh_out[ob + 1u] = T(x1);
            xh_out[ob + 2u] = T(x2);
            xh_out[ob + 3u] = T(x3);
    """ if has_prehad else ""

    inputs = ["streams", "proj_raw", "inv_rms", "base", "scale", "ln_weight"]
    outputs = ["post_out", "comb_out", "h_normed"]
    if has_prehad:
        inputs.append("suh_pre")
        outputs.append("xh_out")

    source = f"""
        constexpr int HC = {hc_mult};
        constexpr uint OUT_P = {out_p}u;
        constexpr float HC_EPS = {hc_eps}f;
        constexpr float RMS_EPS = {rms_norm_eps}f;

        uint tid = thread_position_in_threadgroup.x;   // 0..1023
        uint lane = tid & 31u;
        uint warp = tid >> 5;                          // 0..31
        uint row = threadgroup_position_in_grid.x;
        uint dim = uint(streams_shape[2]);

        threadgroup float s_pre[HC];
        threadgroup float sw_sq[32];

        {sinkhorn_block}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint s_row_base = row * uint(HC) * dim;
        uint d0 = tid * 4u;
        float4 h0 = float4(0.0f);
        float sq = 0.0f;
        if (d0 < dim) {{
            h0 = float4(s_pre[0]) * (*(const device float4*)(streams + s_row_base + d0));
            for (int hi = 1; hi < HC; ++hi) {{
                h0 = fma(float4(s_pre[hi]), *(const device float4*)(streams + s_row_base + uint(hi) * dim + d0), h0);
            }}
            sq = fma(h0.x, h0.x, fma(h0.y, h0.y, fma(h0.z, h0.z, h0.w * h0.w)));
        }}
        for (uint d = d0 + 4096u; d < dim; d += 4096u) {{
            float4 h = float4(s_pre[0]) * (*(const device float4*)(streams + s_row_base + d));
            for (int hi = 1; hi < HC; ++hi) {{
                h = fma(float4(s_pre[hi]), *(const device float4*)(streams + s_row_base + uint(hi) * dim + d), h);
            }}
            sq = fma(h.x, h.x, fma(h.y, h.y, fma(h.z, h.z, fma(h.w, h.w, sq))));
        }}

        sq = simd_sum(sq);
        if (lane == 0u) sw_sq[warp] = sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (warp == 0u) {{
            float tot = simd_sum(sw_sq[lane]);
            if (lane == 0u) sw_sq[0] = rsqrt(tot / float(dim) + RMS_EPS);
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv_r = sw_sq[0];

        if (d0 < dim) {{
            float4 w = float4(
                float(ln_weight[d0 + 0u]), float(ln_weight[d0 + 1u]),
                float(ln_weight[d0 + 2u]), float(ln_weight[d0 + 3u])
            );
            float4 hn = h0 * inv_r * w;
            uint ob = row * dim + d0;
            h_normed[ob + 0u] = T(hn.x);
            h_normed[ob + 1u] = T(hn.y);
            h_normed[ob + 2u] = T(hn.z);
            h_normed[ob + 3u] = T(hn.w);
            {prehad_d0}
        }}
        for (uint d = d0 + 4096u; d < dim; d += 4096u) {{
            float4 h = float4(s_pre[0]) * (*(const device float4*)(streams + s_row_base + d));
            for (int hi = 1; hi < HC; ++hi) {{
                h = fma(float4(s_pre[hi]), *(const device float4*)(streams + s_row_base + uint(hi) * dim + d), h);
            }}
            float4 w = float4(
                float(ln_weight[d + 0u]), float(ln_weight[d + 1u]),
                float(ln_weight[d + 2u]), float(ln_weight[d + 3u])
            );
            float4 hn = h * inv_r * w;
            uint ob = row * dim + d;
            h_normed[ob + 0u] = T(hn.x);
            h_normed[ob + 1u] = T(hn.y);
            h_normed[ob + 2u] = T(hn.z);
            h_normed[ob + 3u] = T(hn.w);
            {prehad_d}
        }}
    """
    return mx.fast.metal_kernel(
        name=f"glm5_mhc_sc_ln1k_h{hc_mult}_i{sinkhorn_iters}_ph{int(has_prehad)}",
        input_names=inputs,
        output_names=outputs,
        header=_GLM5_METAL_HEADER,
        source=source,
    )


def mhc_fused_compute_rmsnorm_metal(
    streams: mx.array,
    fn: mx.array,
    base: mx.array,
    scale: mx.array,
    ln_weight: mx.array,
    *,
    hc_mult: int,
    sinkhorn_iters: int,
    hc_eps: float,
    rms_norm_eps: float,
    out_dtype: mx.Dtype = mx.float16,
    suh_pre: mx.array | None = None,
) -> tuple[mx.array, mx.array, mx.array] | tuple[mx.array, mx.array, mx.array, mx.array]:
    """Compute mHC (post, comb, RMSNorm(collapsed) [, preHad(h)]) in 2 fused Metal dispatches."""
    b, s, hc, d = streams.shape
    rows = b * s
    use_prehad = suh_pre is not None and d % 128 == 0
    if d % 4 != 0 or fn.dtype != mx.float16:
        post, comb, h = mhc_fused_compute_metal(
            streams, fn, base, scale,
            hc_mult=hc_mult, sinkhorn_iters=sinkhorn_iters, hc_eps=hc_eps, rms_norm_eps=rms_norm_eps,
        )
        hn = mx.fast.rms_norm(h, ln_weight, rms_norm_eps)
        if suh_pre is not None:
            from .kernels import hadamard_128
            return post, comb, hn, hadamard_128(hn, pre_scale=suh_pre)
        return post, comb, hn

    s2d = mx.contiguous(streams.reshape(rows, hc * d).astype(mx.float32))
    proj_kernel, out_p = _get_mhc_proj_multicore_kernel(hc_mult, rms_norm_eps)
    proj_raw, inv_rms = proj_kernel(
        inputs=[s2d, mx.contiguous(fn)],
        grid=(out_p * 256, rows, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(rows, out_p), (rows,)],
        output_dtypes=[mx.float32, mx.float32],
    )
    sc_ln = _get_mhc_sinkhorn_collapse_rmsnorm_kernel(
        hc_mult, sinkhorn_iters, hc_eps, rms_norm_eps, has_prehad=use_prehad
    )
    sc_inputs = [
        s2d.reshape(rows, hc, d),
        proj_raw,
        inv_rms,
        mx.contiguous(base.astype(mx.float32)),
        mx.contiguous(scale.astype(mx.float32)),
        mx.contiguous(ln_weight),
    ]
    out_shapes = [(rows, hc), (rows, hc, hc), (rows, d)]
    out_dtypes = [mx.float32, mx.float32, out_dtype]
    if use_prehad:
        sc_inputs.append(mx.contiguous(suh_pre))
        out_shapes.append((rows, d))
        out_dtypes.append(out_dtype)

    res = sc_ln(
        inputs=sc_inputs,
        template=[("T", out_dtype)],
        grid=(rows * 1024, 1, 1),
        threadgroup=(1024, 1, 1),
        output_shapes=out_shapes,
        output_dtypes=out_dtypes,
    )
    if use_prehad:
        post, comb, h_norm, xh = res
        return post.reshape(b, s, hc), comb.reshape(b, s, hc, hc), h_norm.reshape(b, s, d), xh.reshape(b, s, d)
    post, comb, h_norm = res
    if suh_pre is not None:
        from .kernels import hadamard_128
        hn = h_norm.reshape(b, s, d)
        return post.reshape(b, s, hc), comb.reshape(b, s, hc, hc), hn, hadamard_128(hn, pre_scale=suh_pre)
    return post.reshape(b, s, hc), comb.reshape(b, s, hc, hc), h_norm.reshape(b, s, d)


def mhc_apply_and_next_rmsnorm_metal(
    residual: mx.array,
    block_out: mx.array,
    prev_post: mx.array,
    prev_comb: mx.array,
    next_fn: mx.array,
    next_base: mx.array,
    next_scale: mx.array,
    next_ln_weight: mx.array,
    *,
    hc_mult: int,
    sinkhorn_iters: int,
    hc_eps: float,
    rms_norm_eps: float,
    out_dtype: mx.Dtype = mx.float16,
    suh_pre: mx.array | None = None,
) -> tuple[mx.array, ...]:
    """Fuse prev mhc_apply + next mhc_compute + next RMSNorm [+ next pre-Hadamard] into 2 Metal dispatches!"""
    b, s, hc, d = residual.shape
    rows = b * s
    use_prehad = suh_pre is not None and d % 128 == 0
    if d % 4 != 0 or next_fn.dtype != mx.float16:
        new_streams = mhc_apply_metal(residual, block_out, prev_post, prev_comb)
        out_t = mhc_fused_compute_rmsnorm_metal(
            new_streams, next_fn, next_base, next_scale, next_ln_weight,
            hc_mult=hc_mult, sinkhorn_iters=sinkhorn_iters, hc_eps=hc_eps,
            rms_norm_eps=rms_norm_eps, out_dtype=out_dtype, suh_pre=suh_pre,
        )
        return (new_streams, *out_t)

    ap_kernel, out_p = _get_mhc_apply_and_proj_kernel(hc_mult, rms_norm_eps)
    new_s, proj_raw, inv_rms = ap_kernel(
        inputs=[
            mx.contiguous(residual.reshape(rows, hc, d).astype(mx.float32)),
            mx.contiguous(block_out.reshape(rows, d)),
            mx.contiguous(prev_post.reshape(rows, hc).astype(mx.float32)),
            mx.contiguous(prev_comb.reshape(rows, hc, hc).astype(mx.float32)),
            mx.contiguous(next_fn),
        ],
        grid=(out_p * 256, rows, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(rows, hc, d), (rows, out_p), (rows,)],
        output_dtypes=[mx.float32, mx.float32, mx.float32],
    )
    sc_ln = _get_mhc_sinkhorn_collapse_rmsnorm_kernel(
        hc_mult, sinkhorn_iters, hc_eps, rms_norm_eps, has_prehad=use_prehad
    )
    sc_inputs = [
        new_s,
        proj_raw,
        inv_rms,
        mx.contiguous(next_base.astype(mx.float32)),
        mx.contiguous(next_scale.astype(mx.float32)),
        mx.contiguous(next_ln_weight),
    ]
    out_shapes = [(rows, hc), (rows, hc, hc), (rows, d)]
    out_dtypes = [mx.float32, mx.float32, out_dtype]
    if use_prehad:
        sc_inputs.append(mx.contiguous(suh_pre))
        out_shapes.append((rows, d))
        out_dtypes.append(out_dtype)

    res = sc_ln(
        inputs=sc_inputs,
        template=[("T", out_dtype)],
        grid=(rows * 1024, 1, 1),
        threadgroup=(1024, 1, 1),
        output_shapes=out_shapes,
        output_dtypes=out_dtypes,
    )
    if use_prehad:
        post, comb, h_norm, xh = res
        return (
            new_s.reshape(b, s, hc, d),
            post.reshape(b, s, hc),
            comb.reshape(b, s, hc, hc),
            h_norm.reshape(b, s, d),
            xh.reshape(b, s, d),
        )
    post, comb, h_norm = res
    if suh_pre is not None:
        from .kernels import hadamard_128
        hn = h_norm.reshape(b, s, d)
        return (
            new_s.reshape(b, s, hc, d),
            post.reshape(b, s, hc),
            comb.reshape(b, s, hc, hc),
            hn,
            hadamard_128(hn, pre_scale=suh_pre),
        )
    return (
        new_s.reshape(b, s, hc, d),
        post.reshape(b, s, hc),
        comb.reshape(b, s, hc, hc),
        h_norm.reshape(b, s, d),
    )


# ---------------------------------------------------------------------------
# 2. Fused mHC Collapse & Apply kernels (1 pass over streams)
# ---------------------------------------------------------------------------

@lru_cache(maxsize=4)
def _get_mhc_collapse_kernel(hc_mult: int):
    source = f"""
        constexpr int HC = {hc_mult};
        uint d = thread_position_in_grid.x;
        uint row = thread_position_in_grid.y;
        uint dim = uint(streams_shape[2]);
        if (d >= dim) return;

        float acc = 0.0f;
        uint s_base = row * uint(HC) * dim + d;
        uint p_base = row * uint(HC);
        for (int h = 0; h < HC; ++h) {{
            acc = fma(float(pre[p_base + h]), float(streams[s_base + uint(h) * dim]), acc);
        }}
        out[row * dim + d] = T(acc);
    """
    return mx.fast.metal_kernel(
        name=f"glm5_mhc_collapse_h{hc_mult}",
        input_names=["streams", "pre"],
        output_names=["out"],
        header=_GLM5_METAL_HEADER,
        source=source,
    )


def mhc_collapse_metal(
    streams: mx.array,
    pre: mx.array,
    out_dtype: mx.Dtype = mx.float16,
) -> mx.array:
    """Collapse (B, S, HC, D) streams with (B, S, HC) pre weights into (B, S, D)."""
    b, s, hc, d = streams.shape
    rows = b * s
    s3d = mx.contiguous(streams.reshape(rows, hc, d))
    p2d = mx.contiguous(pre.reshape(rows, hc).astype(mx.float32))
    kernel = _get_mhc_collapse_kernel(hc)
    tg_x = 256
    grid_x = ((d + tg_x - 1) // tg_x) * tg_x
    (out,) = kernel(
        inputs=[s3d, p2d],
        template=[("T", out_dtype)],
        grid=(grid_x, rows, 1),
        threadgroup=(tg_x, 1, 1),
        output_shapes=[(rows, d)],
        output_dtypes=[out_dtype],
    )
    return out.reshape(b, s, d)


@lru_cache(maxsize=4)
def _get_mhc_apply_kernel(hc_mult: int):
    source = f"""
        constexpr int HC = {hc_mult};
        uint d = thread_position_in_grid.x;
        uint row = thread_position_in_grid.y;
        uint dim = uint(streams_shape[2]);
        if (d >= dim) return;

        uint s_base = row * uint(HC) * dim + d;
        uint p_base = row * uint(HC);
        uint c_base = row * uint(HC * HC);

        float r[HC];
        for (int i = 0; i < HC; ++i) {{
            r[i] = float(streams[s_base + uint(i) * dim]);
        }}
        float bo = float(block_out[row * dim + d]);

        // out[j] = post[j] * bo + sum_i comb[i, j] * r[i]  (comb.T @ r)
        for (int j = 0; j < HC; ++j) {{
            float acc = float(post[p_base + j]) * bo;
            for (int i = 0; i < HC; ++i) {{
                acc = fma(float(comb[c_base + i * HC + j]), r[i], acc);
            }}
            out[s_base + uint(j) * dim] = acc;
        }}
    """
    return mx.fast.metal_kernel(
        name=f"glm5_mhc_apply_h{hc_mult}",
        input_names=["streams", "block_out", "post", "comb"],
        output_names=["out"],
        header=_GLM5_METAL_HEADER,
        source=source,
    )


def mhc_apply_metal(
    streams: mx.array,
    block_out: mx.array,
    post: mx.array,
    comb: mx.array,
) -> mx.array:
    """Apply residual mHC mixing + gated block output in one Metal pass."""
    b, s, hc, d = streams.shape
    rows = b * s
    s3d = mx.contiguous(streams.reshape(rows, hc, d).astype(mx.float32))
    bo2d = mx.contiguous(block_out.reshape(rows, d))
    p2d = mx.contiguous(post.reshape(rows, hc).astype(mx.float32))
    c3d = mx.contiguous(comb.reshape(rows, hc, hc).astype(mx.float32))
    kernel = _get_mhc_apply_kernel(hc)
    tg_x = 256
    grid_x = ((d + tg_x - 1) // tg_x) * tg_x
    (out,) = kernel(
        inputs=[s3d, bo2d, p2d, c3d],
        grid=(grid_x, rows, 1),
        threadgroup=(tg_x, 1, 1),
        output_shapes=[(rows, hc, d)],
        output_dtypes=[mx.float32],
    )
    return out.reshape(b, s, hc, d)


# ---------------------------------------------------------------------------
# 3. Fused Register-Resident Metal KDA Linear Attention (decode + prefill!)
# ---------------------------------------------------------------------------

@lru_cache(maxsize=8)
def _get_kda_fused_kernel(head_dim: int):
    # Each threadgroup owns (b, h, dv_block of 32 columns).
    # Threadgroup shape: (32 along dv, 8 along dk_group) = 256 threads.
    # Each thread holds (head_dim / 8) floats of state in registers across all t=0..S-1!
    if head_dim % 32 != 0:
        raise ValueError(f"kda_fused_metal requires head_dim divisible by 32, got {head_dim}")
    dk_per_thread = head_dim // 8
    inv_sqrt_d = head_dim ** -0.5

    source = f"""
        constexpr uint D = {head_dim}u;
        constexpr uint DK_T = {dk_per_thread}u;
        constexpr float INV_SQRT_D = {inv_sqrt_d}f;

        uint dv_local = thread_position_in_threadgroup.x;  // 0..31
        uint dk_grp   = thread_position_in_threadgroup.y;  // 0..7
        uint tid      = dk_grp * 32u + dv_local;           // 0..255

        uint dv_block = threadgroup_position_in_grid.x;
        uint bh       = threadgroup_position_in_grid.y;

        uint B = uint(q_shape[0]);
        uint S = uint(q_shape[1]);
        uint H = uint(q_shape[2]);
        uint b = bh / H;
        uint h = bh % H;
        uint dv = dv_block * 32u + dv_local;

        // Load this thread's DK_T state elements into registers ONCE!
        // state shape: [B, H, D_k, D_v]
        uint state_bh_base = bh * D * D;
        float st[DK_T];
        #pragma unroll
        for (uint i = 0; i < DK_T; ++i) {{
            uint dk = dk_grp * DK_T + i;
            st[i] = float(state_in[state_bh_base + dk * D + dv]);
        }}

        threadgroup float s_q[D];
        threadgroup float s_k[D];
        threadgroup float s_g[D];
        threadgroup float s_norm[8];
        threadgroup float s_red[8][32];

        for (uint t = 0; t < S; ++t) {{
            uint qkv_base = ((b * S + t) * H + h) * D;

            // Cooperatively load q, k, g into shared memory and L2-normalize q & k
            if (tid < D) {{
                s_q[tid] = float(q[qkv_base + tid]);
                s_k[tid] = float(k[qkv_base + tid]);
                s_g[tid] = exp(float(g[qkv_base + tid]));
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // Compute L2 norms of q and k across first D threads
            float q_sq = (tid < D) ? (s_q[tid] * s_q[tid]) : 0.0f;
            float k_sq = (tid < D) ? (s_k[tid] * s_k[tid]) : 0.0f;
            q_sq = simd_sum(q_sq);
            k_sq = simd_sum(k_sq);
            if (dv_local == 0u) {{
                s_norm[dk_grp] = q_sq;
                s_red[dk_grp][0] = k_sq;
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (tid < D) {{
                float q_tot = 0.0f;
                float k_tot = 0.0f;
                for (uint w = 0; w < (D + 31u) / 32u; ++w) {{
                    q_tot += s_norm[w];
                    k_tot += s_red[w][0];
                }}
                s_q[tid] = (s_q[tid] / sqrt(q_tot + 1e-6f)) * INV_SQRT_D;
                s_k[tid] = s_k[tid] / sqrt(k_tot + 1e-6f);
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // Decay state in registers and compute partial kv_mem = sum_dk state[dk, dv] * k[dk]
            float p_kv = 0.0f;
            #pragma unroll
            for (uint i = 0; i < DK_T; ++i) {{
                uint dk = dk_grp * DK_T + i;
                st[i] *= s_g[dk];
                p_kv = fma(st[i], s_k[dk], p_kv);
            }}
            s_red[dk_grp][dv_local] = p_kv;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float kv_mem = s_red[0][dv_local] + s_red[1][dv_local] + s_red[2][dv_local] + s_red[3][dv_local]
                         + s_red[4][dv_local] + s_red[5][dv_local] + s_red[6][dv_local] + s_red[7][dv_local];
            float v_val = float(v[qkv_base + dv]);
            float beta_val = float(beta[(b * S + t) * H + h]);
            float delta = (v_val - kv_mem) * beta_val;

            // Update state in registers and compute partial output = sum_dk state[dk, dv] * q[dk]
            float p_out = 0.0f;
            #pragma unroll
            for (uint i = 0; i < DK_T; ++i) {{
                uint dk = dk_grp * DK_T + i;
                st[i] = fma(s_k[dk], delta, st[i]);
                p_out = fma(st[i], s_q[dk], p_out);
            }}
            s_red[dk_grp][dv_local] = p_out;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (dk_grp == 0u) {{
                float out_val = s_red[0][dv_local] + s_red[1][dv_local] + s_red[2][dv_local] + s_red[3][dv_local]
                              + s_red[4][dv_local] + s_red[5][dv_local] + s_red[6][dv_local] + s_red[7][dv_local];
                out[qkv_base + dv] = T(out_val);
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }}

        // Write updated state back to DRAM ONCE!
        #pragma unroll
        for (uint i = 0; i < DK_T; ++i) {{
            uint dk = dk_grp * DK_T + i;
            state_out[state_bh_base + dk * D + dv] = st[i];
        }}
    """
    return mx.fast.metal_kernel(
        name=f"glm5_kda_fused_d{head_dim}",
        input_names=["q", "k", "v", "g", "beta", "state_in"],
        output_names=["out", "state_out"],
        header=_GLM5_METAL_HEADER,
        source=source,
    )


def kda_fused_metal(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    g: mx.array,
    beta: mx.array,
    state: mx.array | None,
) -> tuple[mx.array, mx.array]:
    """Single-pass Metal KDA linear attention for both decode (S=1) and prefill (S>1)."""
    b, s, h, d = q.shape
    if state is None:
        state_in = mx.zeros((b, h, d, d), dtype=mx.float32)
    else:
        state_in = mx.contiguous(state.astype(mx.float32))

    kernel = _get_kda_fused_kernel(d)
    dv_blocks = d // 32
    out, state_out = kernel(
        inputs=[
            mx.contiguous(q),
            mx.contiguous(k),
            mx.contiguous(v),
            mx.contiguous(g.astype(mx.float32)),
            mx.contiguous(beta.astype(mx.float32)),
            state_in,
        ],
        template=[("T", q.dtype)],
        grid=(dv_blocks * 32, b * h * 8, 1),
        threadgroup=(32, 8, 1),
        output_shapes=[(b, s, h, d), (b, h, d, d)],
        output_dtypes=[q.dtype, mx.float32],
    )
    return out, state_out


# ---------------------------------------------------------------------------
# 4. Mega-Fused KDA Kernel (conv1d+silu + forget_gate + sigmoid(beta) +
#    L2-norm + KDA state recurrence + o_norm + optional o_proj pre-Hadamard!)
#    Eliminates ~11 Metal dispatches per KDA layer (= 374 dispatches/token)!
# ---------------------------------------------------------------------------

@lru_cache(maxsize=64)
def _get_kda_mega_fused_kernel(
    head_dim: int,
    conv_k: int,
    has_prehad: bool,
    gate_lower_bound: float | None,
    rms_norm_eps: float,
    save_step_states: bool = False,
):
    if head_dim % 32 != 0:
        raise ValueError(f"kda_mega_fused_metal requires head_dim divisible by 32, got {head_dim}")
    dk_grp_n = 4
    if head_dim % dk_grp_n != 0:
        raise ValueError(f"head_dim={head_dim} must be divisible by {dk_grp_n}")
    dk_t = head_dim // dk_grp_n
    inv_sqrt_d = head_dim ** -0.5
    d_warps = head_dim // 32

    if gate_lower_bound is None:
        forget_expr = """
                float g_in = float(fg_raw[(tok * H + h) * D + dv]) + dt_b;
                float g_sp = (g_in > 20.0f) ? g_in : log(1.0f + exp(g_in));
                s_g[dv] = exp(-decay_rate * g_sp);
        """
    else:
        forget_expr = f"""
                float g_in = float(fg_raw[(tok * H + h) * D + dv]) + dt_b;
                float g_val = {float(gate_lower_bound)}f / (1.0f + exp(-(decay_rate * g_in)));
                s_g[dv] = exp(g_val);
        """

    if has_prehad and head_dim == 128:
        prehad_code = """
            if (tid < 32u) {
                uint ob = (tok * H + h) * D + tid * 4u;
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
                out[(tok * H + h) * D + dv] = T(s_out[dv]);
            }
        """

    inputs = [
        "mixed_qkv",
        "conv_state_in",
        "conv_w",
        "fg_raw",
        "dt_bias",
        "a_log",
        "beta_raw",
        "gate",
        "o_norm_w",
        "state_in",
    ]
    if has_prehad and head_dim == 128:
        inputs.append("suh_o")

    sum_warps_w = " + ".join(f"s_w[{w}u]" for w in range(d_warps))
    sum_warps_w2 = " + ".join(f"s_w2[{w}u]" for w in range(d_warps))

    step_save_code = """
            // Record exact per-step KDA + conv state for O(1) speculative rollback!
            if (dk_grp < 3u) {
                #pragma unroll
                for (uint j = 0u; j < CKM1; ++j) {
                    conv_state_out[((t * B + b) * CKM1 + j) * CONV_DIM + chan] = T(cbuf[j]);
                }
            }
            #pragma unroll
            for (uint i = 0u; i < DK_T; ++i) {
                uint dk = dk_grp * DK_T + i;
                state_out[(t * B * H + bh) * D * D + dk * D + dv] = st[i];
            }
    """ if save_step_states else ""

    final_write_code = "" if save_step_states else """
        // Write updated conv_state and recurrent state ONCE!
        if (dk_grp < 3u) {
            #pragma unroll
            for (uint j = 0u; j < CKM1; ++j) conv_state_out[(b * CKM1 + j) * CONV_DIM + chan] = T(cbuf[j]);
        }
        #pragma unroll
        for (uint i = 0u; i < DK_T; ++i) {
            uint dk = dk_grp * DK_T + i;
            state_out[state_bh_base + dk * D + dv] = st[i];
        }
    """

    source = f"""
        constexpr uint D = {head_dim}u;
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
        uint B = uint(mixed_qkv_shape[0]);
        uint S = uint(mixed_qkv_shape[1]);
        uint H = uint(a_log_shape[0]);
        uint QKV_DIM = H * D;
        uint CONV_DIM = 3u * QKV_DIM;
        uint b = bh / H;
        uint h = bh % H;

        // Load KDA recurrent state into registers ONCE across all S tokens
        uint state_bh_base = bh * D * D;
        float st[DK_T];
        #pragma unroll
        for (uint i = 0u; i < DK_T; ++i) {{
            uint dk = dk_grp * DK_T + i;
            st[i] = float(state_in[state_bh_base + dk * D + dv]);
        }}

        // Load causal conv1d ring buffer for Q (dk_grp=0), K (dk_grp=1), V (dk_grp=2)
        float cw[CK];
        float cbuf[CKM1];
        uint chan = dk_grp * QKV_DIM + h * D + dv;
        if (dk_grp < 3u) {{
            #pragma unroll
            for (uint j = 0u; j < CK; ++j) cw[j] = float(conv_w[chan * CK + j]);
            #pragma unroll
            for (uint j = 0u; j < CKM1; ++j) cbuf[j] = float(conv_state_in[(b * CKM1 + j) * CONV_DIM + chan]);
        }}
        float decay_rate = exp(float(a_log[h]));
        float dt_b = (dk_grp == 3u) ? float(dt_bias[h * D + dv]) : 0.0f;
        float on_w = (dk_grp == 0u) ? float(o_norm_w[dv]) : 0.0f;

        threadgroup float s_q[D];
        threadgroup float s_k[D];
        threadgroup float s_v[D];
        threadgroup float s_g[D];
        threadgroup float s_out[D];
        threadgroup float s_red[DK_G][D];
        threadgroup float s_w[{d_warps}];
        threadgroup float s_w2[{d_warps}];

        for (uint t = 0u; t < S; ++t) {{
            uint tok = b * S + t;

            // 1. Causal conv1d + SiLU (Q/K/V) and Forget Gate in parallel across dk_grp 0..3
            if (dk_grp < 3u) {{
                float cur = float(mixed_qkv[tok * CONV_DIM + chan]);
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
            }} else {{
                {forget_expr}
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // 2. L2-normalize s_q (dk_grp=0) and s_k (dk_grp=1) in parallel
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
                s_q[dv] = (s_q[dv] / sqrt(qtot + 1e-6f)) * INV_SQRT_D;
            }} else if (dk_grp == 1u) {{
                float ktot = {sum_warps_w2};
                s_k[dv] = s_k[dv] / sqrt(ktot + 1e-6f);
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // 3. Decay state in registers & compute kv_mem
            float p_kv = 0.0f;
            #pragma unroll
            for (uint i = 0u; i < DK_T; ++i) {{
                uint dk = dk_grp * DK_T + i;
                st[i] *= s_g[dk];
                p_kv = fma(st[i], s_k[dk], p_kv);
            }}
            s_red[dk_grp][dv] = p_kv;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float kv_mem = s_red[0][dv] + s_red[1][dv] + s_red[2][dv] + s_red[3][dv];
            float b_raw = float(beta_raw[tok * H + h]);
            float beta_val = 1.0f / (1.0f + exp(-b_raw));
            float delta = (s_v[dv] - kv_mem) * beta_val;

            // 4. Update state in registers & compute core_out
            float p_out = 0.0f;
            #pragma unroll
            for (uint i = 0u; i < DK_T; ++i) {{
                uint dk = dk_grp * DK_T + i;
                st[i] = fma(s_k[dk], delta, st[i]);
                p_out = fma(st[i], s_q[dk], p_out);
            }}
            s_red[dk_grp][dv] = p_out;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // 5. Fused o_norm (FP32 RMSNorm + weight + sigmoid(gate))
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
                float gv = float(gate[(tok * H + h) * D + dv]);
                s_out[dv] = s_out[dv] * inv_r * on_w * (1.0f / (1.0f + exp(-gv)));
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // 6. Optional fused o_proj pre-Hadamard (H_128)!
            {prehad_code}
            {step_save_code}
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }}

        {final_write_code}
    """
    glb_tag = "none" if gate_lower_bound is None else str(gate_lower_bound).replace("-", "m").replace(".", "p")
    return mx.fast.metal_kernel(
        name=f"glm5_kda_mega_d{head_dim}_k{conv_k}_ph{int(has_prehad and head_dim == 128)}_g{glb_tag}_ss{int(save_step_states)}",
        input_names=inputs,
        output_names=["out", "conv_state_out", "state_out"],
        header=_GLM5_METAL_HEADER,
        source=source,
    )


def kda_mega_fused_metal(
    mixed_qkv: mx.array,
    conv_state: mx.array | None,
    conv_w: mx.array,
    fg_raw: mx.array,
    dt_bias: mx.array,
    a_log: mx.array,
    beta_raw: mx.array,
    gate: mx.array,
    o_norm_w: mx.array,
    state: mx.array | None,
    *,
    num_heads: int,
    head_dim: int,
    conv_kernel_size: int = 4,
    gate_lower_bound: float | None = None,
    rms_norm_eps: float = 1e-5,
    suh_o: mx.array | None = None,
    save_step_states: bool = False,
) -> tuple[mx.array, mx.array, mx.array]:
    """Mega-fused KDA: conv1d+silu + forget_gate + beta + recurrence + o_norm (+ optional o_proj preHad)."""
    b, s, conv_dim = mixed_qkv.shape
    qkv_dim = num_heads * head_dim
    dtype = mixed_qkv.dtype
    if conv_state is None:
        conv_state_in = mx.zeros((b, conv_kernel_size - 1, conv_dim), dtype=dtype)
    else:
        conv_state_in = mx.contiguous(conv_state.astype(dtype))
    if state is None:
        state_in = mx.zeros((b, num_heads, head_dim, head_dim), dtype=mx.float32)
    else:
        state_in = mx.contiguous(state.astype(mx.float32))

    use_prehad = suh_o is not None and head_dim == 128
    kernel = _get_kda_mega_fused_kernel(
        head_dim, conv_kernel_size, use_prehad, gate_lower_bound, rms_norm_eps, save_step_states
    )
    inputs = [
        mx.contiguous(mixed_qkv),
        conv_state_in,
        mx.contiguous(conv_w),
        mx.contiguous(fg_raw),
        mx.contiguous(dt_bias.astype(mx.float32)),
        mx.contiguous(a_log.astype(mx.float32)),
        mx.contiguous(beta_raw),
        mx.contiguous(gate),
        mx.contiguous(o_norm_w.astype(mx.float32)),
        state_in,
    ]
    if use_prehad:
        inputs.append(mx.contiguous(suh_o))

    conv_out_shape = (
        (s, b, conv_kernel_size - 1, conv_dim)
        if save_step_states
        else (b, conv_kernel_size - 1, conv_dim)
    )
    state_out_shape = (
        (s, b, num_heads, head_dim, head_dim)
        if save_step_states
        else (b, num_heads, head_dim, head_dim)
    )

    out, conv_state_out, state_out = kernel(
        inputs=inputs,
        template=[("T", dtype)],
        grid=(b * num_heads * head_dim, 4, 1),
        threadgroup=(head_dim, 4, 1),
        output_shapes=[(b, s, qkv_dim), conv_out_shape, state_out_shape],
        output_dtypes=[dtype, dtype, mx.float32],
    )
    if save_step_states:
        return out, conv_state_out[-1], state_out[-1], conv_state_out, state_out
    return out, conv_state_out, state_out
