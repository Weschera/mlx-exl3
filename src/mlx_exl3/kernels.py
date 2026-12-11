"""Custom fused Metal kernels for EXL3 inference on Apple Silicon (MLX).

Optimizations for Apple Silicon (M1–M4 Max/Ultra):
  - Pure 32-bit funnel-shift trellis window extraction (zero 64-bit shift stalls).
  - Optional N-block-contiguous trellis layout `[N_blocks, K_tiles, 8, packed_u16]`
    for 100% sequential DRAM streaming along the K reduction loop.
  - Adaptive K-parallel threadgroups (K_PAR=1..4 warps per 16-col tile, up to
    1024 threads/TG) to saturate all 40+ GPU cores even on narrow projections.
  - Fused post-Hadamard (H_128) + svh + optional bias in the GEMV epilogue.
  - Fused MoE SwitchLinear GEMV streaming only active top-k experts.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any
import mlx.core as mx

from .spec import (
    Codebook,
    HADAMARD_BLOCK_SIZE,
    bitrate_from_trellis_width,
)

# ---------------------------------------------------------------------------
# Shared Metal header: EXL3 procedural codebooks + pure 32-bit window decoders
# ---------------------------------------------------------------------------

_EXL3_METAL_HEADER = r"""
#include <metal_stdlib>
using namespace metal;

template <int CB>
inline half exl3_decode(uint32_t x) {
    if (CB == 0) {
        // 3INST codebook
        uint32_t u = x * 89226354u + 64248484u;
        u = (u & 0x8FFF8FFFu) ^ 0x3B603B60u;
        half2 h2 = as_type<half2>(u);
        return h2.x + h2.y;
    } else if (CB == 1) {
        // MCG codebook
        uint32_t u = x * 0xCBAC1FEDu;
        u = (u & 0x8FFF8FFFu) ^ 0x3B603B60u;
        half2 h2 = as_type<half2>(u);
        return h2.x + h2.y;
    } else {
        // MUL1 codebook (SWAR unsigned byte sum -> exact fp16 1024 + bsum)
        uint32_t u = x * 0x83DCD12Du;
        uint32_t s = (u & 0x00FF00FFu) + ((u >> 8) & 0x00FF00FFu);
        uint32_t bsum = (s + (s >> 16)) & 0xFFFFu;
        half h = as_type<half>(uint16_t(0x6400u + bsum));
        half k_inv = as_type<half>(uint16_t(0x1EEEu));
        half k_bias = as_type<half>(uint16_t(0xC931u));
        return fma(h, k_inv, k_bias);
    }
}

template <int CB>
inline half2 exl3_decode_2(uint32_t w0, uint32_t w1) {
    if (CB == 0) {
        uint32_t u0 = (w0 * 89226354u + 64248484u);
        uint32_t u1 = (w1 * 89226354u + 64248484u);
        u0 = (u0 & 0x8FFF8FFFu) ^ 0x3B603B60u;
        u1 = (u1 & 0x8FFF8FFFu) ^ 0x3B603B60u;
        half2 a = as_type<half2>(u0);
        half2 b = as_type<half2>(u1);
        return half2(a.x, b.x) + half2(a.y, b.y);
    } else if (CB == 1) {
        uint32_t u0 = w0 * 0xCBAC1FEDu;
        uint32_t u1 = w1 * 0xCBAC1FEDu;
        u0 = (u0 & 0x8FFF8FFFu) ^ 0x3B603B60u;
        u1 = (u1 & 0x8FFF8FFFu) ^ 0x3B603B60u;
        half2 a = as_type<half2>(u0);
        half2 b = as_type<half2>(u1);
        return half2(a.x, b.x) + half2(a.y, b.y);
    } else {
        uint32_t u0 = w0 * 0x83DCD12Du;
        uint32_t u1 = w1 * 0x83DCD12Du;
        uint32_t s0 = (u0 & 0x00FF00FFu) + ((u0 >> 8) & 0x00FF00FFu);
        uint32_t s1 = (u1 & 0x00FF00FFu) + ((u1 >> 8) & 0x00FF00FFu);
        uint16_t h0 = uint16_t(0x6400u + s0 + (s0 >> 16));
        uint16_t h1 = uint16_t(0x6400u + s1 + (s1 >> 16));
        half2 h = as_type<half2>((uint32_t(h1) << 16) | uint32_t(h0));
        const half2 k_inv2 = half2(as_type<half>(uint16_t(0x1EEEu)));
        const half2 k_bias2 = half2(as_type<half>(uint16_t(0xC931u)));
        return fma(h, k_inv2, k_bias2);
    }
}

// Factored MUL1 raw decode: exact 1.0 + bsum/1024.0 packed as half2 (zero inner-loop affine FMA!).
// Exact weight is MUL1_RAW_SCALE * raw + MUL1_RAW_BIAS where:
//   MUL1_RAW_SCALE = 1024.0f * float(half(0x1EEE)) = 6.9296875f
//   MUL1_RAW_BIAS  = float(half(0xC931))           = -10.3828125f
inline half2 exl3_mul1_raw_2(uint32_t w0, uint32_t w1) {
    uint32_t u0 = w0 * 0x83DCD12Du;
    uint32_t u1 = w1 * 0x83DCD12Du;
    uint32_t s0 = (u0 & 0x00FF00FFu) + ((u0 >> 8) & 0x00FF00FFu);
    uint32_t s1 = (u1 & 0x00FF00FFu) + ((u1 >> 8) & 0x00FF00FFu);
    uint32_t h0 = 0x3C00u + ((s0 + (s0 << 16)) >> 16);
    uint32_t h1 = 0x3C00u + ((s1 + (s1 << 16)) >> 16);
    return as_type<half2>((h1 << 16) | h0);
}

template <typename T>
inline half2 load_half2(const device T* ptr) {
    return half2(half(ptr[0]), half(ptr[1]));
}

template <>
inline half2 load_half2<half>(const device half* ptr) {
    return *(const device half2*)(ptr);
}

// Left-align bit `o` (0..31) of (hi:lo) to bit 31 of a 32-bit word (pure 32-bit ALU)
inline uint32_t funnel_left_32(uint32_t hi, uint32_t lo, uint o) {
    return (o == 0u) ? hi : ((hi << o) | (lo >> (32u - o)));
}

struct Exl3LanePlan {
    uint wi0;
    uint wi1;
    uint wi2;
    uint wi3;
    uint o0;
    uint o4;
};

template <int BITS, bool IS_HALF>
inline Exl3LanePlan make_lane_plan(uint lane) {
    Exl3LanePlan p = {0u, 0u, 0u, 0u, 0u, 0u};
    if (IS_HALF) {
        constexpr uint bits2 = uint(2 * BITS + 1);
        constexpr uint nw = 4u * bits2;
        constexpr uint R = 128u * bits2;
        uint s0 = (4u * lane) * bits2 + uint(BITS);
        uint start0 = (s0 + R - 16u) % R;
        p.wi0 = start0 >> 5;
        p.wi1 = (p.wi0 + 1u == nw) ? 0u : (p.wi0 + 1u);
        p.o0 = start0 & 31u;

        uint s4 = (4u * lane + 2u) * bits2 + uint(BITS);
        uint start4 = (s4 + R - 16u) % R;
        p.wi2 = start4 >> 5;
        p.wi3 = (p.wi2 + 1u == nw) ? 0u : (p.wi2 + 1u);
        p.o4 = start4 & 31u;
    } else if (BITS == 3 || BITS == 4 || BITS == 5) {
        // Two 4-window groups, each spanning <= 31 bits -> two 32-bit funnel shifts
        constexpr uint nw = uint(8 * BITS);
        constexpr uint R = uint(256 * BITS);
        uint s0 = (8u * lane + 1u) * uint(BITS);
        uint start0 = (s0 + R - 16u) % R;
        p.wi0 = start0 >> 5;
        p.wi1 = (p.wi0 + 1u == nw) ? 0u : (p.wi0 + 1u);
        p.o0 = start0 & 31u;

        uint s4 = (8u * lane + 5u) * uint(BITS);
        uint start4 = (s4 + R - 16u) % R;
        p.wi2 = start4 >> 5;
        p.wi3 = (p.wi2 + 1u == nw) ? 0u : (p.wi2 + 1u);
        p.o4 = start4 & 31u;
    } else {
        // BITS == 1, 2 (span <= 30 bits in 1 uint32) or BITS == 6, 7, 8 (3 words u0, u1, u2)
        constexpr uint nw = uint(8 * BITS);
        constexpr uint R = uint(256 * BITS);
        uint s0 = (8u * lane + 1u) * uint(BITS);
        uint start0 = (s0 + R - 16u) % R;
        p.wi0 = start0 >> 5;
        p.wi1 = (p.wi0 + 1u == nw) ? 0u : (p.wi0 + 1u);
        p.wi2 = (p.wi1 + 1u == nw) ? 0u : (p.wi1 + 1u);
        p.o0 = start0 & 31u;
    }
    return p;
}

template <int BITS, bool IS_HALF>
inline void exl3_extract_w8_dev(
    const device uint32_t* words,
    Exl3LanePlan p,
    thread uint32_t w[8]
) {
    if (IS_HALF) {
        // 4 windows per group span 18 + 3*BITS <= 27 bits -> single uint32 per group!
        uint32_t t0 = funnel_left_32(words[p.wi0], words[p.wi1], p.o0);
        uint32_t t1 = funnel_left_32(words[p.wi2], words[p.wi3], p.o4);
        w[0] = t0 >> 16;
        w[1] = (t0 >> uint(16 - (BITS + 1))) & 0xFFFFu;
        w[2] = (t0 >> uint(16 - (2 * BITS + 1))) & 0xFFFFu;
        w[3] = (t0 >> uint(16 - (3 * BITS + 2))) & 0xFFFFu;

        w[4] = t1 >> 16;
        w[5] = (t1 >> uint(16 - (BITS + 1))) & 0xFFFFu;
        w[6] = (t1 >> uint(16 - (2 * BITS + 1))) & 0xFFFFu;
        w[7] = (t1 >> uint(16 - (3 * BITS + 2))) & 0xFFFFu;
    } else if (BITS == 1 || BITS == 2) {
        // All 8 windows span <= 30 bits -> single uint32!
        uint32_t t = funnel_left_32(words[p.wi0], words[p.wi1], p.o0);
        #pragma unroll
        for (uint j = 0; j < 8; ++j) {
            w[j] = (t >> (16u - j * uint(BITS))) & 0xFFFFu;
        }
    } else if (BITS == 3 || BITS == 4 || BITS == 5) {
        // Two 4-window groups, each spanning <= 31 bits -> two uint32s!
        uint32_t t0 = funnel_left_32(words[p.wi0], words[p.wi1], p.o0);
        uint32_t t1 = funnel_left_32(words[p.wi2], words[p.wi3], p.o4);
        w[0] = t0 >> 16;
        w[1] = (t0 >> uint(16 - BITS)) & 0xFFFFu;
        w[2] = (t0 >> uint(16 - 2 * BITS)) & 0xFFFFu;
        w[3] = (t0 >> uint(16 - 3 * BITS)) & 0xFFFFu;

        w[4] = t1 >> 16;
        w[5] = (t1 >> uint(16 - BITS)) & 0xFFFFu;
        w[6] = (t1 >> uint(16 - 2 * BITS)) & 0xFFFFu;
        w[7] = (t1 >> uint(16 - 3 * BITS)) & 0xFFFFu;
    } else {
        // BITS == 6, 7, 8: 3 consecutive words -> pure 32-bit left-aligned chunks
        uint32_t u0 = words[p.wi0];
        uint32_t u1 = words[p.wi1];
        uint32_t u2 = words[p.wi2];
        // Shift (u0:u1:u2) left by p.o0 so bit 0 of window 0 sits at bit 31 of a0
        uint32_t a0 = funnel_left_32(u0, u1, p.o0);
        uint32_t a1 = funnel_left_32(u1, u2, p.o0);
        uint32_t a2 = u2 << p.o0;
        #pragma unroll
        for (uint j = 0; j < 8; ++j) {
            uint rel = j * uint(BITS);
            if (rel <= 16u) {
                w[j] = (a0 >> (16u - rel)) & 0xFFFFu;
            } else if (rel < 32u) {
                w[j] = funnel_left_32(a0, a1, rel) >> 16;
            } else if (rel <= 48u) {
                w[j] = (a1 >> (48u - rel)) & 0xFFFFu;
            } else {
                w[j] = funnel_left_32(a1, a2, rel - 32u) >> 16;
            }
        }
    }
}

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
# Block-major layout helper (zero extra bytes, sequential K-loop streaming!)
# ---------------------------------------------------------------------------

def pack_trellis_block_major(trellis: mx.array) -> mx.array:
    """Repack [..., K_tiles, N_tiles, packed_u16] -> [..., N_blocks, K_tiles, 8, packed_u16].

    Groups 8 adjacent 16-col tiles (one 128-col Hadamard block) so each threadgroup
    streams K_tiles sequentially in DRAM instead of striding across the full matrix width.
    """
    if trellis.ndim == 3:
        k_tiles, n_tiles, width = trellis.shape
        if n_tiles % 8 != 0:
            raise ValueError(f"N_tiles={n_tiles} must be divisible by 8 (128-col Hadamard block)")
        n_blocks = n_tiles // 8
        return mx.contiguous(
            trellis.reshape(k_tiles, n_blocks, 8, width).transpose(1, 0, 2, 3)
        )
    if trellis.ndim == 4:
        e, k_tiles, n_tiles, width = trellis.shape
        if n_tiles % 8 != 0:
            raise ValueError(f"N_tiles={n_tiles} must be divisible by 8 (128-col Hadamard block)")
        n_blocks = n_tiles // 8
        return mx.contiguous(
            trellis.reshape(e, k_tiles, n_blocks, 8, width).transpose(0, 2, 1, 3, 4)
        )
    raise ValueError(f"Expected 3D or 4D trellis, got {trellis.shape}")


# ---------------------------------------------------------------------------
# 1. Hadamard 128 Metal kernels
# ---------------------------------------------------------------------------

@lru_cache(maxsize=8)
def _get_hadamard_kernel(has_pre: bool, has_post: bool, has_bias: bool):
    inputs = ["x"]
    if has_pre:
        inputs.append("pre_scale")
    if has_post:
        inputs.append("post_scale")
    if has_bias:
        inputs.append("bias")

    pre_code = """
        v0 *= float(pre_scale[col + 0u]);
        v1 *= float(pre_scale[col + 1u]);
        v2 *= float(pre_scale[col + 2u]);
        v3 *= float(pre_scale[col + 3u]);
    """ if has_pre else ""

    post_code = """
        v0 *= float(post_scale[col + 0u]);
        v1 *= float(post_scale[col + 1u]);
        v2 *= float(post_scale[col + 2u]);
        v3 *= float(post_scale[col + 3u]);
    """ if has_post else ""

    bias_code = """
        v0 += float(bias[col + 0u]);
        v1 += float(bias[col + 1u]);
        v2 += float(bias[col + 2u]);
        v3 += float(bias[col + 3u]);
    """ if has_bias else ""

    source = f"""
        uint lane = thread_position_in_threadgroup.x;
        uint block_idx = threadgroup_position_in_grid.x;
        uint row = threadgroup_position_in_grid.y;
        uint dim = uint(x_shape[1]);
        uint col = block_idx * 128u + lane * 4u;
        uint base = row * dim + col;

        float v0 = float(x[base + 0u]);
        float v1 = float(x[base + 1u]);
        float v2 = float(x[base + 2u]);
        float v3 = float(x[base + 3u]);
        {pre_code}
        fwht_128_simd(v0, v1, v2, v3, lane);
        {post_code}
        {bias_code}
        out[base + 0u] = T(v0);
        out[base + 1u] = T(v1);
        out[base + 2u] = T(v2);
        out[base + 3u] = T(v3);
    """

    name = f"exl3_had128_p{int(has_pre)}_q{int(has_post)}_b{int(has_bias)}"
    return mx.fast.metal_kernel(
        name=name,
        input_names=inputs,
        output_names=["out"],
        header=_EXL3_METAL_HEADER,
        source=source,
    )


def hadamard_128(
    x: mx.array,
    pre_scale: mx.array | None = None,
    post_scale: mx.array | None = None,
    bias: mx.array | None = None,
    out_dtype: mx.Dtype | None = None,
) -> mx.array:
    """Apply blockwise normalized 128-point Sylvester FWHT along last dimension."""
    orig_shape = x.shape
    dim = orig_shape[-1]
    if dim % HADAMARD_BLOCK_SIZE != 0:
        raise ValueError(f"Last dimension {dim} must be divisible by {HADAMARD_BLOCK_SIZE}")

    x2d = mx.contiguous(x.reshape(-1, dim))
    rows = x2d.shape[0]
    if rows == 0:
        return mx.zeros(orig_shape, dtype=out_dtype or x.dtype)

    num_blocks = dim // HADAMARD_BLOCK_SIZE
    dtype = out_dtype or x.dtype

    inputs = [x2d]
    if pre_scale is not None:
        inputs.append(mx.contiguous(pre_scale))
    if post_scale is not None:
        inputs.append(mx.contiguous(post_scale))
    if bias is not None:
        inputs.append(mx.contiguous(bias))

    kernel = _get_hadamard_kernel(
        pre_scale is not None, post_scale is not None, bias is not None
    )
    (out,) = kernel(
        inputs=inputs,
        template=[("T", dtype)],
        grid=(num_blocks * 32, rows, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(rows, dim)],
        output_dtypes=[dtype],
    )
    return out.reshape(orig_shape)


@lru_cache(maxsize=4)
def _get_hadamard_indexed_kernel(is_pre: bool, has_bias: bool):
    inputs = ["x", "scales", "indices"]
    if has_bias:
        inputs.append("bias")

    pre_code = """
        v0 *= float(scales[sbase + 0u]);
        v1 *= float(scales[sbase + 1u]);
        v2 *= float(scales[sbase + 2u]);
        v3 *= float(scales[sbase + 3u]);
    """ if is_pre else ""

    post_code = """
        v0 *= float(scales[sbase + 0u]);
        v1 *= float(scales[sbase + 1u]);
        v2 *= float(scales[sbase + 2u]);
        v3 *= float(scales[sbase + 3u]);
    """ if not is_pre else ""

    bias_code = """
        v0 += float(bias[sbase + 0u]);
        v1 += float(bias[sbase + 1u]);
        v2 += float(bias[sbase + 2u]);
        v3 += float(bias[sbase + 3u]);
    """ if has_bias else ""

    source = f"""
        uint lane = thread_position_in_threadgroup.x;
        uint block_idx = threadgroup_position_in_grid.x;
        uint row = threadgroup_position_in_grid.y;
        uint dim = uint(x_shape[1]);
        uint col = block_idx * 128u + lane * 4u;
        uint base = row * dim + col;
        uint expert = uint(indices[row]);
        uint sbase = expert * dim + col;

        float v0 = float(x[base + 0u]);
        float v1 = float(x[base + 1u]);
        float v2 = float(x[base + 2u]);
        float v3 = float(x[base + 3u]);
        {pre_code}
        fwht_128_simd(v0, v1, v2, v3, lane);
        {post_code}
        {bias_code}
        out[base + 0u] = T(v0);
        out[base + 1u] = T(v1);
        out[base + 2u] = T(v2);
        out[base + 3u] = T(v3);
    """

    name = f"exl3_had128_idx_pre{int(is_pre)}_b{int(has_bias)}"
    return mx.fast.metal_kernel(
        name=name,
        input_names=inputs,
        output_names=["out"],
        header=_EXL3_METAL_HEADER,
        source=source,
    )


def hadamard_128_indexed(
    x: mx.array,
    scale_table: mx.array,
    indices: mx.array,
    *,
    is_pre: bool = True,
    bias_table: mx.array | None = None,
    out_dtype: mx.Dtype | None = None,
) -> mx.array:
    """Apply 128-point FWHT where each row selects its scale vector from scale_table[indices[row]]."""
    orig_shape = x.shape
    dim = orig_shape[-1]
    if dim % HADAMARD_BLOCK_SIZE != 0:
        raise ValueError(f"Last dimension {dim} must be divisible by {HADAMARD_BLOCK_SIZE}")

    x2d = mx.contiguous(x.reshape(-1, dim))
    idx1d = mx.contiguous(indices.reshape(-1).astype(mx.uint32))
    rows = x2d.shape[0]
    if rows == 0:
        return mx.zeros(orig_shape, dtype=out_dtype or x.dtype)

    dtype = out_dtype or x.dtype
    inputs = [x2d, mx.contiguous(scale_table), idx1d]
    if bias_table is not None:
        inputs.append(mx.contiguous(bias_table))

    kernel = _get_hadamard_indexed_kernel(is_pre, bias_table is not None)
    (out,) = kernel(
        inputs=inputs,
        template=[("T", dtype)],
        grid=((dim // HADAMARD_BLOCK_SIZE) * 32, rows, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(rows, dim)],
        output_dtypes=[dtype],
    )
    return out.reshape(orig_shape)


# ---------------------------------------------------------------------------
# 2. Tiled Metal EXL3 Reconstruct (supports both standard & block-major layouts)
# ---------------------------------------------------------------------------

@lru_cache(maxsize=64)
def _get_reconstruct_kernel(bits: int, is_half: bool, cb: int, block_major: bool):
    nw = 4 * (2 * bits + 1) if is_half else 8 * bits
    is_half_str = "true" if is_half else "false"
    if block_major:
        tile_addr = """
            uint k_tiles_total = uint(trellis_shape[1]);
            uint n_block = n_tile >> 3;
            uint n_sub = n_tile & 7u;
            const device uint32_t* tile_ptr = trellis + ((n_block * k_tiles_total + k_tile) * 8u + n_sub) * NW;
        """
    else:
        tile_addr = """
            uint n_tiles_total = uint(trellis_shape[1]);
            const device uint32_t* tile_ptr = trellis + (k_tile * n_tiles_total + n_tile) * NW;
        """

    source = f"""
        constexpr int BITS = {bits};
        constexpr bool IS_HALF = {is_half_str};
        constexpr int CB = {cb};
        constexpr uint NW = {nw}u;

        uint lane = thread_position_in_threadgroup.x;
        uint n_local = threadgroup_position_in_grid.x;
        uint k_tile = threadgroup_position_in_grid.y;

        uint n_offset = uint(meta[0]);
        uint n_tiles_slice = uint(meta[1]);
        uint n_tile = n_offset + n_local;

        {tile_addr}
        Exl3LanePlan plan = make_lane_plan<BITS, IS_HALF>(lane);
        uint32_t win[8];
        exl3_extract_w8_dev<BITS, IS_HALF>(tile_ptr, plan, win);

        uint r0 = (lane & 3u) * 2u;
        uint c0 = lane >> 2;
        uint c1 = c0 + 8u;
        uint k_base = k_tile * 16u;
        uint n_base = n_local * 16u;
        uint out_cols = n_tiles_slice * 16u;

        out[(k_base + r0 + 0u) * out_cols + (n_base + c0)] = T(exl3_decode<CB>(win[0]));
        out[(k_base + r0 + 1u) * out_cols + (n_base + c0)] = T(exl3_decode<CB>(win[1]));
        out[(k_base + r0 + 8u) * out_cols + (n_base + c0)] = T(exl3_decode<CB>(win[2]));
        out[(k_base + r0 + 9u) * out_cols + (n_base + c0)] = T(exl3_decode<CB>(win[3]));
        out[(k_base + r0 + 0u) * out_cols + (n_base + c1)] = T(exl3_decode<CB>(win[4]));
        out[(k_base + r0 + 1u) * out_cols + (n_base + c1)] = T(exl3_decode<CB>(win[5]));
        out[(k_base + r0 + 8u) * out_cols + (n_base + c1)] = T(exl3_decode<CB>(win[6]));
        out[(k_base + r0 + 9u) * out_cols + (n_base + c1)] = T(exl3_decode<CB>(win[7]));
    """
    name = f"exl3_recon_b{bits}_h{int(is_half)}_cb{cb}_bm{int(block_major)}"
    return mx.fast.metal_kernel(
        name=name,
        input_names=["trellis", "meta"],
        output_names=["out"],
        header=_EXL3_METAL_HEADER,
        source=source,
    )


def exl3_reconstruct_rotated(
    trellis: mx.array,
    codebook: Codebook = Codebook.MUL1,
    *,
    n_tile_offset: int = 0,
    n_tiles_slice: int | None = None,
    out_dtype: mx.Dtype = mx.float16,
    block_major: bool = False,
) -> mx.array:
    """Reconstruct rotated-basis weight matrix slice W_hat of shape (in_features, n_slice)."""
    if block_major:
        if trellis.ndim != 4:
            raise ValueError(f"Expected 4D block-major trellis (N_blocks, K_tiles, 8, packed_u16), got {trellis.shape}")
        n_blocks, k_tiles, eight, packed_u16 = trellis.shape
        if eight != 8:
            raise ValueError(f"Expected dim 2 == 8, got {eight}")
        n_tiles_total = n_blocks * 8
    else:
        if trellis.ndim != 3:
            raise ValueError(f"Expected 3D trellis (K_tiles, N_tiles, packed_u16), got {trellis.shape}")
        k_tiles, n_tiles_total, packed_u16 = trellis.shape

    spec = bitrate_from_trellis_width(packed_u16)
    if spec.is_half and codebook != Codebook.MUL1:
        raise ValueError("Half-integer EXL3 bitrates require the mul1 codebook")

    if n_tiles_slice is None:
        n_tiles_slice = n_tiles_total - n_tile_offset
    if n_tile_offset < 0 or n_tile_offset + n_tiles_slice > n_tiles_total:
        raise ValueError(
            f"Slice [{n_tile_offset}, {n_tile_offset + n_tiles_slice}) out of range for N_tiles={n_tiles_total}"
        )

    trellis_u32 = mx.contiguous(trellis).view(mx.uint32)
    meta = mx.array([n_tile_offset, n_tiles_slice], dtype=mx.uint32)
    kernel = _get_reconstruct_kernel(spec.bits, spec.is_half, int(codebook), block_major)
    (out,) = kernel(
        inputs=[trellis_u32, meta],
        template=[("T", out_dtype)],
        grid=(n_tiles_slice * 32, k_tiles, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(k_tiles * 16, n_tiles_slice * 16)],
        output_dtypes=[out_dtype],
    )
    return out


# ---------------------------------------------------------------------------
# 3. Direct-cache Fused On-the-Fly Metal EXL3 GEMV (rotated basis)
# ---------------------------------------------------------------------------

@lru_cache(maxsize=32)
def _get_gemv_kernel(bits: int, is_half: bool, cb: int):
    nw = 4 * (2 * bits + 1) if is_half else 8 * bits
    is_half_str = "true" if is_half else "false"
    source = f"""
        constexpr int BITS = {bits};
        constexpr bool IS_HALF = {is_half_str};
        constexpr int CB = {cb};
        constexpr uint NW = {nw}u;
        constexpr uint WARPS = 4u;

        uint tid = thread_position_in_threadgroup.x;
        uint lane = tid & 31u;
        uint warp = tid >> 5;
        uint n_tile = threadgroup_position_in_grid.x;
        uint row = threadgroup_position_in_grid.y;

        uint k_tiles = uint(trellis_shape[0]);
        uint n_tiles = uint(trellis_shape[1]);
        uint in_dim = k_tiles * 16u;
        uint out_dim = n_tiles * 16u;

        Exl3LanePlan plan = make_lane_plan<BITS, IS_HALF>(lane);
        uint r0 = (lane & 3u) * 2u;
        uint c0 = lane >> 2;
        uint c1 = c0 + 8u;

        threadgroup float s_reduce[WARPS][16];

        float acc0 = 0.0f;
        float acc1 = 0.0f;
        uint x_row_base = row * in_dim;
        uint tile_stride = WARPS * n_tiles * NW;
        const device uint32_t* tile_ptr = trellis + (warp * n_tiles + n_tile) * NW;

        for (uint k_tile = warp; k_tile < k_tiles; k_tile += WARPS, tile_ptr += tile_stride) {{
            uint32_t win[8];
            exl3_extract_w8_dev<BITS, IS_HALF>(tile_ptr, plan, win);

            uint k_base = x_row_base + k_tile * 16u;
            float x0 = float(x[k_base + r0 + 0u]);
            float x1 = float(x[k_base + r0 + 1u]);
            float x2 = float(x[k_base + r0 + 8u]);
            float x3 = float(x[k_base + r0 + 9u]);

            acc0 = fma(float(exl3_decode<CB>(win[0])), x0, acc0);
            acc0 = fma(float(exl3_decode<CB>(win[1])), x1, acc0);
            acc0 = fma(float(exl3_decode<CB>(win[2])), x2, acc0);
            acc0 = fma(float(exl3_decode<CB>(win[3])), x3, acc0);

            acc1 = fma(float(exl3_decode<CB>(win[4])), x0, acc1);
            acc1 = fma(float(exl3_decode<CB>(win[5])), x1, acc1);
            acc1 = fma(float(exl3_decode<CB>(win[6])), x2, acc1);
            acc1 = fma(float(exl3_decode<CB>(win[7])), x3, acc1);
        }}

        acc0 += simd_shuffle_xor(acc0, 1);
        acc0 += simd_shuffle_xor(acc0, 2);
        acc1 += simd_shuffle_xor(acc1, 1);
        acc1 += simd_shuffle_xor(acc1, 2);

        if ((lane & 3u) == 0u) {{
            s_reduce[warp][c0] = acc0;
            s_reduce[warp][c1] = acc1;
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < 16u) {{
            float total = s_reduce[0][tid] + s_reduce[1][tid] + s_reduce[2][tid] + s_reduce[3][tid];
            out[row * out_dim + n_tile * 16u + tid] = T(total);
        }}
    """
    name = f"exl3_gemv_b{bits}_h{int(is_half)}_cb{cb}"
    return mx.fast.metal_kernel(
        name=name,
        input_names=["x", "trellis"],
        output_names=["out"],
        header=_EXL3_METAL_HEADER,
        source=source,
    )


def exl3_gemv(
    x_h: mx.array,
    trellis: mx.array,
    codebook: Codebook = Codebook.MUL1,
    out_dtype: mx.Dtype | None = None,
) -> mx.array:
    """Compute y_h = x_h @ W_hat directly from packed EXL3 trellis with zero weight unpacking."""
    orig_shape = x_h.shape
    k_tiles, n_tiles, packed_u16 = trellis.shape
    in_features = k_tiles * 16
    out_features = n_tiles * 16
    if orig_shape[-1] != in_features:
        raise ValueError(f"Expected input last dim {in_features}, got {orig_shape[-1]}")

    spec = bitrate_from_trellis_width(packed_u16)
    if spec.is_half and codebook != Codebook.MUL1:
        raise ValueError("Half-integer EXL3 bitrates require the mul1 codebook")

    x2d = mx.contiguous(x_h.reshape(-1, in_features))
    rows = x2d.shape[0]
    dtype = out_dtype or x_h.dtype
    if rows == 0:
        return mx.zeros((*orig_shape[:-1], out_features), dtype=dtype)

    trellis_u32 = mx.contiguous(trellis).view(mx.uint32)
    kernel = _get_gemv_kernel(spec.bits, spec.is_half, int(codebook))
    (out,) = kernel(
        inputs=[x2d, trellis_u32],
        template=[("T", dtype)],
        grid=(n_tiles * 128, rows, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(rows, out_features)],
        output_dtypes=[dtype],
    )
    return out.reshape(*orig_shape[:-1], out_features)


# ---------------------------------------------------------------------------
# 4. High-bandwidth Fused Metal EXL3 GEMV + Post-Hadamard + svh + bias
#    Block-major sequential DRAM streaming + adaptive K_PAR (1, 2, or 4)
# ---------------------------------------------------------------------------

@lru_cache(maxsize=256)
def _get_gemv_post_had_kernel(
    bits: int,
    is_half: bool,
    cb: int,
    has_bias: bool,
    block_major: bool,
    k_par: int,
    u_step: int,
):
    nw = 4 * (2 * bits + 1) if is_half else 8 * bits
    is_half_str = "true" if is_half else "false"
    inputs = ["x", "trellis", "svh"]
    if has_bias:
        inputs.append("bias")

    bias_code = """
            v0 += float(bias[col + 0u]);
            v1 += float(bias[col + 1u]);
            v2 += float(bias[col + 2u]);
            v3 += float(bias[col + 3u]);
    """ if has_bias else ""

    if block_major:
        # trellis_u32 shape: [N_blocks, K_tiles, 8, NW] -> contiguous K streaming!
        setup_ptr = """
        uint n_blocks = uint(trellis_shape[0]);
        uint k_tiles = uint(trellis_shape[1]);
        uint out_dim = n_blocks * 128u;
        uint tile_stride = uint(K_PAR) * 8u * NW;
        const device uint32_t* tile_ptr = trellis + ((n_block * k_tiles + k_part) * 8u + sub_n) * NW;
        """
    else:
        setup_ptr = """
        uint k_tiles = uint(trellis_shape[0]);
        uint n_tiles = uint(trellis_shape[1]);
        uint out_dim = n_tiles * 16u;
        uint n_tile = n_block * 8u + sub_n;
        uint tile_stride = uint(K_PAR) * n_tiles * NW;
        const device uint32_t* tile_ptr = trellis + (k_part * n_tiles + n_tile) * NW;
        """

    if k_par == 1:
        reduce_code = """
        if ((lane & 3u) == 0u) {
            s_out[sub_n * 16u + c0] = acc0;
            s_out[sub_n * 16u + c1] = acc1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        """
        s_out_decl = "threadgroup float s_out[128];"
        load_v = """
            float v0 = s_out[lane * 4u + 0u];
            float v1 = s_out[lane * 4u + 1u];
            float v2 = s_out[lane * 4u + 2u];
            float v3 = s_out[lane * 4u + 3u];
        """
    else:
        s_out_decl = f"threadgroup float s_out[{k_par}][128];"
        reduce_code = """
        if ((lane & 3u) == 0u) {
            s_out[k_part][sub_n * 16u + c0] = acc0;
            s_out[k_part][sub_n * 16u + c1] = acc1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        """
        sum_terms = " + ".join(f"s_out[{kp}][lane * 4u + {{j}}u]" for kp in range(k_par))
        load_v = f"""
            float v0 = {sum_terms.format(j=0)};
            float v1 = {sum_terms.format(j=1)};
            float v2 = {sum_terms.format(j=2)};
            float v3 = {sum_terms.format(j=3)};
        """

    if cb == 2:
        loop_code = f"""
        float2 x_sum = float2(0.0f);
        for (uint k_tile = k_part; k_tile < k_tiles; k_tile += {u_step}u * K_PAR) {{
            #pragma unroll
            for (uint u = 0u; u < {u_step}u; ++u, tile_ptr += tile_stride) {{
                uint32_t win[8];
                exl3_extract_w8_dev<BITS, IS_HALF>(tile_ptr, plan, win);
                uint k_base = x_row_base + (k_tile + u * K_PAR) * 16u + r0;
                float2 x01 = float2(load_half2(x + k_base));
                float2 x23 = float2(load_half2(x + k_base + 8u));
                x_sum += x01 + x23;
                acc0_v = fma(float2(exl3_mul1_raw_2(win[0], win[1])), x01, acc0_v);
                acc0_v = fma(float2(exl3_mul1_raw_2(win[2], win[3])), x23, acc0_v);
                acc1_v = fma(float2(exl3_mul1_raw_2(win[4], win[5])), x01, acc1_v);
                acc1_v = fma(float2(exl3_mul1_raw_2(win[6], win[7])), x23, acc1_v);
            }}
        }}
        float xs = x_sum.x + x_sum.y;
        float acc0 = (acc0_v.x + acc0_v.y) * 6.9296875f + xs * (-10.3828125f);
        float acc1 = (acc1_v.x + acc1_v.y) * 6.9296875f + xs * (-10.3828125f);
        """
    else:
        loop_code = f"""
        for (uint k_tile = k_part; k_tile < k_tiles; k_tile += {u_step}u * K_PAR) {{
            half2 hacc0 = half2(0.0h);
            half2 hacc1 = half2(0.0h);
            #pragma unroll
            for (uint u = 0u; u < {u_step}u; ++u, tile_ptr += tile_stride) {{
                uint32_t win[8];
                exl3_extract_w8_dev<BITS, IS_HALF>(tile_ptr, plan, win);
                uint k_base = x_row_base + (k_tile + u * K_PAR) * 16u + r0;
                half2 x01 = load_half2(x + k_base);
                half2 x23 = load_half2(x + k_base + 8u);
                hacc0 = fma(exl3_decode_2<CB>(win[0], win[1]), x01, hacc0);
                hacc0 = fma(exl3_decode_2<CB>(win[2], win[3]), x23, hacc0);
                hacc1 = fma(exl3_decode_2<CB>(win[4], win[5]), x01, hacc1);
                hacc1 = fma(exl3_decode_2<CB>(win[6], win[7]), x23, hacc1);
            }}
            acc0_v += float2(hacc0);
            acc1_v += float2(hacc1);
        }}
        float acc0 = acc0_v.x + acc0_v.y;
        float acc1 = acc1_v.x + acc1_v.y;
        """

    source = f"""
        constexpr int BITS = {bits};
        constexpr bool IS_HALF = {is_half_str};
        constexpr int CB = {cb};
        constexpr uint NW = {nw}u;
        constexpr uint K_PAR = {k_par}u;

        uint tid = thread_position_in_threadgroup.x;
        uint lane = tid & 31u;
        uint warp = tid >> 5;
        uint sub_n = warp & 7u;      // 0..7 -> 8 adjacent 16-col tiles (128 cols)
        uint k_part = warp >> 3;     // 0..K_PAR-1
        uint n_block = threadgroup_position_in_grid.x;
        uint row = threadgroup_position_in_grid.y;

        {setup_ptr}
        uint in_dim = k_tiles * 16u;

        Exl3LanePlan plan = make_lane_plan<BITS, IS_HALF>(lane);
        uint r0 = (lane & 3u) * 2u;
        uint c0 = lane >> 2;
        uint c1 = c0 + 8u;

        {s_out_decl}

        float2 acc0_v = float2(0.0f);
        float2 acc1_v = float2(0.0f);
        uint x_row_base = row * in_dim;

        {loop_code}

        acc0 += simd_shuffle_xor(acc0, 1);
        acc0 += simd_shuffle_xor(acc0, 2);
        acc1 += simd_shuffle_xor(acc1, 1);
        acc1 += simd_shuffle_xor(acc1, 2);

        {reduce_code}

        if (tid < 32u) {{
            {load_v}
            fwht_128_simd(v0, v1, v2, v3, lane);

            uint col = n_block * 128u + lane * 4u;
            v0 *= float(svh[col + 0u]);
            v1 *= float(svh[col + 1u]);
            v2 *= float(svh[col + 2u]);
            v3 *= float(svh[col + 3u]);
            {bias_code}

            uint out_base = row * out_dim + col;
            out[out_base + 0u] = T(v0);
            out[out_base + 1u] = T(v1);
            out[out_base + 2u] = T(v2);
            out[out_base + 3u] = T(v3);
        }}
    """
    name = f"exl3_gemv_ph_b{bits}_h{int(is_half)}_cb{cb}_bi{int(has_bias)}_bm{int(block_major)}_kp{k_par}_u{u_step}"
    return mx.fast.metal_kernel(
        name=name,
        input_names=inputs,
        output_names=["out"],
        header=_EXL3_METAL_HEADER,
        source=source,
    )


@lru_cache(maxsize=256)
def _get_gemv_splitk_s1_kernel(
    bits: int,
    is_half: bool,
    cb: int,
    split_k: int,
    u_step: int,
):
    nw = 4 * (2 * bits + 1) if is_half else 8 * bits
    is_half_str = "true" if is_half else "false"
    if cb == 2:
        loop_code = f"""
        float2 x_sum = float2(0.0f);
        for (uint k_tile = k_start; k_tile < k_end; k_tile += {u_step}u) {{
            #pragma unroll
            for (uint u = 0u; u < {u_step}u; ++u, tile_ptr += 8u * NW) {{
                uint32_t win[8];
                exl3_extract_w8_dev<BITS, IS_HALF>(tile_ptr, plan, win);
                uint k_base = x_row_base + (k_tile + u) * 16u + r0;
                float2 x01 = float2(load_half2(x + k_base));
                float2 x23 = float2(load_half2(x + k_base + 8u));
                x_sum += x01 + x23;
                acc0_v = fma(float2(exl3_mul1_raw_2(win[0], win[1])), x01, acc0_v);
                acc0_v = fma(float2(exl3_mul1_raw_2(win[2], win[3])), x23, acc0_v);
                acc1_v = fma(float2(exl3_mul1_raw_2(win[4], win[5])), x01, acc1_v);
                acc1_v = fma(float2(exl3_mul1_raw_2(win[6], win[7])), x23, acc1_v);
            }}
        }}
        float xs = x_sum.x + x_sum.y;
        float acc0 = (acc0_v.x + acc0_v.y) * 6.9296875f + xs * (-10.3828125f);
        float acc1 = (acc1_v.x + acc1_v.y) * 6.9296875f + xs * (-10.3828125f);
        """
    else:
        loop_code = f"""
        for (uint k_tile = k_start; k_tile < k_end; k_tile += {u_step}u) {{
            half2 hacc0 = half2(0.0h);
            half2 hacc1 = half2(0.0h);
            #pragma unroll
            for (uint u = 0u; u < {u_step}u; ++u, tile_ptr += 8u * NW) {{
                uint32_t win[8];
                exl3_extract_w8_dev<BITS, IS_HALF>(tile_ptr, plan, win);
                uint k_base = x_row_base + (k_tile + u) * 16u + r0;
                half2 x01 = load_half2(x + k_base);
                half2 x23 = load_half2(x + k_base + 8u);
                hacc0 = fma(exl3_decode_2<CB>(win[0], win[1]), x01, hacc0);
                hacc0 = fma(exl3_decode_2<CB>(win[2], win[3]), x23, hacc0);
                hacc1 = fma(exl3_decode_2<CB>(win[4], win[5]), x01, hacc1);
                hacc1 = fma(exl3_decode_2<CB>(win[6], win[7]), x23, hacc1);
            }}
            acc0_v += float2(hacc0);
            acc1_v += float2(hacc1);
        }}
        float acc0 = acc0_v.x + acc0_v.y;
        float acc1 = acc1_v.x + acc1_v.y;
        """

    source = f"""
        constexpr int BITS = {bits};
        constexpr bool IS_HALF = {is_half_str};
        constexpr int CB = {cb};
        constexpr uint NW = {nw}u;
        constexpr uint SPLIT_K = {split_k}u;

        uint tid = thread_position_in_threadgroup.x;
        uint lane = tid & 31u;
        uint sub_n = tid >> 5;
        uint n_block = threadgroup_position_in_grid.x;
        uint k_part = threadgroup_position_in_grid.y;
        uint row = threadgroup_position_in_grid.z;

        uint n_blocks = uint(trellis_shape[0]);
        uint k_tiles = uint(trellis_shape[1]);
        uint in_dim = k_tiles * 16u;
        uint out_dim = n_blocks * 128u;

        uint k_per = k_tiles / SPLIT_K;
        uint k_start = k_part * k_per;
        uint k_end = k_start + k_per;

        Exl3LanePlan plan = make_lane_plan<BITS, IS_HALF>(lane);
        uint r0 = (lane & 3u) * 2u;
        uint c0 = lane >> 2;
        uint c1 = c0 + 8u;

        float2 acc0_v = float2(0.0f);
        float2 acc1_v = float2(0.0f);
        uint x_row_base = row * in_dim;
        const device uint32_t* tile_ptr = trellis + ((n_block * k_tiles + k_start) * 8u + sub_n) * NW;

        {loop_code}

        acc0 += simd_shuffle_xor(acc0, 1);
        acc0 += simd_shuffle_xor(acc0, 2);
        acc1 += simd_shuffle_xor(acc1, 1);
        acc1 += simd_shuffle_xor(acc1, 2);

        if ((lane & 3u) == 0u) {{
            uint p_base = (row * SPLIT_K + k_part) * out_dim + n_block * 128u + sub_n * 16u;
            partials[p_base + c0] = acc0;
            partials[p_base + c1] = acc1;
        }}
    """
    return mx.fast.metal_kernel(
        name=f"exl3_gemv_sk1_b{bits}_h{int(is_half)}_cb{cb}_sk{split_k}_u{u_step}",
        input_names=["x", "trellis"],
        output_names=["partials"],
        header=_EXL3_METAL_HEADER,
        source=source,
    )


@lru_cache(maxsize=32)
def _get_gemv_splitk_s2_kernel(split_k: int, has_bias: bool):
    inputs = ["partials", "svh"]
    if has_bias:
        inputs.append("bias")
    bias_code = """
        v0 += float(bias[col + 0u]);
        v1 += float(bias[col + 1u]);
        v2 += float(bias[col + 2u]);
        v3 += float(bias[col + 3u]);
    """ if has_bias else ""
    source = f"""
        constexpr uint SPLIT_K = {split_k}u;
        uint lane = thread_position_in_threadgroup.x;
        uint n_block = threadgroup_position_in_grid.x;
        uint row = threadgroup_position_in_grid.y;
        uint out_dim = uint(partials_shape[2]);
        uint col = n_block * 128u + lane * 4u;

        float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
        #pragma unroll
        for (uint kp = 0u; kp < SPLIT_K; ++kp) {{
            uint pb = (row * SPLIT_K + kp) * out_dim + col;
            v0 += partials[pb + 0u];
            v1 += partials[pb + 1u];
            v2 += partials[pb + 2u];
            v3 += partials[pb + 3u];
        }}
        fwht_128_simd(v0, v1, v2, v3, lane);
        v0 *= float(svh[col + 0u]);
        v1 *= float(svh[col + 1u]);
        v2 *= float(svh[col + 2u]);
        v3 *= float(svh[col + 3u]);
        {bias_code}
        uint ob = row * out_dim + col;
        out[ob + 0u] = T(v0);
        out[ob + 1u] = T(v1);
        out[ob + 2u] = T(v2);
        out[ob + 3u] = T(v3);
    """
    return mx.fast.metal_kernel(
        name=f"exl3_gemv_sk2_sk{split_k}_bi{int(has_bias)}",
        input_names=inputs,
        output_names=["out"],
        header=_EXL3_METAL_HEADER,
        source=source,
    )


@lru_cache(maxsize=256)
def _get_gemv_multirow_post_had_kernel(
    bits: int,
    is_half: bool,
    cb: int,
    has_bias: bool,
    m_rows: int,
    k_par: int,
    u_step: int,
):
    """Multi-row block-major EXL3 GEMV (M=2..4): decodes each weight tile ONCE for all M rows!"""
    nw = 4 * (2 * bits + 1) if is_half else 8 * bits
    is_half_str = "true" if is_half else "false"
    inputs = ["x", "trellis", "svh"]
    if has_bias:
        inputs.append("bias")

    bias_code = """
            v0 += float(bias[col + 0u]);
            v1 += float(bias[col + 1u]);
            v2 += float(bias[col + 2u]);
            v3 += float(bias[col + 3u]);
    """ if has_bias else ""

    if cb == 2:
        fma_lines = "\n".join(
            f"""
                float2 x01_{r} = float2(load_half2(x + {r}u * in_dim + k_base));
                float2 x23_{r} = float2(load_half2(x + {r}u * in_dim + k_base + 8u));
                xsum[{r}] += x01_{r} + x23_{r};
                acc0[{r}] = fma(w01, x01_{r}, acc0[{r}]);
                acc0[{r}] = fma(w23, x23_{r}, acc0[{r}]);
                acc1[{r}] = fma(w45, x01_{r}, acc1[{r}]);
                acc1[{r}] = fma(w67, x23_{r}, acc1[{r}]);
            """
            for r in range(m_rows)
        )
        loop_code = f"""
        float2 xsum[{m_rows}];
        #pragma unroll
        for (uint r = 0u; r < {m_rows}u; ++r) xsum[r] = float2(0.0f);
        for (uint k_tile = k_part; k_tile < k_tiles; k_tile += {u_step}u * K_PAR) {{
            #pragma unroll
            for (uint u = 0u; u < {u_step}u; ++u, tile_ptr += tile_stride) {{
                uint32_t win[8];
                exl3_extract_w8_dev<BITS, IS_HALF>(tile_ptr, plan, win);
                float2 w01 = float2(exl3_mul1_raw_2(win[0], win[1]));
                float2 w23 = float2(exl3_mul1_raw_2(win[2], win[3]));
                float2 w45 = float2(exl3_mul1_raw_2(win[4], win[5]));
                float2 w67 = float2(exl3_mul1_raw_2(win[6], win[7]));
                uint k_base = (k_tile + u * K_PAR) * 16u + r0;
                {fma_lines}
            }}
        }}
        float a0[{m_rows}], a1[{m_rows}];
        #pragma unroll
        for (uint r = 0u; r < {m_rows}u; ++r) {{
            float xs = xsum[r].x + xsum[r].y;
            a0[r] = (acc0[r].x + acc0[r].y) * 6.9296875f + xs * (-10.3828125f);
            a1[r] = (acc1[r].x + acc1[r].y) * 6.9296875f + xs * (-10.3828125f);
        }}
        """
    else:
        fma_lines = "\n".join(
            f"""
                float2 x01_{r} = float2(load_half2(x + {r}u * in_dim + k_base));
                float2 x23_{r} = float2(load_half2(x + {r}u * in_dim + k_base + 8u));
                acc0[{r}] = fma(w01, x01_{r}, acc0[{r}]);
                acc0[{r}] = fma(w23, x23_{r}, acc0[{r}]);
                acc1[{r}] = fma(w45, x01_{r}, acc1[{r}]);
                acc1[{r}] = fma(w67, x23_{r}, acc1[{r}]);
            """
            for r in range(m_rows)
        )
        loop_code = f"""
        for (uint k_tile = k_part; k_tile < k_tiles; k_tile += {u_step}u * K_PAR) {{
            #pragma unroll
            for (uint u = 0u; u < {u_step}u; ++u, tile_ptr += tile_stride) {{
                uint32_t win[8];
                exl3_extract_w8_dev<BITS, IS_HALF>(tile_ptr, plan, win);
                float2 w01 = float2(exl3_decode_2<CB>(win[0], win[1]));
                float2 w23 = float2(exl3_decode_2<CB>(win[2], win[3]));
                float2 w45 = float2(exl3_decode_2<CB>(win[4], win[5]));
                float2 w67 = float2(exl3_decode_2<CB>(win[6], win[7]));
                uint k_base = (k_tile + u * K_PAR) * 16u + r0;
                {fma_lines}
            }}
        }}
        float a0[{m_rows}], a1[{m_rows}];
        #pragma unroll
        for (uint r = 0u; r < {m_rows}u; ++r) {{
            a0[r] = acc0[r].x + acc0[r].y;
            a1[r] = acc1[r].x + acc1[r].y;
        }}
        """

    source = f"""
        constexpr int BITS = {bits};
        constexpr bool IS_HALF = {is_half_str};
        constexpr int CB = {cb};
        constexpr uint NW = {nw}u;
        constexpr uint K_PAR = {k_par}u;
        constexpr uint M_ROWS = {m_rows}u;

        uint tid = thread_position_in_threadgroup.x;
        uint lane = tid & 31u;
        uint warp = tid >> 5;
        uint sub_n = warp & 7u;
        uint k_part = warp >> 3;
        uint n_block = threadgroup_position_in_grid.x;

        uint n_blocks = uint(trellis_shape[0]);
        uint k_tiles = uint(trellis_shape[1]);
        uint in_dim = k_tiles * 16u;
        uint out_dim = n_blocks * 128u;
        uint tile_stride = K_PAR * 8u * NW;
        const device uint32_t* tile_ptr = trellis + ((n_block * k_tiles + k_part) * 8u + sub_n) * NW;

        Exl3LanePlan plan = make_lane_plan<BITS, IS_HALF>(lane);
        uint r0 = (lane & 3u) * 2u;
        uint c0 = lane >> 2;
        uint c1 = c0 + 8u;

        threadgroup float s_out[M_ROWS][K_PAR][128];
        float2 acc0[M_ROWS], acc1[M_ROWS];
        #pragma unroll
        for (uint r = 0u; r < M_ROWS; ++r) {{
            acc0[r] = float2(0.0f);
            acc1[r] = float2(0.0f);
        }}

        {loop_code}

        #pragma unroll
        for (uint r = 0u; r < M_ROWS; ++r) {{
            a0[r] += simd_shuffle_xor(a0[r], 1);
            a0[r] += simd_shuffle_xor(a0[r], 2);
            a1[r] += simd_shuffle_xor(a1[r], 1);
            a1[r] += simd_shuffle_xor(a1[r], 2);
            if ((lane & 3u) == 0u) {{
                s_out[r][k_part][sub_n * 16u + c0] = a0[r];
                s_out[r][k_part][sub_n * 16u + c1] = a1[r];
            }}
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // First M_ROWS warps execute post-Hadamard + svh + bias in PARALLEL (1 warp per row!)
        if (warp < M_ROWS) {{
            uint r = warp;
            float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
            #pragma unroll
            for (uint kp = 0u; kp < K_PAR; ++kp) {{
                v0 += s_out[r][kp][lane * 4u + 0u];
                v1 += s_out[r][kp][lane * 4u + 1u];
                v2 += s_out[r][kp][lane * 4u + 2u];
                v3 += s_out[r][kp][lane * 4u + 3u];
            }}
            fwht_128_simd(v0, v1, v2, v3, lane);
            uint col = n_block * 128u + lane * 4u;
            v0 *= float(svh[col + 0u]);
            v1 *= float(svh[col + 1u]);
            v2 *= float(svh[col + 2u]);
            v3 *= float(svh[col + 3u]);
            {bias_code}
            uint ob = r * out_dim + col;
            out[ob + 0u] = T(v0);
            out[ob + 1u] = T(v1);
            out[ob + 2u] = T(v2);
            out[ob + 3u] = T(v3);
        }}
    """
    return mx.fast.metal_kernel(
        name=f"exl3_gemv_mr_b{bits}_h{int(is_half)}_cb{cb}_bi{int(has_bias)}_m{m_rows}_kp{k_par}_u{u_step}",
        input_names=inputs,
        output_names=["out"],
        header=_EXL3_METAL_HEADER,
        source=source,
    )


def exl3_gemv_post_had(
    x_h: mx.array,
    trellis: mx.array,
    svh: mx.array,
    codebook: Codebook = Codebook.MUL1,
    bias: mx.array | None = None,
    out_dtype: mx.Dtype | None = None,
    *,
    block_major: bool = False,
) -> mx.array:
    """Fused (x_h @ W_hat) @ H128 * svh + bias in Metal (auto Multi-Row M=2..4 & Split-K)."""
    orig_shape = x_h.shape
    if block_major:
        n_blocks, k_tiles, _, packed_u16 = trellis.shape
        out_features = n_blocks * 128
    else:
        k_tiles, n_tiles, packed_u16 = trellis.shape
        out_features = n_tiles * 16
        if out_features % HADAMARD_BLOCK_SIZE != 0:
            raise ValueError(f"out_features={out_features} must be divisible by {HADAMARD_BLOCK_SIZE}")
        n_blocks = out_features // HADAMARD_BLOCK_SIZE

    in_features = k_tiles * 16
    spec = bitrate_from_trellis_width(packed_u16)
    if spec.is_half and codebook != Codebook.MUL1:
        raise ValueError("Half-integer EXL3 bitrates require the mul1 codebook")

    x2d = mx.contiguous(x_h.reshape(-1, in_features))
    rows = x2d.shape[0]
    dtype = out_dtype or x_h.dtype
    if rows == 0:
        return mx.zeros((*orig_shape[:-1], out_features), dtype=dtype)

    trellis_u32 = mx.contiguous(trellis).view(mx.uint32)

    # Multi-row GEMV (M=2..4): decodes each EXL3 weight ONCE in registers across all M rows (~2.5x faster!)
    if block_major and 2 <= rows <= 4:
        k_par = 2 if (n_blocks <= 32 and k_tiles >= 16 and k_tiles % 2 == 0) else 1
        u_step = 2 if k_tiles % (2 * k_par) == 0 else 1
        tg_threads = 256 * k_par
        mr_inputs = [x2d, trellis_u32, mx.contiguous(svh)]
        if bias is not None:
            mr_inputs.append(mx.contiguous(bias))
        mr_kernel = _get_gemv_multirow_post_had_kernel(
            spec.bits, spec.is_half, int(codebook), bias is not None, rows, k_par, u_step
        )
        (out,) = mr_kernel(
            inputs=mr_inputs,
            template=[("T", dtype)],
            grid=(n_blocks * tg_threads, 1, 1),
            threadgroup=(tg_threads, 1, 1),
            output_shapes=[(rows, out_features)],
            output_dtypes=[dtype],
        )
        return out.reshape(*orig_shape[:-1], out_features)

    # Split-K saturates all 40+ GPU cores on narrow-N, deep-K projections (e.g. o_proj 8192/16384->4096)
    if block_major and rows == 1 and n_blocks <= 32 and k_tiles >= 256:
        split_k = 8 if (k_tiles >= 512 and k_tiles % 8 == 0) else (4 if k_tiles % 4 == 0 else 0)
        if split_k > 0:
            k_per = k_tiles // split_k
            u_step = 4 if k_per % 4 == 0 else (2 if k_per % 2 == 0 else 1)
            k1 = _get_gemv_splitk_s1_kernel(spec.bits, spec.is_half, int(codebook), split_k, u_step)
            (partials,) = k1(
                inputs=[x2d, trellis_u32],
                template=[("T", dtype)],
                grid=(n_blocks * 256, split_k, rows),
                threadgroup=(256, 1, 1),
                output_shapes=[(rows, split_k, out_features)],
                output_dtypes=[mx.float32],
            )
            k2 = _get_gemv_splitk_s2_kernel(split_k, bias is not None)
            s2_inputs = [partials, mx.contiguous(svh)]
            if bias is not None:
                s2_inputs.append(mx.contiguous(bias))
            (out,) = k2(
                inputs=s2_inputs,
                template=[("T", dtype)],
                grid=(n_blocks * 32, rows, 1),
                threadgroup=(32, 1, 1),
                output_shapes=[(rows, out_features)],
                output_dtypes=[dtype],
            )
            return out.reshape(*orig_shape[:-1], out_features)

    # Choose K_PAR to maximize Apple Silicon GPU occupancy on narrow N projections
    total_blocks = n_blocks * rows
    if total_blocks <= 32 and k_tiles >= 16:
        k_par = 4
    elif total_blocks <= 96 and k_tiles >= 8:
        k_par = 2
    else:
        k_par = 1

    u_step = 4 if (k_par < 4 and k_tiles % (4 * k_par) == 0) else (2 if k_tiles % (2 * k_par) == 0 else 1)

    inputs = [x2d, trellis_u32, mx.contiguous(svh)]
    if bias is not None:
        inputs.append(mx.contiguous(bias))

    tg_threads = 256 * k_par
    kernel = _get_gemv_post_had_kernel(
        spec.bits, spec.is_half, int(codebook), bias is not None, block_major, k_par, u_step
    )
    (out,) = kernel(
        inputs=inputs,
        template=[("T", dtype)],
        grid=(n_blocks * tg_threads, rows, 1),
        threadgroup=(tg_threads, 1, 1),
        output_shapes=[(rows, out_features)],
        output_dtypes=[dtype],
    )
    return out.reshape(*orig_shape[:-1], out_features)


# ---------------------------------------------------------------------------
# 5. Fused On-the-Fly Metal EXL3 MoE GEMV + Post-Hadamard + svh + bias
# ---------------------------------------------------------------------------

@lru_cache(maxsize=256)
def _get_moe_gemv_post_had_kernel(
    bits: int,
    is_half: bool,
    cb: int,
    has_bias: bool,
    block_major: bool,
    k_par: int,
    u_step: int,
):
    nw = 4 * (2 * bits + 1) if is_half else 8 * bits
    is_half_str = "true" if is_half else "false"
    inputs = ["x", "trellis", "svh", "indices"]
    if has_bias:
        inputs.append("bias")

    bias_code = """
            v0 += float(bias[sbase + 0u]);
            v1 += float(bias[sbase + 1u]);
            v2 += float(bias[sbase + 2u]);
            v3 += float(bias[sbase + 3u]);
    """ if has_bias else ""

    if block_major:
        # trellis_u32 shape: [E, N_blocks, K_tiles, 8, NW]
        setup_ptr = """
        uint n_blocks = uint(trellis_shape[1]);
        uint k_tiles = uint(trellis_shape[2]);
        uint out_dim = n_blocks * 128u;
        uint tile_stride = uint(K_PAR) * 8u * NW;
        const device uint32_t* tile_ptr = trellis + (((expert * n_blocks + n_block) * k_tiles + k_part) * 8u + sub_n) * NW;
        """
    else:
        setup_ptr = """
        uint k_tiles = uint(trellis_shape[1]);
        uint n_tiles = uint(trellis_shape[2]);
        uint out_dim = n_tiles * 16u;
        uint n_tile = n_block * 8u + sub_n;
        uint tile_stride = uint(K_PAR) * n_tiles * NW;
        const device uint32_t* tile_ptr = trellis + ((expert * k_tiles + k_part) * n_tiles + n_tile) * NW;
        """

    if k_par == 1:
        s_out_decl = "threadgroup float s_out[128];"
        reduce_code = """
        if ((lane & 3u) == 0u) {
            s_out[sub_n * 16u + c0] = acc0;
            s_out[sub_n * 16u + c1] = acc1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        """
        load_v = """
            float v0 = s_out[lane * 4u + 0u];
            float v1 = s_out[lane * 4u + 1u];
            float v2 = s_out[lane * 4u + 2u];
            float v3 = s_out[lane * 4u + 3u];
        """
    else:
        s_out_decl = f"threadgroup float s_out[{k_par}][128];"
        reduce_code = """
        if ((lane & 3u) == 0u) {
            s_out[k_part][sub_n * 16u + c0] = acc0;
            s_out[k_part][sub_n * 16u + c1] = acc1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        """
        sum_terms = " + ".join(f"s_out[{kp}][lane * 4u + {{j}}u]" for kp in range(k_par))
        load_v = f"""
            float v0 = {sum_terms.format(j=0)};
            float v1 = {sum_terms.format(j=1)};
            float v2 = {sum_terms.format(j=2)};
            float v3 = {sum_terms.format(j=3)};
        """

    if cb == 2:
        loop_code = f"""
        float2 x_sum = float2(0.0f);
        for (uint k_tile = k_part; k_tile < k_tiles; k_tile += {u_step}u * K_PAR) {{
            #pragma unroll
            for (uint u = 0u; u < {u_step}u; ++u, tile_ptr += tile_stride) {{
                uint32_t win[8];
                exl3_extract_w8_dev<BITS, IS_HALF>(tile_ptr, plan, win);
                uint k_base = x_row_base + (k_tile + u * K_PAR) * 16u + r0;
                float2 x01 = float2(load_half2(x + k_base));
                float2 x23 = float2(load_half2(x + k_base + 8u));
                x_sum += x01 + x23;
                acc0_v = fma(float2(exl3_mul1_raw_2(win[0], win[1])), x01, acc0_v);
                acc0_v = fma(float2(exl3_mul1_raw_2(win[2], win[3])), x23, acc0_v);
                acc1_v = fma(float2(exl3_mul1_raw_2(win[4], win[5])), x01, acc1_v);
                acc1_v = fma(float2(exl3_mul1_raw_2(win[6], win[7])), x23, acc1_v);
            }}
        }}
        float xs = x_sum.x + x_sum.y;
        float acc0 = (acc0_v.x + acc0_v.y) * 6.9296875f + xs * (-10.3828125f);
        float acc1 = (acc1_v.x + acc1_v.y) * 6.9296875f + xs * (-10.3828125f);
        """
    else:
        loop_code = f"""
        for (uint k_tile = k_part; k_tile < k_tiles; k_tile += {u_step}u * K_PAR) {{
            half2 hacc0 = half2(0.0h);
            half2 hacc1 = half2(0.0h);
            #pragma unroll
            for (uint u = 0u; u < {u_step}u; ++u, tile_ptr += tile_stride) {{
                uint32_t win[8];
                exl3_extract_w8_dev<BITS, IS_HALF>(tile_ptr, plan, win);
                uint k_base = x_row_base + (k_tile + u * K_PAR) * 16u + r0;
                half2 x01 = load_half2(x + k_base);
                half2 x23 = load_half2(x + k_base + 8u);
                hacc0 = fma(exl3_decode_2<CB>(win[0], win[1]), x01, hacc0);
                hacc0 = fma(exl3_decode_2<CB>(win[2], win[3]), x23, hacc0);
                hacc1 = fma(exl3_decode_2<CB>(win[4], win[5]), x01, hacc1);
                hacc1 = fma(exl3_decode_2<CB>(win[6], win[7]), x23, hacc1);
            }}
            acc0_v += float2(hacc0);
            acc1_v += float2(hacc1);
        }}
        float acc0 = acc0_v.x + acc0_v.y;
        float acc1 = acc1_v.x + acc1_v.y;
        """

    source = f"""
        constexpr int BITS = {bits};
        constexpr bool IS_HALF = {is_half_str};
        constexpr int CB = {cb};
        constexpr uint NW = {nw}u;
        constexpr uint K_PAR = {k_par}u;

        uint tid = thread_position_in_threadgroup.x;
        uint lane = tid & 31u;
        uint warp = tid >> 5;
        uint sub_n = warp & 7u;
        uint k_part = warp >> 3;
        uint n_block = threadgroup_position_in_grid.x;
        uint slot = threadgroup_position_in_grid.y;

        uint expert = uint(indices[slot]);
        {setup_ptr}
        uint in_dim = k_tiles * 16u;

        Exl3LanePlan plan = make_lane_plan<BITS, IS_HALF>(lane);
        uint r0 = (lane & 3u) * 2u;
        uint c0 = lane >> 2;
        uint c1 = c0 + 8u;

        {s_out_decl}

        float2 acc0_v = float2(0.0f);
        float2 acc1_v = float2(0.0f);
        uint x_row_base = slot * in_dim;

        {loop_code}

        acc0 += simd_shuffle_xor(acc0, 1);
        acc0 += simd_shuffle_xor(acc0, 2);
        acc1 += simd_shuffle_xor(acc1, 1);
        acc1 += simd_shuffle_xor(acc1, 2);

        {reduce_code}

        if (tid < 32u) {{
            {load_v}
            fwht_128_simd(v0, v1, v2, v3, lane);

            uint col = n_block * 128u + lane * 4u;
            uint sbase = expert * out_dim + col;
            v0 *= float(svh[sbase + 0u]);
            v1 *= float(svh[sbase + 1u]);
            v2 *= float(svh[sbase + 2u]);
            v3 *= float(svh[sbase + 3u]);
            {bias_code}

            uint out_base = slot * out_dim + col;
            out[out_base + 0u] = T(v0);
            out[out_base + 1u] = T(v1);
            out[out_base + 2u] = T(v2);
            out[out_base + 3u] = T(v3);
        }}
    """
    name = f"exl3_moe_gemv_ph_b{bits}_h{int(is_half)}_cb{cb}_bi{int(has_bias)}_bm{int(block_major)}_kp{k_par}_u{u_step}"
    return mx.fast.metal_kernel(
        name=name,
        input_names=inputs,
        output_names=["out"],
        header=_EXL3_METAL_HEADER,
        source=source,
    )


@lru_cache(maxsize=8)
def _get_moe_dedup_plan_kernel(max_m: int):
    source = f"""
        constexpr uint MAX_M = {max_m}u;
        uint tid = thread_position_in_threadgroup.x;
        uint S = uint(indices_shape[0]);

        threadgroup uint s_exp[32];
        if (tid < S) {{
            s_exp[tid] = uint(indices[tid]);
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {{
            uint n_uniq = 0u;
            uint u_exp[32];
            uint u_cnt[32];
            uint u_map[32 * MAX_M];
            for (uint i = 0u; i < S; ++i) {{
                uint e = s_exp[i];
                int found = -1;
                for (uint u = 0u; u < n_uniq; ++u) {{
                    if (u_exp[u] == e) {{
                        found = int(u);
                        break;
                    }}
                }}
                if (found >= 0) {{
                    uint u = uint(found);
                    uint c = u_cnt[u];
                    if (c < MAX_M) {{
                        u_map[u * MAX_M + c] = i;
                        u_cnt[u] = c + 1u;
                    }}
                }} else {{
                    u_exp[n_uniq] = e;
                    u_cnt[n_uniq] = 1u;
                    u_map[n_uniq * MAX_M + 0u] = i;
                    n_uniq++;
                }}
            }}
            for (uint u = 0u; u < S; ++u) {{
                if (u < n_uniq) {{
                    uniq_expert[u] = u_exp[u];
                    slot_counts[u] = u_cnt[u];
                    for (uint r = 0u; r < MAX_M; ++r) {{
                        slot_map[u * MAX_M + r] = (r < u_cnt[u]) ? u_map[u * MAX_M + r] : 0u;
                    }}
                }} else {{
                    uniq_expert[u] = 0u;
                    slot_counts[u] = 0u;
                    for (uint r = 0u; r < MAX_M; ++r) {{
                        slot_map[u * MAX_M + r] = 0u;
                    }}
                }}
            }}
        }}
    """
    return mx.fast.metal_kernel(
        name=f"exl3_moe_dedup_plan_m{max_m}",
        input_names=["indices"],
        output_names=["uniq_expert", "slot_counts", "slot_map"],
        source=source,
    )


def moe_build_dedup_plan(
    indices: mx.array,
    max_m: int,
) -> tuple[mx.array, mx.array, mx.array]:
    """Build GPU-side expert deduplication plan for M=2..4 MoE routing (zero CPU-GPU sync)."""
    idx1d = mx.contiguous(indices.reshape(-1).astype(mx.uint32))
    slots = idx1d.shape[0]
    if slots > 32 or not (2 <= max_m <= 4):
        raise ValueError(f"moe_build_dedup_plan requires 2<=max_m<=4 and slots<=32, got max_m={max_m}, slots={slots}")
    kernel = _get_moe_dedup_plan_kernel(max_m)
    uniq_expert, slot_counts, slot_map = kernel(
        inputs=[idx1d],
        grid=(32, 1, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(slots,), (slots,), (slots, max_m)],
        output_dtypes=[mx.uint32, mx.uint32, mx.uint32],
    )
    return uniq_expert, slot_counts, slot_map


@lru_cache(maxsize=128)
def _get_moe_gemv_post_had_dedup_kernel(
    bits: int,
    is_half: bool,
    cb: int,
    has_bias: bool,
    max_m: int,
    u_step: int,
):
    nw = 4 * (2 * bits + 1) if is_half else 8 * bits
    is_half_str = "true" if is_half else "false"

    def _make_row_loop(n_rows: int) -> str:
        if cb == 2:
            init = "\n".join(
                f"            float2 a0_{r} = float2(0.0f), a1_{r} = float2(0.0f), xs_{r} = float2(0.0f);"
                for r in range(n_rows)
            )
            load_x = "\n".join(
                f"""                    uint kb_{r} = s_slot[{r}] * in_dim + (k_tile + u) * 16u + r0;
                    float2 x01_{r} = float2(load_half2(x_h + kb_{r}));
                    float2 x23_{r} = float2(load_half2(x_h + kb_{r} + 8u));
                    xs_{r} += x01_{r} + x23_{r};"""
                for r in range(n_rows)
            )
            fma_01 = "\n".join(f"                    a0_{r} = fma(wv, x01_{r}, a0_{r});" for r in range(n_rows))
            fma_23 = "\n".join(f"                    a0_{r} = fma(wv, x23_{r}, a0_{r});" for r in range(n_rows))
            fma_45 = "\n".join(f"                    a1_{r} = fma(wv, x01_{r}, a1_{r});" for r in range(n_rows))
            fma_67 = "\n".join(f"                    a1_{r} = fma(wv, x23_{r}, a1_{r});" for r in range(n_rows))
            store = "\n".join(
                f"""            {{
                float xs = xs_{r}.x + xs_{r}.y;
                float v0 = (a0_{r}.x + a0_{r}.y) * 6.9296875f + xs * (-10.3828125f);
                float v1 = (a1_{r}.x + a1_{r}.y) * 6.9296875f + xs * (-10.3828125f);
                v0 += simd_shuffle_xor(v0, 1); v0 += simd_shuffle_xor(v0, 2);
                v1 += simd_shuffle_xor(v1, 1); v1 += simd_shuffle_xor(v1, 2);
                if ((lane & 3u) == 0u) {{
                    s_out[{r}][sub_n * 16u + c0] = v0;
                    s_out[{r}][sub_n * 16u + c1] = v1;
                }}
            }}"""
                for r in range(n_rows)
            )
            return f"""
{init}
            for (uint k_tile = 0u; k_tile < k_tiles; k_tile += {u_step}u) {{
                #pragma unroll
                for (uint u = 0u; u < {u_step}u; ++u, ptr += 8u * NW) {{
                    uint32_t w[8];
                    exl3_extract_w8_dev<BITS, IS_HALF>(ptr, plan, w);
{load_x}
                    float2 wv = float2(exl3_mul1_raw_2(w[0], w[1]));
{fma_01}
                    wv = float2(exl3_mul1_raw_2(w[2], w[3]));
{fma_23}
                    wv = float2(exl3_mul1_raw_2(w[4], w[5]));
{fma_45}
                    wv = float2(exl3_mul1_raw_2(w[6], w[7]));
{fma_67}
                }}
            }}
{store}
            """
        init = "\n".join(
            f"            float2 a0_{r} = float2(0.0f), a1_{r} = float2(0.0f);"
            for r in range(n_rows)
        )
        init_h = "\n".join(
            f"                half2 h0_{r} = half2(0.0h), h1_{r} = half2(0.0h);"
            for r in range(n_rows)
        )
        inner = "\n".join(
            f"""                    {{
                        uint kb = s_slot[{r}] * in_dim + (k_tile + u) * 16u + r0;
                        half2 x01 = load_half2(x_h + kb);
                        half2 x23 = load_half2(x_h + kb + 8u);
                        h0_{r} = fma(w01, x01, h0_{r});
                        h0_{r} = fma(w23, x23, h0_{r});
                        h1_{r} = fma(w45, x01, h1_{r});
                        h1_{r} = fma(w67, x23, h1_{r});
                    }}"""
            for r in range(n_rows)
        )
        flush_h = "\n".join(
            f"                a0_{r} += float2(h0_{r}); a1_{r} += float2(h1_{r});"
            for r in range(n_rows)
        )
        store = "\n".join(
            f"""            {{
                float v0 = a0_{r}.x + a0_{r}.y;
                float v1 = a1_{r}.x + a1_{r}.y;
                v0 += simd_shuffle_xor(v0, 1); v0 += simd_shuffle_xor(v0, 2);
                v1 += simd_shuffle_xor(v1, 1); v1 += simd_shuffle_xor(v1, 2);
                if ((lane & 3u) == 0u) {{
                    s_out[{r}][sub_n * 16u + c0] = v0;
                    s_out[{r}][sub_n * 16u + c1] = v1;
                }}
            }}"""
            for r in range(n_rows)
        )
        return f"""
{init}
            for (uint k_tile = 0u; k_tile < k_tiles; k_tile += {u_step}u) {{
{init_h}
                #pragma unroll
                for (uint u = 0u; u < {u_step}u; ++u, ptr += 8u * NW) {{
                    uint32_t w[8];
                    exl3_extract_w8_dev<BITS, IS_HALF>(ptr, plan, w);
                    half2 w01 = exl3_decode_2<CB>(w[0], w[1]);
                    half2 w23 = exl3_decode_2<CB>(w[2], w[3]);
                    half2 w45 = exl3_decode_2<CB>(w[4], w[5]);
                    half2 w67 = exl3_decode_2<CB>(w[6], w[7]);
{inner}
                }}
{flush_h}
            }}
{store}
        """

    branches = [f"        if (cnt == 1u) {{{_make_row_loop(1)}}}"]
    for m_i in range(2, max_m + 1):
        branches.append(f"        else if (cnt == {m_i}u) {{{_make_row_loop(m_i)}}}")
    dispatch_code = "\n".join(branches)

    bias_code = """
            v0 += float(bias[sbase + 0u]);
            v1 += float(bias[sbase + 1u]);
            v2 += float(bias[sbase + 2u]);
            v3 += float(bias[sbase + 3u]);
    """ if has_bias else ""

    inputs = ["x_h", "trellis", "svh", "uniq_expert", "slot_counts", "slot_map"]
    if has_bias:
        inputs.append("bias")

    source = f"""
        constexpr int BITS = {bits};
        constexpr bool IS_HALF = {is_half_str};
        constexpr int CB = {cb};
        constexpr uint NW = {nw}u;
        constexpr uint MAX_M = {max_m}u;

        uint u_idx = threadgroup_position_in_grid.y;
        uint cnt = slot_counts[u_idx];
        if (cnt == 0u) return;

        uint tid = thread_position_in_threadgroup.x;
        uint lane = tid & 31u;
        uint sub_n = tid >> 5;
        uint n_block = threadgroup_position_in_grid.x;

        uint expert = uniq_expert[u_idx];
        uint n_blocks = uint(trellis_shape[1]);
        uint k_tiles = uint(trellis_shape[2]);
        uint in_dim = k_tiles * 16u;
        uint out_dim = n_blocks * 128u;

        uint s_slot[MAX_M];
        #pragma unroll
        for (uint r = 0u; r < MAX_M; ++r) {{
            s_slot[r] = slot_map[u_idx * MAX_M + r];
        }}

        Exl3LanePlan plan = make_lane_plan<BITS, IS_HALF>(lane);
        uint r0 = (lane & 3u) * 2u;
        uint c0 = lane >> 2;
        uint c1 = c0 + 8u;

        threadgroup float s_out[MAX_M][128];
        const device uint32_t* ptr = trellis + ((expert * n_blocks + n_block) * k_tiles * 8u + sub_n) * NW;

{dispatch_code}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Parallel warps 0..cnt-1 run post-Hadamard + svh + bias epilogue for each shared slot!
        if (sub_n < cnt) {{
            float v0 = s_out[sub_n][lane * 4u + 0u];
            float v1 = s_out[sub_n][lane * 4u + 1u];
            float v2 = s_out[sub_n][lane * 4u + 2u];
            float v3 = s_out[sub_n][lane * 4u + 3u];
            fwht_128_simd(v0, v1, v2, v3, lane);

            uint col = n_block * 128u + lane * 4u;
            uint sbase = expert * out_dim + col;
            v0 *= float(svh[sbase + 0u]);
            v1 *= float(svh[sbase + 1u]);
            v2 *= float(svh[sbase + 2u]);
            v3 *= float(svh[sbase + 3u]);
            {bias_code}

            uint out_base = s_slot[sub_n] * out_dim + col;
            out[out_base + 0u] = T(v0);
            out[out_base + 1u] = T(v1);
            out[out_base + 2u] = T(v2);
            out[out_base + 3u] = T(v3);
        }}
    """
    return mx.fast.metal_kernel(
        name=f"exl3_moe_gemv_dd_b{bits}_h{int(is_half)}_cb{cb}_bi{int(has_bias)}_m{max_m}_u{u_step}",
        input_names=inputs,
        output_names=["out"],
        header=_EXL3_METAL_HEADER,
        source=source,
    )


def exl3_moe_gemv_post_had(
    x_h: mx.array,
    trellis: mx.array,
    svh: mx.array,
    indices: mx.array,
    codebook: Codebook = Codebook.MUL1,
    bias: mx.array | None = None,
    out_dtype: mx.Dtype | None = None,
    *,
    block_major: bool = False,
    dedup_plan: tuple[mx.array, mx.array, mx.array] | None = None,
) -> mx.array:
    """Fused MoE (x_h @ W_hat[e]) @ H128 * svh[e] + bias[e] in a single Metal dispatch."""
    if block_major:
        if trellis.ndim != 5:
            raise ValueError(f"Expected 5D block-major MoE trellis, got {trellis.shape}")
        _, n_blocks, k_tiles, _, packed_u16 = trellis.shape
        out_features = n_blocks * 128
    else:
        if trellis.ndim != 4:
            raise ValueError(f"Expected 4D MoE trellis (E, K_tiles, N_tiles, packed_u16), got {trellis.shape}")
        _, k_tiles, n_tiles, packed_u16 = trellis.shape
        out_features = n_tiles * 16
        n_blocks = out_features // HADAMARD_BLOCK_SIZE

    in_features = k_tiles * 16
    spec = bitrate_from_trellis_width(packed_u16)
    if spec.is_half and codebook != Codebook.MUL1:
        raise ValueError("Half-integer EXL3 bitrates require the mul1 codebook")

    x2d = mx.contiguous(x_h.reshape(-1, in_features))
    slots = x2d.shape[0]
    dtype = out_dtype or x_h.dtype
    if slots == 0:
        return mx.zeros((0, out_features), dtype=dtype)

    if block_major and dedup_plan is not None:
        uniq_expert, slot_counts, slot_map = dedup_plan
        max_m = slot_map.shape[1]
        u_step = 4 if k_tiles % 4 == 0 else (2 if k_tiles % 2 == 0 else 1)
        trellis_u32 = mx.contiguous(trellis).view(mx.uint32)
        inputs = [x2d, trellis_u32, mx.contiguous(svh), uniq_expert, slot_counts, slot_map]
        if bias is not None:
            inputs.append(mx.contiguous(bias))
        kernel = _get_moe_gemv_post_had_dedup_kernel(
            spec.bits, spec.is_half, int(codebook), bias is not None, max_m, u_step
        )
        (out,) = kernel(
            inputs=inputs,
            template=[("T", dtype)],
            grid=(n_blocks * 256, slots, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(slots, out_features)],
            output_dtypes=[dtype],
        )
        return out

    idx1d = mx.contiguous(indices.reshape(-1).astype(mx.uint32))

    total_blocks = n_blocks * slots
    if total_blocks <= 32 and k_tiles >= 16:
        k_par = 4
    elif total_blocks <= 96 and k_tiles >= 8:
        k_par = 2
    else:
        k_par = 1

    u_step = 4 if (k_par < 4 and k_tiles % (4 * k_par) == 0) else (2 if k_tiles % (2 * k_par) == 0 else 1)

    trellis_u32 = mx.contiguous(trellis).view(mx.uint32)
    inputs = [x2d, trellis_u32, mx.contiguous(svh), idx1d]
    if bias is not None:
        inputs.append(mx.contiguous(bias))

    tg_threads = 256 * k_par
    kernel = _get_moe_gemv_post_had_kernel(
        spec.bits, spec.is_half, int(codebook), bias is not None, block_major, k_par, u_step
    )
    (out,) = kernel(
        inputs=inputs,
        template=[("T", dtype)],
        grid=(n_blocks * tg_threads, slots, 1),
        threadgroup=(tg_threads, 1, 1),
        output_shapes=[(slots, out_features)],
        output_dtypes=[dtype],
    )
    return out


@lru_cache(maxsize=64)
def _get_moe_down_weighted_sum_kernel(
    bits: int,
    is_half: bool,
    cb: int,
    top_k: int,
    e_groups: int,
    u_step: int,
    has_shared: bool,
    has_bias: bool,
):
    """Fused block-major MoE down_proj + post-Hadamard-128 + routing weighted sum (+ optional gated shared add)."""
    nw = 4 * (2 * bits + 1) if is_half else 8 * bits
    is_half_str = "true" if is_half else "false"
    inputs = ["x", "trellis", "svh", "indices", "weights"]
    if has_shared:
        inputs.extend(["shared", "shared_gate"])
    if has_bias:
        inputs.append("bias")

    if cb == 2:
        loop_code = f"""
            float2 acc0_v = float2(0.0f), acc1_v = float2(0.0f), x_sum = float2(0.0f);
            for (uint k_tile = 0u; k_tile < k_tiles; k_tile += {u_step}u) {{
                #pragma unroll
                for (uint u = 0u; u < {u_step}u; ++u, tile_ptr += 8u * NW) {{
                    uint32_t win[8];
                    exl3_extract_w8_dev<BITS, IS_HALF>(tile_ptr, plan, win);
                    uint k_base = x_row_base + (k_tile + u) * 16u + r0;
                    float2 x01 = float2(load_half2(x + k_base));
                    float2 x23 = float2(load_half2(x + k_base + 8u));
                    x_sum += x01 + x23;
                    acc0_v = fma(float2(exl3_mul1_raw_2(win[0], win[1])), x01, acc0_v);
                    acc0_v = fma(float2(exl3_mul1_raw_2(win[2], win[3])), x23, acc0_v);
                    acc1_v = fma(float2(exl3_mul1_raw_2(win[4], win[5])), x01, acc1_v);
                    acc1_v = fma(float2(exl3_mul1_raw_2(win[6], win[7])), x23, acc1_v);
                }}
            }}
            float xs = x_sum.x + x_sum.y;
            float acc0 = (acc0_v.x + acc0_v.y) * 6.9296875f + xs * (-10.3828125f);
            float acc1 = (acc1_v.x + acc1_v.y) * 6.9296875f + xs * (-10.3828125f);
        """
    else:
        loop_code = f"""
            float2 acc0_v = float2(0.0f), acc1_v = float2(0.0f);
            for (uint k_tile = 0u; k_tile < k_tiles; k_tile += {u_step}u) {{
                half2 hacc0 = half2(0.0h), hacc1 = half2(0.0h);
                #pragma unroll
                for (uint u = 0u; u < {u_step}u; ++u, tile_ptr += 8u * NW) {{
                    uint32_t win[8];
                    exl3_extract_w8_dev<BITS, IS_HALF>(tile_ptr, plan, win);
                    uint k_base = x_row_base + (k_tile + u) * 16u + r0;
                    half2 x01 = load_half2(x + k_base);
                    half2 x23 = load_half2(x + k_base + 8u);
                    hacc0 = fma(exl3_decode_2<CB>(win[0], win[1]), x01, hacc0);
                    hacc0 = fma(exl3_decode_2<CB>(win[2], win[3]), x23, hacc0);
                    hacc1 = fma(exl3_decode_2<CB>(win[4], win[5]), x01, hacc1);
                    hacc1 = fma(exl3_decode_2<CB>(win[6], win[7]), x23, hacc1);
                }}
                acc0_v += float2(hacc0);
                acc1_v += float2(hacc1);
            }}
            float acc0 = acc0_v.x + acc0_v.y;
            float acc1 = acc1_v.x + acc1_v.y;
        """

    bias_code = (
        """
                    v0 += float(bias[sbase + 0u]);
                    v1 += float(bias[sbase + 1u]);
                    v2 += float(bias[sbase + 2u]);
                    v3 += float(bias[sbase + 3u]);
        """
        if has_bias
        else ""
    )

    sum_eg_0 = " + ".join(f"s_sum[{eg}][lane * 4u + 0u]" for eg in range(e_groups))
    sum_eg_1 = " + ".join(f"s_sum[{eg}][lane * 4u + 1u]" for eg in range(e_groups))
    sum_eg_2 = " + ".join(f"s_sum[{eg}][lane * 4u + 2u]" for eg in range(e_groups))
    sum_eg_3 = " + ".join(f"s_sum[{eg}][lane * 4u + 3u]" for eg in range(e_groups))

    shared_code = (
        """
            float sg = 1.0f / (1.0f + exp(-float(shared_gate[row_m])));
            r0 = fma(sg, float(shared[ob + 0u]), r0);
            r1 = fma(sg, float(shared[ob + 1u]), r1);
            r2 = fma(sg, float(shared[ob + 2u]), r2);
            r3 = fma(sg, float(shared[ob + 3u]), r3);
        """
        if has_shared
        else ""
    )

    source = f"""
        constexpr int BITS = {bits};
        constexpr bool IS_HALF = {is_half_str};
        constexpr int CB = {cb};
        constexpr uint NW = {nw}u;
        constexpr uint TOP_K = {top_k}u;
        constexpr uint E_GRPS = {e_groups}u;

        uint tid = thread_position_in_threadgroup.x;
        uint e_grp = tid >> 8;             // 0..E_GRPS-1
        uint local_tid = tid & 255u;       // 0..255
        uint lane = local_tid & 31u;       // 0..31
        uint sub_n = local_tid >> 5;       // 0..7
        uint n_block = threadgroup_position_in_grid.x;
        uint row_m = threadgroup_position_in_grid.y;

        uint n_blocks = uint(trellis_shape[1]);
        uint k_tiles = uint(trellis_shape[2]);
        uint in_dim = k_tiles * 16u;
        uint out_dim = n_blocks * 128u;
        uint col = n_block * 128u + lane * 4u;

        Exl3LanePlan plan = make_lane_plan<BITS, IS_HALF>(lane);
        uint r0 = (lane & 3u) * 2u;
        uint c0 = lane >> 2;
        uint c1 = c0 + 8u;

        threadgroup float s_out[E_GRPS][128];
        threadgroup float s_sum[E_GRPS][128];

        float sum0 = 0.0f, sum1 = 0.0f, sum2 = 0.0f, sum3 = 0.0f;

        for (uint ek = e_grp; ek < TOP_K; ek += E_GRPS) {{
            uint slot = row_m * TOP_K + ek;
            uint expert = uint(indices[slot]);
            uint x_row_base = slot * in_dim;
            const device uint32_t* tile_ptr = trellis + (((expert * n_blocks + n_block) * k_tiles * 8u) + sub_n) * NW;

            {loop_code}

            acc0 += simd_shuffle_xor(acc0, 1);
            acc0 += simd_shuffle_xor(acc0, 2);
            acc1 += simd_shuffle_xor(acc1, 1);
            acc1 += simd_shuffle_xor(acc1, 2);

            if ((lane & 3u) == 0u) {{
                s_out[e_grp][sub_n * 16u + c0] = acc0;
                s_out[e_grp][sub_n * 16u + c1] = acc1;
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (sub_n == 0u) {{
                float v0 = s_out[e_grp][lane * 4u + 0u];
                float v1 = s_out[e_grp][lane * 4u + 1u];
                float v2 = s_out[e_grp][lane * 4u + 2u];
                float v3 = s_out[e_grp][lane * 4u + 3u];
                fwht_128_simd(v0, v1, v2, v3, lane);

                uint sbase = expert * out_dim + col;
                v0 *= float(svh[sbase + 0u]);
                v1 *= float(svh[sbase + 1u]);
                v2 *= float(svh[sbase + 2u]);
                v3 *= float(svh[sbase + 3u]);
                {bias_code}

                float w_e = float(weights[slot]);
                sum0 = fma(v0, w_e, sum0);
                sum1 = fma(v1, w_e, sum1);
                sum2 = fma(v2, w_e, sum2);
                sum3 = fma(v3, w_e, sum3);
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }}

        if (sub_n == 0u) {{
            s_sum[e_grp][lane * 4u + 0u] = sum0;
            s_sum[e_grp][lane * 4u + 1u] = sum1;
            s_sum[e_grp][lane * 4u + 2u] = sum2;
            s_sum[e_grp][lane * 4u + 3u] = sum3;
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < 32u) {{
            float r0 = {sum_eg_0};
            float r1 = {sum_eg_1};
            float r2 = {sum_eg_2};
            float r3 = {sum_eg_3};
            uint ob = row_m * out_dim + col;
            {shared_code}
            out[ob + 0u] = T(r0);
            out[ob + 1u] = T(r1);
            out[ob + 2u] = T(r2);
            out[ob + 3u] = T(r3);
        }}
    """
    return mx.fast.metal_kernel(
        name=f"exl3_moe_down_wsum_b{bits}_h{int(is_half)}_cb{cb}_tk{top_k}_eg{e_groups}_u{u_step}_sh{int(has_shared)}_bi{int(has_bias)}",
        input_names=inputs,
        output_names=["out"],
        header=_EXL3_METAL_HEADER,
        source=source,
    )


def exl3_moe_down_weighted_sum(
    x_h: mx.array,
    trellis: mx.array,
    svh: mx.array,
    indices: mx.array,
    weights: mx.array,
    codebook: Codebook = Codebook.MUL1,
    *,
    shared: mx.array | None = None,
    shared_gate: mx.array | None = None,
    bias: mx.array | None = None,
    out_dtype: mx.Dtype | None = None,
    spec: Any = None,
    n_blocks: int | None = None,
    k_tiles: int | None = None,
) -> mx.array:
    """Fused block-major MoE down_proj + post-Hadamard + weighted sum (+ gated shared expert add)."""
    if spec is None or n_blocks is None or k_tiles is None:
        _, n_blocks, k_tiles, _, packed_u16 = trellis.shape
        spec = bitrate_from_trellis_width(packed_u16)
    out_features = n_blocks * 128
    in_features = k_tiles * 16
    dtype = out_dtype or x_h.dtype

    top_k = indices.shape[-1]
    rows = indices.size // top_k
    x2d = x_h.reshape(rows * top_k, in_features)
    idx1d = indices.reshape(rows * top_k)
    if idx1d.dtype != mx.uint32:
        idx1d = idx1d.astype(mx.uint32)
    w1d = weights.reshape(rows * top_k)
    trellis_u32 = trellis.view(mx.uint32) if trellis.dtype != mx.uint32 else trellis

    e_groups = 2 if (rows == 1 and top_k >= 2) else 1
    u_step = 4 if k_tiles % 4 == 0 else (2 if k_tiles % 2 == 0 else 1)
    has_shared = shared is not None and shared_gate is not None
    inputs = [x2d, trellis_u32, svh, idx1d, w1d]
    if has_shared:
        assert shared is not None and shared_gate is not None
        inputs.append(mx.contiguous(shared.reshape(rows, out_features)))
        inputs.append(mx.contiguous(shared_gate.reshape(rows)))
    if bias is not None:
        inputs.append(bias)

    tg_threads = 256 * e_groups
    kernel = _get_moe_down_weighted_sum_kernel(
        spec.bits, spec.is_half, int(codebook), top_k, e_groups, u_step, has_shared, bias is not None
    )
    (out,) = kernel(
        inputs=inputs,
        template=[("T", dtype)],
        grid=(n_blocks * tg_threads, rows, 1),
        threadgroup=(tg_threads, 1, 1),
        output_shapes=[(rows, out_features)],
        output_dtypes=[dtype],
    )
    return out
# ---------------------------------------------------------------------------

def exl3_linear_forward(
    x: mx.array,
    trellis: mx.array,
    suh: mx.array,
    svh: mx.array,
    codebook: Codebook = Codebook.MUL1,
    bias: mx.array | None = None,
    *,
    gemv_threshold: int = 8,
    prefill_chunk_n: int = 4096,
    block_major: bool = False,
) -> mx.array:
    """Full EXL3 linear projection: y = (((x * suh) @ H128) @ W_hat) @ H128 * svh + bias."""
    orig_shape = x.shape
    if block_major:
        n_blocks, k_tiles, _, _ = trellis.shape
        n_tiles = n_blocks * 8
    else:
        k_tiles, n_tiles, _ = trellis.shape

    in_features = k_tiles * 16
    out_features = n_tiles * 16
    x2d = x.reshape(-1, in_features)
    rows = x2d.shape[0]

    xh = hadamard_128(x2d, pre_scale=suh)

    if rows <= gemv_threshold:
        y = exl3_gemv_post_had(
            xh,
            trellis,
            svh,
            codebook=codebook,
            bias=bias,
            out_dtype=x.dtype,
            block_major=block_major,
        )
        return y.reshape(*orig_shape[:-1], out_features)

    chunk_tiles = max(8, (prefill_chunk_n // 16 // 8) * 8)
    if n_tiles <= chunk_tiles:
        w_hat = exl3_reconstruct_rotated(
            trellis, codebook=codebook, out_dtype=x.dtype, block_major=block_major
        )
        yh = xh @ w_hat
    else:
        parts = []
        for n_off in range(0, n_tiles, chunk_tiles):
            n_cnt = min(chunk_tiles, n_tiles - n_off)
            w_chunk = exl3_reconstruct_rotated(
                trellis,
                codebook=codebook,
                n_tile_offset=n_off,
                n_tiles_slice=n_cnt,
                out_dtype=x.dtype,
                block_major=block_major,
            )
            parts.append(xh @ w_chunk)
        yh = mx.concatenate(parts, axis=-1)

    y = hadamard_128(yh, post_scale=svh, bias=bias, out_dtype=x.dtype)
    return y.reshape(*orig_shape[:-1], out_features)


# ---------------------------------------------------------------------------
# 7. Fused MoE Pipeline:
#    Step 1: `hadamard_128_dual_broadcast_indexed` (reads x ONCE, zero copy!)
#    Step 2: `exl3_moe_gate_up_swiglu_prehad` (fuses gate + up + Clamped SwiGLU
#            + down_proj pre-Hadamard into ONE Metal dispatch!)
# ---------------------------------------------------------------------------

@lru_cache(maxsize=2)
def _get_hadamard_dual_broadcast_kernel():
    source = """
        uint lane = thread_position_in_threadgroup.x;
        uint block_idx = threadgroup_position_in_grid.x;
        uint slot = threadgroup_position_in_grid.y;

        uint dim = uint(x_shape[1]);
        uint top_k = uint(indices_shape[1]);
        uint tok = slot / top_k;
        uint expert = uint(indices[slot]);

        uint col = block_idx * 128u + lane * 4u;
        uint xbase = tok * dim + col;
        uint sbase = expert * dim + col;
        uint obase = slot * dim + col;

        float x0 = float(x[xbase + 0u]);
        float x1 = float(x[xbase + 1u]);
        float x2 = float(x[xbase + 2u]);
        float x3 = float(x[xbase + 3u]);

        // Gate pre-Hadamard
        float g0 = x0 * float(suh_gate[sbase + 0u]);
        float g1 = x1 * float(suh_gate[sbase + 1u]);
        float g2 = x2 * float(suh_gate[sbase + 2u]);
        float g3 = x3 * float(suh_gate[sbase + 3u]);
        fwht_128_simd(g0, g1, g2, g3, lane);
        out_gate[obase + 0u] = T(g0);
        out_gate[obase + 1u] = T(g1);
        out_gate[obase + 2u] = T(g2);
        out_gate[obase + 3u] = T(g3);

        // Up pre-Hadamard
        float u0 = x0 * float(suh_up[sbase + 0u]);
        float u1 = x1 * float(suh_up[sbase + 1u]);
        float u2 = x2 * float(suh_up[sbase + 2u]);
        float u3 = x3 * float(suh_up[sbase + 3u]);
        fwht_128_simd(u0, u1, u2, u3, lane);
        out_up[obase + 0u] = T(u0);
        out_up[obase + 1u] = T(u1);
        out_up[obase + 2u] = T(u2);
        out_up[obase + 3u] = T(u3);
    """
    return mx.fast.metal_kernel(
        name="exl3_had128_dual_bcast_idx",
        input_names=["x", "suh_gate", "suh_up", "indices"],
        output_names=["out_gate", "out_up"],
        header=_EXL3_METAL_HEADER,
        source=source,
    )


def hadamard_128_dual_broadcast_indexed(
    x: mx.array,
    suh_gate: mx.array,
    suh_up: mx.array,
    indices: mx.array,
) -> tuple[mx.array, mx.array]:
    """Compute pre-Hadamarded (xh_gate, xh_up) directly from (N_tok, K) without copying x."""
    dim = x.shape[-1]
    x2d = mx.contiguous(x.reshape(-1, dim))
    n_tok = x2d.shape[0]
    top_k = indices.shape[-1]
    idx2d = mx.contiguous(indices.reshape(n_tok, top_k).astype(mx.uint32))
    slots = n_tok * top_k
    kernel = _get_hadamard_dual_broadcast_kernel()
    xh_g, xh_u = kernel(
        inputs=[x2d, mx.contiguous(suh_gate), mx.contiguous(suh_up), idx2d],
        template=[("T", x.dtype)],
        grid=((dim // HADAMARD_BLOCK_SIZE) * 32, slots, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(slots, dim), (slots, dim)],
        output_dtypes=[x.dtype, x.dtype],
    )
    return xh_g, xh_u


@lru_cache(maxsize=64)
def _get_moe_gate_up_swiglu_prehad_kernel(
    bits: int,
    is_half: bool,
    cb: int,
    swiglu_limit: float,
    u_step: int,
    par_gu: bool = False,
):
    nw = 4 * (2 * bits + 1) if is_half else 8 * bits
    is_half_str = "true" if is_half else "false"
    clamp_code = f"""
            g0 = min(g0, {swiglu_limit}f); g1 = min(g1, {swiglu_limit}f);
            g2 = min(g2, {swiglu_limit}f); g3 = min(g3, {swiglu_limit}f);
            u0 = clamp(u0, -{swiglu_limit}f, {swiglu_limit}f); u1 = clamp(u1, -{swiglu_limit}f, {swiglu_limit}f);
            u2 = clamp(u2, -{swiglu_limit}f, {swiglu_limit}f); u3 = clamp(u3, -{swiglu_limit}f, {swiglu_limit}f);
    """ if swiglu_limit > 0.0 else ""

    def _make_pass(trellis_var: str, x_var: str, s_arr: str) -> str:
        if cb == 2:
            return f"""
        {{
            float2 acc0 = float2(0.0f), acc1 = float2(0.0f), x_sum = float2(0.0f);
            const device uint32_t* ptr = {trellis_var} + tile_offset;
            for (uint k_tile = 0u; k_tile < k_tiles; k_tile += {u_step}u) {{
                #pragma unroll
                for (uint u = 0u; u < {u_step}u; ++u, ptr += 8u * NW) {{
                    uint32_t w[8];
                    exl3_extract_w8_dev<BITS, IS_HALF>(ptr, plan, w);
                    uint k_base = x_row_base + (k_tile + u) * 16u + r0;
                    float2 x01 = float2(load_half2({x_var} + k_base));
                    float2 x23 = float2(load_half2({x_var} + k_base + 8u));
                    x_sum += x01 + x23;
                    acc0 = fma(float2(exl3_mul1_raw_2(w[0], w[1])), x01, acc0);
                    acc0 = fma(float2(exl3_mul1_raw_2(w[2], w[3])), x23, acc0);
                    acc1 = fma(float2(exl3_mul1_raw_2(w[4], w[5])), x01, acc1);
                    acc1 = fma(float2(exl3_mul1_raw_2(w[6], w[7])), x23, acc1);
                }}
            }}
            float xs = x_sum.x + x_sum.y;
            float a0 = (acc0.x + acc0.y) * 6.9296875f + xs * (-10.3828125f);
            float a1 = (acc1.x + acc1.y) * 6.9296875f + xs * (-10.3828125f);
            a0 += simd_shuffle_xor(a0, 1); a0 += simd_shuffle_xor(a0, 2);
            a1 += simd_shuffle_xor(a1, 1); a1 += simd_shuffle_xor(a1, 2);
            if ((lane & 3u) == 0u) {{
                {s_arr}[sub_n * 16u + c0] = a0;
                {s_arr}[sub_n * 16u + c1] = a1;
            }}
        }}
            """
        return f"""
        {{
            float2 acc0 = float2(0.0f), acc1 = float2(0.0f);
            const device uint32_t* ptr = {trellis_var} + tile_offset;
            for (uint k_tile = 0u; k_tile < k_tiles; k_tile += {u_step}u) {{
                half2 h0 = half2(0.0h), h1 = half2(0.0h);
                #pragma unroll
                for (uint u = 0u; u < {u_step}u; ++u, ptr += 8u * NW) {{
                    uint32_t w[8];
                    exl3_extract_w8_dev<BITS, IS_HALF>(ptr, plan, w);
                    uint k_base = x_row_base + (k_tile + u) * 16u + r0;
                    half2 x01 = load_half2({x_var} + k_base);
                    half2 x23 = load_half2({x_var} + k_base + 8u);
                    h0 = fma(exl3_decode_2<CB>(w[0], w[1]), x01, h0);
                    h0 = fma(exl3_decode_2<CB>(w[2], w[3]), x23, h0);
                    h1 = fma(exl3_decode_2<CB>(w[4], w[5]), x01, h1);
                    h1 = fma(exl3_decode_2<CB>(w[6], w[7]), x23, h1);
                }}
                acc0 += float2(h0); acc1 += float2(h1);
            }}
            float a0 = acc0.x + acc0.y, a1 = acc1.x + acc1.y;
            a0 += simd_shuffle_xor(a0, 1); a0 += simd_shuffle_xor(a0, 2);
            a1 += simd_shuffle_xor(a1, 1); a1 += simd_shuffle_xor(a1, 2);
            if ((lane & 3u) == 0u) {{
                {s_arr}[sub_n * 16u + c0] = a0;
                {s_arr}[sub_n * 16u + c1] = a1;
            }}
        }}
        """

    pass_gate = _make_pass("trellis_g", "xh_g", "s_gate")
    pass_up = _make_pass("trellis_u", "xh_u", "s_up")
    if par_gu:
        body_passes = f"""
        if (is_up == 0u) {{
            {pass_gate}
        }} else {{
            {pass_up}
        }}
        """
        sub_n_expr = "(tid >> 5) & 7u"
        is_up_decl = "uint is_up = tid >> 8;"
    else:
        body_passes = f"""
        {pass_gate}
        {pass_up}
        """
        sub_n_expr = "tid >> 5"
        is_up_decl = ""

    source = f"""
        constexpr int BITS = {bits};
        constexpr bool IS_HALF = {is_half_str};
        constexpr int CB = {cb};
        constexpr uint NW = {nw}u;

        uint tid = thread_position_in_threadgroup.x;
        uint lane = tid & 31u;
        uint sub_n = {sub_n_expr};  // 0..7 -> 8 adjacent 16-col tiles (128 cols)
        {is_up_decl}
        uint n_block = threadgroup_position_in_grid.x;
        uint slot = threadgroup_position_in_grid.y;

        uint expert = uint(indices[slot]);
        uint n_blocks = uint(trellis_g_shape[1]);
        uint k_tiles = uint(trellis_g_shape[2]);
        uint in_dim = k_tiles * 16u;
        uint out_dim = n_blocks * 128u;

        Exl3LanePlan plan = make_lane_plan<BITS, IS_HALF>(lane);
        uint r0 = (lane & 3u) * 2u;
        uint c0 = lane >> 2;
        uint c1 = c0 + 8u;

        threadgroup float s_gate[128];
        threadgroup float s_up[128];

        uint x_row_base = slot * in_dim;
        uint tile_offset = ((expert * n_blocks + n_block) * k_tiles * 8u + sub_n) * NW;

        {body_passes}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Epilogue in Warp 0: post-Hadamard gate & up -> svh -> Clamped SwiGLU -> suh_down -> pre-Hadamard!
        if (tid < 32u) {{
            float g0 = s_gate[lane * 4u + 0u], g1 = s_gate[lane * 4u + 1u];
            float g2 = s_gate[lane * 4u + 2u], g3 = s_gate[lane * 4u + 3u];
            fwht_128_simd(g0, g1, g2, g3, lane);

            float u0 = s_up[lane * 4u + 0u], u1 = s_up[lane * 4u + 1u];
            float u2 = s_up[lane * 4u + 2u], u3 = s_up[lane * 4u + 3u];
            fwht_128_simd(u0, u1, u2, u3, lane);

            uint col = n_block * 128u + lane * 4u;
            uint sbase = expert * out_dim + col;
            g0 *= float(svh_g[sbase + 0u]); g1 *= float(svh_g[sbase + 1u]);
            g2 *= float(svh_g[sbase + 2u]); g3 *= float(svh_g[sbase + 3u]);
            u0 *= float(svh_u[sbase + 0u]); u1 *= float(svh_u[sbase + 1u]);
            u2 *= float(svh_u[sbase + 2u]); u3 *= float(svh_u[sbase + 3u]);

            {clamp_code}
            float a0 = (g0 / (1.0f + exp(-g0))) * u0;
            float a1 = (g1 / (1.0f + exp(-g1))) * u1;
            float a2 = (g2 / (1.0f + exp(-g2))) * u2;
            float a3 = (g3 / (1.0f + exp(-g3))) * u3;

            // Fused down_proj pre-Hadamard!
            a0 *= float(suh_d[sbase + 0u]); a1 *= float(suh_d[sbase + 1u]);
            a2 *= float(suh_d[sbase + 2u]); a3 *= float(suh_d[sbase + 3u]);
            fwht_128_simd(a0, a1, a2, a3, lane);

            uint ob = slot * out_dim + col;
            act_h[ob + 0u] = T(a0);
            act_h[ob + 1u] = T(a1);
            act_h[ob + 2u] = T(a2);
            act_h[ob + 3u] = T(a3);
        }}
    """
    lim_tag = str(swiglu_limit).replace(".", "p")
    return mx.fast.metal_kernel(
        name=f"exl3_moe_gu_swiglu_ph_b{bits}_h{int(is_half)}_cb{cb}_l{lim_tag}_u{u_step}_p{int(par_gu)}",
        input_names=["xh_g", "xh_u", "trellis_g", "svh_g", "trellis_u", "svh_u", "suh_d", "indices"],
        output_names=["act_h"],
        header=_EXL3_METAL_HEADER,
        source=source,
    )


@lru_cache(maxsize=64)
def _get_moe_gate_up_splitk_s1_kernel(
    bits: int,
    is_half: bool,
    cb: int,
    u_step: int,
    k_splits: int,
):
    nw = 4 * (2 * bits + 1) if is_half else 8 * bits
    is_half_str = "true" if is_half else "false"
    if cb == 2:
        loop_body = f"""
        float2 acc0 = float2(0.0f), acc1 = float2(0.0f), x_sum = float2(0.0f);
        const device uint32_t* ptr = trellis + tile_offset + k_start * 8u * NW;
        for (uint k_tile = k_start; k_tile < k_end; k_tile += {u_step}u) {{
            #pragma unroll
            for (uint u = 0u; u < {u_step}u; ++u, ptr += 8u * NW) {{
                uint32_t w[8];
                exl3_extract_w8_dev<BITS, IS_HALF>(ptr, plan, w);
                uint k_base = x_row_base + (k_tile + u) * 16u + r0;
                float2 x01 = float2(load_half2(xh + k_base));
                float2 x23 = float2(load_half2(xh + k_base + 8u));
                x_sum += x01 + x23;
                acc0 = fma(float2(exl3_mul1_raw_2(w[0], w[1])), x01, acc0);
                acc0 = fma(float2(exl3_mul1_raw_2(w[2], w[3])), x23, acc0);
                acc1 = fma(float2(exl3_mul1_raw_2(w[4], w[5])), x01, acc1);
                acc1 = fma(float2(exl3_mul1_raw_2(w[6], w[7])), x23, acc1);
            }}
        }}
        float xs = x_sum.x + x_sum.y;
        float a0 = (acc0.x + acc0.y) * 6.9296875f + xs * (-10.3828125f);
        float a1 = (acc1.x + acc1.y) * 6.9296875f + xs * (-10.3828125f);
        """
    else:
        loop_body = f"""
        float2 acc0 = float2(0.0f), acc1 = float2(0.0f);
        const device uint32_t* ptr = trellis + tile_offset + k_start * 8u * NW;
        for (uint k_tile = k_start; k_tile < k_end; k_tile += {u_step}u) {{
            half2 h0 = half2(0.0h), h1 = half2(0.0h);
            #pragma unroll
            for (uint u = 0u; u < {u_step}u; ++u, ptr += 8u * NW) {{
                uint32_t w[8];
                exl3_extract_w8_dev<BITS, IS_HALF>(ptr, plan, w);
                uint k_base = x_row_base + (k_tile + u) * 16u + r0;
                half2 x01 = load_half2(xh + k_base);
                half2 x23 = load_half2(xh + k_base + 8u);
                h0 = fma(exl3_decode_2<CB>(w[0], w[1]), x01, h0);
                h0 = fma(exl3_decode_2<CB>(w[2], w[3]), x23, h0);
                h1 = fma(exl3_decode_2<CB>(w[4], w[5]), x01, h1);
                h1 = fma(exl3_decode_2<CB>(w[6], w[7]), x23, h1);
            }}
            acc0 += float2(h0); acc1 += float2(h1);
        }}
        float a0 = acc0.x + acc0.y, a1 = acc1.x + acc1.y;
        """

    source = f"""
        constexpr int BITS = {bits};
        constexpr bool IS_HALF = {is_half_str};
        constexpr int CB = {cb};
        constexpr uint NW = {nw}u;
        constexpr uint k_splits = {k_splits}u;

        uint tid = thread_position_in_threadgroup.x;
        uint lane = tid & 31u;
        uint sub_n = tid >> 5;
        uint n_block = threadgroup_position_in_grid.x;
        uint slot_gu = threadgroup_position_in_grid.y;
        uint k_split = threadgroup_position_in_grid.z;

        uint slot = slot_gu >> 1;
        uint is_up = slot_gu & 1u;
        uint expert = uint(indices[slot]);
        uint n_blocks = uint(trellis_g_shape[1]);
        uint k_tiles = uint(trellis_g_shape[2]);
        uint in_dim = k_tiles * 16u;
        uint out_dim = n_blocks * 128u;

        uint chunk = k_tiles / k_splits;
        uint k_start = k_split * chunk;
        uint k_end = (k_split + 1u == k_splits) ? k_tiles : (k_start + chunk);

        Exl3LanePlan plan = make_lane_plan<BITS, IS_HALF>(lane);
        uint r0 = (lane & 3u) * 2u;
        uint c0 = lane >> 2;
        uint c1 = c0 + 8u;

        uint x_row_base = slot * in_dim;
        uint tile_offset = ((expert * n_blocks + n_block) * k_tiles * 8u + sub_n) * NW;
        const device uint32_t* trellis = (is_up == 0u) ? trellis_g : trellis_u;
        const device T* xh = (is_up == 0u) ? xh_g : xh_u;

        {loop_body}
        a0 += simd_shuffle_xor(a0, 1); a0 += simd_shuffle_xor(a0, 2);
        a1 += simd_shuffle_xor(a1, 1); a1 += simd_shuffle_xor(a1, 2);
        if ((lane & 3u) == 0u) {{
            uint pbase = ((slot * 2u + is_up) * k_splits + k_split) * out_dim + n_block * 128u + sub_n * 16u;
            partials[pbase + c0] = a0;
            partials[pbase + c1] = a1;
        }}
    """
    return mx.fast.metal_kernel(
        name=f"exl3_moe_gu_sk_s1_b{bits}_h{int(is_half)}_cb{cb}_u{u_step}_ks{k_splits}",
        input_names=["xh_g", "xh_u", "trellis_g", "trellis_u", "indices"],
        output_names=["partials"],
        header=_EXL3_METAL_HEADER,
        source=source,
    )


@lru_cache(maxsize=32)
def _get_moe_gate_up_splitk_s2_kernel(swiglu_limit: float, k_splits: int):
    clamp_code = f"""
        g0 = min(g0, {swiglu_limit}f); g1 = min(g1, {swiglu_limit}f);
        g2 = min(g2, {swiglu_limit}f); g3 = min(g3, {swiglu_limit}f);
        u0 = clamp(u0, -{swiglu_limit}f, {swiglu_limit}f); u1 = clamp(u1, -{swiglu_limit}f, {swiglu_limit}f);
        u2 = clamp(u2, -{swiglu_limit}f, {swiglu_limit}f); u3 = clamp(u3, -{swiglu_limit}f, {swiglu_limit}f);
    """ if swiglu_limit > 0.0 else ""
    source = f"""
        constexpr uint KS = {k_splits}u;
        uint lane = thread_position_in_threadgroup.x;
        uint n_block = threadgroup_position_in_grid.x;
        uint slot = threadgroup_position_in_grid.y;
        uint expert = uint(indices[slot]);
        uint out_dim = uint(partials_shape[3]);
        uint col = n_block * 128u + lane * 4u;

        float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
        float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
        uint g_base = (slot * 2u) * KS * out_dim + col;
        uint u_base = (slot * 2u + 1u) * KS * out_dim + col;
        #pragma unroll
        for (uint ks = 0u; ks < KS; ++ks) {{
            uint go = g_base + ks * out_dim;
            uint uo = u_base + ks * out_dim;
            g0 += partials[go + 0u]; g1 += partials[go + 1u]; g2 += partials[go + 2u]; g3 += partials[go + 3u];
            u0 += partials[uo + 0u]; u1 += partials[uo + 1u]; u2 += partials[uo + 2u]; u3 += partials[uo + 3u];
        }}
        fwht_128_simd(g0, g1, g2, g3, lane);
        fwht_128_simd(u0, u1, u2, u3, lane);

        uint sbase = expert * out_dim + col;
        g0 *= float(svh_g[sbase + 0u]); g1 *= float(svh_g[sbase + 1u]);
        g2 *= float(svh_g[sbase + 2u]); g3 *= float(svh_g[sbase + 3u]);
        u0 *= float(svh_u[sbase + 0u]); u1 *= float(svh_u[sbase + 1u]);
        u2 *= float(svh_u[sbase + 2u]); u3 *= float(svh_u[sbase + 3u]);

        {clamp_code}
        float a0 = (g0 / (1.0f + exp(-g0))) * u0;
        float a1 = (g1 / (1.0f + exp(-g1))) * u1;
        float a2 = (g2 / (1.0f + exp(-g2))) * u2;
        float a3 = (g3 / (1.0f + exp(-g3))) * u3;

        a0 *= float(suh_d[sbase + 0u]); a1 *= float(suh_d[sbase + 1u]);
        a2 *= float(suh_d[sbase + 2u]); a3 *= float(suh_d[sbase + 3u]);
        fwht_128_simd(a0, a1, a2, a3, lane);

        uint ob = slot * out_dim + col;
        act_h[ob + 0u] = T(a0);
        act_h[ob + 1u] = T(a1);
        act_h[ob + 2u] = T(a2);
        act_h[ob + 3u] = T(a3);
    """
    lim_tag = str(swiglu_limit).replace(".", "p")
    return mx.fast.metal_kernel(
        name=f"exl3_moe_gu_sk_s2_l{lim_tag}_ks{k_splits}",
        input_names=["partials", "svh_g", "svh_u", "suh_d", "indices"],
        output_names=["act_h"],
        header=_EXL3_METAL_HEADER,
        source=source,
    )


@lru_cache(maxsize=128)
def _get_moe_gate_up_swiglu_prehad_dedup_kernel(
    bits: int,
    is_half: bool,
    cb: int,
    swiglu_limit: float,
    max_m: int,
    u_step: int,
):
    nw = 4 * (2 * bits + 1) if is_half else 8 * bits
    is_half_str = "true" if is_half else "false"
    clamp_code = f"""
            g0 = min(g0, {swiglu_limit}f); g1 = min(g1, {swiglu_limit}f);
            g2 = min(g2, {swiglu_limit}f); g3 = min(g3, {swiglu_limit}f);
            u0 = clamp(u0, -{swiglu_limit}f, {swiglu_limit}f); u1 = clamp(u1, -{swiglu_limit}f, {swiglu_limit}f);
            u2 = clamp(u2, -{swiglu_limit}f, {swiglu_limit}f); u3 = clamp(u3, -{swiglu_limit}f, {swiglu_limit}f);
    """ if swiglu_limit > 0.0 else ""

    def _make_pass(trellis_var: str, x_var: str, s_arr: str, n_rows: int) -> str:
        if cb == 2:
            init = "\n".join(
                f"            float2 a0_{r} = float2(0.0f), a1_{r} = float2(0.0f), xs_{r} = float2(0.0f);"
                for r in range(n_rows)
            )
            load_x = "\n".join(
                f"""                    uint kb_{r} = s_slot[{r}] * in_dim + (k_tile + u) * 16u + r0;
                    float2 x01_{r} = float2(load_half2({x_var} + kb_{r}));
                    float2 x23_{r} = float2(load_half2({x_var} + kb_{r} + 8u));
                    xs_{r} += x01_{r} + x23_{r};"""
                for r in range(n_rows)
            )
            fma_01 = "\n".join(f"                    a0_{r} = fma(wv, x01_{r}, a0_{r});" for r in range(n_rows))
            fma_23 = "\n".join(f"                    a0_{r} = fma(wv, x23_{r}, a0_{r});" for r in range(n_rows))
            fma_45 = "\n".join(f"                    a1_{r} = fma(wv, x01_{r}, a1_{r});" for r in range(n_rows))
            fma_67 = "\n".join(f"                    a1_{r} = fma(wv, x23_{r}, a1_{r});" for r in range(n_rows))
            store = "\n".join(
                f"""            {{
                float xs = xs_{r}.x + xs_{r}.y;
                float v0 = (a0_{r}.x + a0_{r}.y) * 6.9296875f + xs * (-10.3828125f);
                float v1 = (a1_{r}.x + a1_{r}.y) * 6.9296875f + xs * (-10.3828125f);
                v0 += simd_shuffle_xor(v0, 1); v0 += simd_shuffle_xor(v0, 2);
                v1 += simd_shuffle_xor(v1, 1); v1 += simd_shuffle_xor(v1, 2);
                if ((lane & 3u) == 0u) {{
                    {s_arr}[{r}][sub_n * 16u + c0] = v0;
                    {s_arr}[{r}][sub_n * 16u + c1] = v1;
                }}
            }}"""
                for r in range(n_rows)
            )
            return f"""
        {{
            const device uint32_t* ptr = {trellis_var} + tile_offset;
{init}
            for (uint k_tile = 0u; k_tile < k_tiles; k_tile += {u_step}u) {{
                #pragma unroll
                for (uint u = 0u; u < {u_step}u; ++u, ptr += 8u * NW) {{
                    uint32_t w[8];
                    exl3_extract_w8_dev<BITS, IS_HALF>(ptr, plan, w);
{load_x}
                    float2 wv = float2(exl3_mul1_raw_2(w[0], w[1]));
{fma_01}
                    wv = float2(exl3_mul1_raw_2(w[2], w[3]));
{fma_23}
                    wv = float2(exl3_mul1_raw_2(w[4], w[5]));
{fma_45}
                    wv = float2(exl3_mul1_raw_2(w[6], w[7]));
{fma_67}
                }}
            }}
{store}
        }}
            """
        init = "\n".join(
            f"            float2 a0_{r} = float2(0.0f), a1_{r} = float2(0.0f);"
            for r in range(n_rows)
        )
        init_h = "\n".join(
            f"                half2 h0_{r} = half2(0.0h), h1_{r} = half2(0.0h);"
            for r in range(n_rows)
        )
        inner = "\n".join(
            f"""                    {{
                        uint kb = s_slot[{r}] * in_dim + (k_tile + u) * 16u + r0;
                        half2 x01 = load_half2({x_var} + kb);
                        half2 x23 = load_half2({x_var} + kb + 8u);
                        h0_{r} = fma(w01, x01, h0_{r});
                        h0_{r} = fma(w23, x23, h0_{r});
                        h1_{r} = fma(w45, x01, h1_{r});
                        h1_{r} = fma(w67, x23, h1_{r});
                    }}"""
            for r in range(n_rows)
        )
        flush_h = "\n".join(
            f"                a0_{r} += float2(h0_{r}); a1_{r} += float2(h1_{r});"
            for r in range(n_rows)
        )
        store = "\n".join(
            f"""            {{
                float v0 = a0_{r}.x + a0_{r}.y;
                float v1 = a1_{r}.x + a1_{r}.y;
                v0 += simd_shuffle_xor(v0, 1); v0 += simd_shuffle_xor(v0, 2);
                v1 += simd_shuffle_xor(v1, 1); v1 += simd_shuffle_xor(v1, 2);
                if ((lane & 3u) == 0u) {{
                    {s_arr}[{r}][sub_n * 16u + c0] = v0;
                    {s_arr}[{r}][sub_n * 16u + c1] = v1;
                }}
            }}"""
            for r in range(n_rows)
        )
        return f"""
        {{
            const device uint32_t* ptr = {trellis_var} + tile_offset;
{init}
            for (uint k_tile = 0u; k_tile < k_tiles; k_tile += {u_step}u) {{
{init_h}
                #pragma unroll
                for (uint u = 0u; u < {u_step}u; ++u, ptr += 8u * NW) {{
                    uint32_t w[8];
                    exl3_extract_w8_dev<BITS, IS_HALF>(ptr, plan, w);
                    half2 w01 = exl3_decode_2<CB>(w[0], w[1]);
                    half2 w23 = exl3_decode_2<CB>(w[2], w[3]);
                    half2 w45 = exl3_decode_2<CB>(w[4], w[5]);
                    half2 w67 = exl3_decode_2<CB>(w[6], w[7]);
{inner}
                }}
{flush_h}
            }}
{store}
        }}
        """

    branches = []
    for m_i in range(1, max_m + 1):
        prefix = "        if" if m_i == 1 else "        else if"
        pg = _make_pass("trellis_g", "xh_g", "s_gate", m_i)
        pu = _make_pass("trellis_u", "xh_u", "s_up", m_i)
        branches.append(f"{prefix} (cnt == {m_i}u) {{\n{pg}\n{pu}\n        }}")
    dispatch_code = "\n".join(branches)

    source = f"""
        constexpr int BITS = {bits};
        constexpr bool IS_HALF = {is_half_str};
        constexpr int CB = {cb};
        constexpr uint NW = {nw}u;
        constexpr uint MAX_M = {max_m}u;

        uint u_idx = threadgroup_position_in_grid.y;
        uint cnt = slot_counts[u_idx];
        if (cnt == 0u) return;

        uint tid = thread_position_in_threadgroup.x;
        uint lane = tid & 31u;
        uint sub_n = tid >> 5;
        uint n_block = threadgroup_position_in_grid.x;

        uint expert = uniq_expert[u_idx];
        uint n_blocks = uint(trellis_g_shape[1]);
        uint k_tiles = uint(trellis_g_shape[2]);
        uint in_dim = k_tiles * 16u;
        uint out_dim = n_blocks * 128u;

        uint s_slot[MAX_M];
        #pragma unroll
        for (uint r = 0u; r < MAX_M; ++r) {{
            s_slot[r] = slot_map[u_idx * MAX_M + r];
        }}

        Exl3LanePlan plan = make_lane_plan<BITS, IS_HALF>(lane);
        uint r0 = (lane & 3u) * 2u;
        uint c0 = lane >> 2;
        uint c1 = c0 + 8u;

        threadgroup float s_gate[MAX_M][128];
        threadgroup float s_up[MAX_M][128];

        uint tile_offset = ((expert * n_blocks + n_block) * k_tiles * 8u + sub_n) * NW;

{dispatch_code}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Parallel warps 0..cnt-1 run post-Hadamard + Clamped SwiGLU + down_proj pre-Hadamard!
        if (sub_n < cnt) {{
            float g0 = s_gate[sub_n][lane * 4u + 0u], g1 = s_gate[sub_n][lane * 4u + 1u];
            float g2 = s_gate[sub_n][lane * 4u + 2u], g3 = s_gate[sub_n][lane * 4u + 3u];
            fwht_128_simd(g0, g1, g2, g3, lane);

            float u0 = s_up[sub_n][lane * 4u + 0u], u1 = s_up[sub_n][lane * 4u + 1u];
            float u2 = s_up[sub_n][lane * 4u + 2u], u3 = s_up[sub_n][lane * 4u + 3u];
            fwht_128_simd(u0, u1, u2, u3, lane);

            uint col = n_block * 128u + lane * 4u;
            uint sbase = expert * out_dim + col;
            g0 *= float(svh_g[sbase + 0u]); g1 *= float(svh_g[sbase + 1u]);
            g2 *= float(svh_g[sbase + 2u]); g3 *= float(svh_g[sbase + 3u]);
            u0 *= float(svh_u[sbase + 0u]); u1 *= float(svh_u[sbase + 1u]);
            u2 *= float(svh_u[sbase + 2u]); u3 *= float(svh_u[sbase + 3u]);

            {clamp_code}
            float a0 = (g0 / (1.0f + exp(-g0))) * u0;
            float a1 = (g1 / (1.0f + exp(-g1))) * u1;
            float a2 = (g2 / (1.0f + exp(-g2))) * u2;
            float a3 = (g3 / (1.0f + exp(-g3))) * u3;

            a0 *= float(suh_d[sbase + 0u]); a1 *= float(suh_d[sbase + 1u]);
            a2 *= float(suh_d[sbase + 2u]); a3 *= float(suh_d[sbase + 3u]);
            fwht_128_simd(a0, a1, a2, a3, lane);

            uint ob = s_slot[sub_n] * out_dim + col;
            act_h[ob + 0u] = T(a0);
            act_h[ob + 1u] = T(a1);
            act_h[ob + 2u] = T(a2);
            act_h[ob + 3u] = T(a3);
        }}
    """
    lim_tag = str(swiglu_limit).replace(".", "p")
    return mx.fast.metal_kernel(
        name=f"exl3_moe_gu_swiglu_dd_b{bits}_h{int(is_half)}_cb{cb}_l{lim_tag}_m{max_m}_u{u_step}",
        input_names=[
            "xh_g", "xh_u", "trellis_g", "svh_g", "trellis_u", "svh_u", "suh_d",
            "uniq_expert", "slot_counts", "slot_map",
        ],
        output_names=["act_h"],
        header=_EXL3_METAL_HEADER,
        source=source,
    )


@lru_cache(maxsize=64)
def _get_moe_reconstruct_bm_kernel(bits: int, is_half: bool, cb: int):
    """Reconstruct a chunk of block-major MoE experts `(E_c, n_blocks, k_tiles, 8, NW)` -> `(E_c, K, N)`."""
    nw = 4 * (2 * bits + 1) if is_half else 8 * bits
    is_half_str = "true" if is_half else "false"
    source = f"""
        constexpr int BITS = {bits};
        constexpr bool IS_HALF = {is_half_str};
        constexpr int CB = {cb};
        constexpr uint NW = {nw}u;

        uint lane = thread_position_in_threadgroup.x;
        uint n_tile = threadgroup_position_in_grid.x;
        uint k_tile = threadgroup_position_in_grid.y;
        uint e_idx  = threadgroup_position_in_grid.z;
        uint n_blocks = uint(trellis_shape[1]);
        uint k_tiles  = uint(trellis_shape[2]);
        uint n_block = n_tile >> 3;
        uint sub_n   = n_tile & 7u;
        uint out_n   = n_blocks * 128u;
        uint in_k    = k_tiles * 16u;

        Exl3LanePlan plan = make_lane_plan<BITS, IS_HALF>(lane);
        const device uint32_t* ptr = trellis + (((e_idx * n_blocks + n_block) * k_tiles + k_tile) * 8u + sub_n) * NW;
        uint32_t w[8];
        exl3_extract_w8_dev<BITS, IS_HALF>(ptr, plan, w);

        uint r0 = (lane & 3u) * 2u;
        uint c0 = lane >> 2;
        uint c1 = c0 + 8u;
        uint base_e = e_idx * in_k * out_n;
        uint col0 = n_tile * 16u + c0;
        uint col1 = n_tile * 16u + c1;
        uint k0 = k_tile * 16u + r0;

        half2 d01 = exl3_decode_2<CB>(w[0], w[1]);
        half2 d23 = exl3_decode_2<CB>(w[2], w[3]);
        half2 d45 = exl3_decode_2<CB>(w[4], w[5]);
        half2 d67 = exl3_decode_2<CB>(w[6], w[7]);

        out[base_e + (k0 + 0u) * out_n + col0] = T(d01.x);
        out[base_e + (k0 + 1u) * out_n + col0] = T(d01.y);
        out[base_e + (k0 + 8u) * out_n + col0] = T(d23.x);
        out[base_e + (k0 + 9u) * out_n + col0] = T(d23.y);
        out[base_e + (k0 + 0u) * out_n + col1] = T(d45.x);
        out[base_e + (k0 + 1u) * out_n + col1] = T(d45.y);
        out[base_e + (k0 + 8u) * out_n + col1] = T(d67.x);
        out[base_e + (k0 + 9u) * out_n + col1] = T(d67.y);
    """
    return mx.fast.metal_kernel(
        name=f"exl3_moe_recon_bm_b{bits}_h{int(is_half)}_cb{cb}",
        input_names=["trellis"],
        output_names=["out"],
        header=_EXL3_METAL_HEADER,
        source=source,
    )


def exl3_moe_prefill_gather_mm(
    x: mx.array,
    trellis_g: mx.array,
    suh_g: mx.array,
    svh_g: mx.array,
    trellis_u: mx.array,
    suh_u: mx.array,
    svh_u: mx.array,
    trellis_d: mx.array,
    suh_d: mx.array,
    svh_d: mx.array,
    indices: mx.array,
    *,
    codebook_gu: Codebook = Codebook.MUL1,
    codebook_d: Codebook = Codebook.MUL1,
    swiglu_limit: float = 10.0,
    down_bias: mx.array | None = None,
    expert_chunk: int = 16,
) -> mx.array:
    """Fast chunked-reconstruct + mx.gather_mm prefill for block-major EXL3 MoE (`S >= 256`)."""
    import numpy as np

    num_experts, n_blocks_gu, k_tiles_gu, _, w_gu = trellis_g.shape
    _, n_blocks_d, k_tiles_d, _, w_d = trellis_d.shape
    in_k = k_tiles_gu * 16
    inter_n = n_blocks_gu * 128
    out_k = n_blocks_d * 128
    dtype = x.dtype

    spec_gu = bitrate_from_trellis_width(w_gu)
    spec_d = bitrate_from_trellis_width(w_d)
    rk_gu = _get_moe_reconstruct_bm_kernel(spec_gu.bits, spec_gu.is_half, int(codebook_gu))
    rk_d = _get_moe_reconstruct_bm_kernel(spec_d.bits, spec_d.is_half, int(codebook_d))

    idx1d = mx.contiguous(indices.reshape(-1).astype(mx.uint32))
    order = mx.argsort(idx1d)
    sorted_e = idx1d[order]

    xh_g, xh_u = hadamard_128_dual_broadcast_indexed(x, suh_g, suh_u, indices)
    xh_g_s = xh_g[order]
    xh_u_s = xh_u[order]

    mx.eval(sorted_e)
    se_np = np.array(sorted_e)
    ec = max(1, int(expert_chunk))
    bounds = np.searchsorted(se_np, np.arange(0, num_experts + ec, ec))

    outs_sorted: list[mx.array] = []
    for ci in range(0, num_experts, ec):
        bi = ci // ec
        lo, hi = int(bounds[bi]), int(bounds[bi + 1])
        if lo == hi:
            continue
        ce = min(ec, num_experts - ci)
        loc_idx = sorted_e[lo:hi] - ci
        e_slice = sorted_e[lo:hi]

        (wg,) = rk_gu(
            inputs=[mx.contiguous(trellis_g[ci : ci + ce]).view(mx.uint32)],
            template=[("T", dtype)],
            grid=((inter_n // 16) * 32, k_tiles_gu, ce),
            threadgroup=(32, 1, 1),
            output_shapes=[(ce, in_k, inter_n)],
            output_dtypes=[dtype],
        )
        g_h = mx.gather_mm(xh_g_s[lo:hi, None, :], wg, rhs_indices=loc_idx, sorted_indices=True).squeeze(1)
        del wg
        (wu,) = rk_gu(
            inputs=[mx.contiguous(trellis_u[ci : ci + ce]).view(mx.uint32)],
            template=[("T", dtype)],
            grid=((inter_n // 16) * 32, k_tiles_gu, ce),
            threadgroup=(32, 1, 1),
            output_shapes=[(ce, in_k, inter_n)],
            output_dtypes=[dtype],
        )
        u_h = mx.gather_mm(xh_u_s[lo:hi, None, :], wu, rhs_indices=loc_idx, sorted_indices=True).squeeze(1)
        del wu

        g_out = hadamard_128(g_h) * svh_g[e_slice]
        u_out = hadamard_128(u_h) * svh_u[e_slice]
        if swiglu_limit > 0.0:
            lim = mx.array(swiglu_limit, dtype=dtype)
            g_out = mx.minimum(g_out, lim)
            u_out = mx.clip(u_out, -lim, lim)
        act = (g_out * mx.sigmoid(g_out.astype(mx.float32)).astype(dtype)) * u_out
        act_h = hadamard_128(act * suh_d[e_slice])

        (wd,) = rk_d(
            inputs=[mx.contiguous(trellis_d[ci : ci + ce]).view(mx.uint32)],
            template=[("T", dtype)],
            grid=((out_k // 16) * 32, k_tiles_d, ce),
            threadgroup=(32, 1, 1),
            output_shapes=[(ce, inter_n, out_k)],
            output_dtypes=[dtype],
        )
        y_h = mx.gather_mm(act_h[:, None, :], wd, rhs_indices=loc_idx, sorted_indices=True).squeeze(1)
        del wd
        y_c = hadamard_128(y_h) * svh_d[e_slice]
        if down_bias is not None:
            y_c = y_c + down_bias[e_slice]
        outs_sorted.append(y_c)

    y_sorted = mx.concatenate(outs_sorted, axis=0)
    inv_order = mx.argsort(order)
    return y_sorted[inv_order]


def exl3_moe_gate_up_swiglu_prehad(
    xh_gate: mx.array,
    xh_up: mx.array,
    trellis_gate: mx.array,
    svh_gate: mx.array,
    trellis_up: mx.array,
    svh_up: mx.array,
    suh_down: mx.array,
    indices: mx.array,
    codebook: Codebook = Codebook.MUL1,
    swiglu_limit: float = 10.0,
    *,
    dedup_plan: tuple[mx.array, mx.array, mx.array] | None = None,
) -> mx.array:
    """Fused MoE gate + up EXL3 GEMV + Clamped SwiGLU + down_proj pre-Hadamard (block-major only)."""
    _, n_blocks, k_tiles, _, packed_u16 = trellis_gate.shape
    out_features = n_blocks * 128
    spec = bitrate_from_trellis_width(packed_u16)
    slots = xh_gate.shape[0]
    u_step = 4 if k_tiles % 4 == 0 else (2 if k_tiles % 2 == 0 else 1)

    if dedup_plan is not None:
        uniq_expert, slot_counts, slot_map = dedup_plan
        max_m = slot_map.shape[1]
        kernel = _get_moe_gate_up_swiglu_prehad_dedup_kernel(
            spec.bits, spec.is_half, int(codebook), float(swiglu_limit), max_m, u_step
        )
        (act_h,) = kernel(
            inputs=[
                mx.contiguous(xh_gate),
                mx.contiguous(xh_up),
                mx.contiguous(trellis_gate).view(mx.uint32),
                mx.contiguous(svh_gate),
                mx.contiguous(trellis_up).view(mx.uint32),
                mx.contiguous(svh_up),
                mx.contiguous(suh_down),
                uniq_expert,
                slot_counts,
                slot_map,
            ],
            template=[("T", xh_gate.dtype)],
            grid=(n_blocks * 256, slots, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(slots, out_features)],
            output_dtypes=[xh_gate.dtype],
        )
        return act_h

    idx1d = indices.reshape(-1)
    if idx1d.dtype != mx.uint32:
        idx1d = idx1d.astype(mx.uint32)
    total_blocks = n_blocks * slots

    # High-occupancy Split-K path for M=1 small-N MoE experts (e.g., Qwen4 N=512 -> total_blocks=32);
    # for M>=2 (total_blocks >= 64), single-pass par_gu avoids DRAM partial write+read overhead.
    k_splits = 0
    if total_blocks <= 32 and k_tiles >= 32 and k_tiles % 4 == 0:
        k_splits = 4

    if k_splits > 1:
        chunk_k = k_tiles // k_splits
        sk_u_step = 4 if chunk_k % 4 == 0 else (2 if chunk_k % 2 == 0 else 1)
        k_s1 = _get_moe_gate_up_splitk_s1_kernel(spec.bits, spec.is_half, int(codebook), sk_u_step, k_splits)
        (partials,) = k_s1(
            inputs=[
                xh_gate,
                xh_up,
                trellis_gate.view(mx.uint32) if trellis_gate.dtype != mx.uint32 else trellis_gate,
                trellis_up.view(mx.uint32) if trellis_up.dtype != mx.uint32 else trellis_up,
                idx1d,
            ],
            template=[("T", xh_gate.dtype)],
            grid=(n_blocks * 256, slots * 2, k_splits),
            threadgroup=(256, 1, 1),
            output_shapes=[(slots, 2, k_splits, out_features)],
            output_dtypes=[mx.float32],
        )
        k_s2 = _get_moe_gate_up_splitk_s2_kernel(float(swiglu_limit), k_splits)
        (act_h,) = k_s2(
            inputs=[partials, svh_gate, svh_up, suh_down, idx1d],
            template=[("T", xh_gate.dtype)],
            grid=(n_blocks * 32, slots, 1),
            threadgroup=(32, 1, 1),
            output_shapes=[(slots, out_features)],
            output_dtypes=[xh_gate.dtype],
        )
        return act_h

    par_gu = total_blocks <= 128
    tg_size = 512 if par_gu else 256

    kernel = _get_moe_gate_up_swiglu_prehad_kernel(
        spec.bits, spec.is_half, int(codebook), float(swiglu_limit), u_step, par_gu=par_gu
    )
    (act_h,) = kernel(
        inputs=[
            xh_gate,
            xh_up,
            trellis_gate.view(mx.uint32) if trellis_gate.dtype != mx.uint32 else trellis_gate,
            svh_gate,
            trellis_up.view(mx.uint32) if trellis_up.dtype != mx.uint32 else trellis_up,
            svh_up,
            suh_down,
            idx1d,
        ],
        template=[("T", xh_gate.dtype)],
        grid=(n_blocks * tg_size, slots, 1),
        threadgroup=(tg_size, 1, 1),
        output_shapes=[(slots, out_features)],
        output_dtypes=[xh_gate.dtype],
    )
    return act_h


@lru_cache(maxsize=64)
def _get_moe_gate_up_from_x_kernel(
    bits: int,
    is_half: bool,
    cb: int,
    swiglu_limit: float,
    u_step: int,
    top_k: int,
):
    """Single-pass inline-Hadamard MoE gate+up+SwiGLU+down_prehad (in_dim=2048, par_gu=512 thr, s_xh in SRAM)."""
    nw = 4 * (2 * bits + 1) if is_half else 8 * bits
    is_half_str = "true" if is_half else "false"
    clamp_code = (
        f"""
            g0 = min(g0, {swiglu_limit}f); g1 = min(g1, {swiglu_limit}f);
            g2 = min(g2, {swiglu_limit}f); g3 = min(g3, {swiglu_limit}f);
            u0 = clamp(u0, -{swiglu_limit}f, {swiglu_limit}f); u1 = clamp(u1, -{swiglu_limit}f, {swiglu_limit}f);
            u2 = clamp(u2, -{swiglu_limit}f, {swiglu_limit}f); u3 = clamp(u3, -{swiglu_limit}f, {swiglu_limit}f);
        """
        if swiglu_limit > 0.0
        else ""
    )

    def _make_sram_pass(trellis_var: str, sram_var: str, s_arr: str) -> str:
        if cb == 2:
            return f"""
        {{
            float2 acc0 = float2(0.0f), acc1 = float2(0.0f), x_sum = float2(0.0f);
            const device uint32_t* ptr = {trellis_var} + tile_offset;
            for (uint k_tile = 0u; k_tile < 128u; k_tile += {u_step}u) {{
                #pragma unroll
                for (uint u = 0u; u < {u_step}u; ++u, ptr += 8u * NW) {{
                    uint32_t w[8];
                    exl3_extract_w8_dev<BITS, IS_HALF>(ptr, plan, w);
                    uint kb = (k_tile + u) * 16u + r0;
                    float2 x01 = float2(float({sram_var}[kb]), float({sram_var}[kb + 1u]));
                    float2 x23 = float2(float({sram_var}[kb + 8u]), float({sram_var}[kb + 9u]));
                    x_sum += x01 + x23;
                    acc0 = fma(float2(exl3_mul1_raw_2(w[0], w[1])), x01, acc0);
                    acc0 = fma(float2(exl3_mul1_raw_2(w[2], w[3])), x23, acc0);
                    acc1 = fma(float2(exl3_mul1_raw_2(w[4], w[5])), x01, acc1);
                    acc1 = fma(float2(exl3_mul1_raw_2(w[6], w[7])), x23, acc1);
                }}
            }}
            float xs = x_sum.x + x_sum.y;
            float a0 = (acc0.x + acc0.y) * 6.9296875f + xs * (-10.3828125f);
            float a1 = (acc1.x + acc1.y) * 6.9296875f + xs * (-10.3828125f);
            a0 += simd_shuffle_xor(a0, 1); a0 += simd_shuffle_xor(a0, 2);
            a1 += simd_shuffle_xor(a1, 1); a1 += simd_shuffle_xor(a1, 2);
            if ((lane & 3u) == 0u) {{
                {s_arr}[sub_n * 16u + c0] = a0;
                {s_arr}[sub_n * 16u + c1] = a1;
            }}
        }}
            """
        return f"""
        {{
            float2 acc0 = float2(0.0f), acc1 = float2(0.0f);
            const device uint32_t* ptr = {trellis_var} + tile_offset;
            for (uint k_tile = 0u; k_tile < 128u; k_tile += {u_step}u) {{
                half2 h0 = half2(0.0h), h1 = half2(0.0h);
                #pragma unroll
                for (uint u = 0u; u < {u_step}u; ++u, ptr += 8u * NW) {{
                    uint32_t w[8];
                    exl3_extract_w8_dev<BITS, IS_HALF>(ptr, plan, w);
                    uint kb = (k_tile + u) * 16u + r0;
                    half2 x01 = half2({sram_var}[kb], {sram_var}[kb + 1u]);
                    half2 x23 = half2({sram_var}[kb + 8u], {sram_var}[kb + 9u]);
                    h0 = fma(exl3_decode_2<CB>(w[0], w[1]), x01, h0);
                    h0 = fma(exl3_decode_2<CB>(w[2], w[3]), x23, h0);
                    h1 = fma(exl3_decode_2<CB>(w[4], w[5]), x01, h1);
                    h1 = fma(exl3_decode_2<CB>(w[6], w[7]), x23, h1);
                }}
                acc0 += float2(h0); acc1 += float2(h1);
            }}
            float a0 = acc0.x + acc0.y, a1 = acc1.x + acc1.y;
            a0 += simd_shuffle_xor(a0, 1); a0 += simd_shuffle_xor(a0, 2);
            a1 += simd_shuffle_xor(a1, 1); a1 += simd_shuffle_xor(a1, 2);
            if ((lane & 3u) == 0u) {{
                {s_arr}[sub_n * 16u + c0] = a0;
                {s_arr}[sub_n * 16u + c1] = a1;
            }}
        }}
        """

    pass_gate = _make_sram_pass("trellis_g", "s_xh_g", "s_gate")
    pass_up = _make_sram_pass("trellis_u", "s_xh_u", "s_up")

    source = f"""
        constexpr int BITS = {bits};
        constexpr bool IS_HALF = {is_half_str};
        constexpr int CB = {cb};
        constexpr uint NW = {nw}u;
        constexpr uint TOP_K = {top_k}u;

        uint tid = thread_position_in_threadgroup.x; // 0..511 (16 warps!)
        uint lane = tid & 31u;
        uint warp = tid >> 5;                        // 0..15
        uint sub_n = warp & 7u;                      // 0..7
        uint is_up = tid >> 8;                       // 0=gate, 1=up
        uint n_block = threadgroup_position_in_grid.x;
        uint slot = threadgroup_position_in_grid.y;

        uint expert = uint(indices[slot]);
        uint row_m = slot / TOP_K;
        uint n_blocks = uint(trellis_g_shape[1]);
        uint out_dim = n_blocks * 128u;

        // 16 warps transform ALL 16 x 128 = 2048 elements of (x * suh_g) and (x * suh_u) into SRAM in 1 wave!
        threadgroup T s_xh_g[2048];
        threadgroup T s_xh_u[2048];
        threadgroup float s_gate[128];
        threadgroup float s_up[128];

        {{
            uint col_h = warp * 128u + lane * 4u;
            uint xb = row_m * 2048u + col_h;
            uint sb = expert * 2048u + col_h;
            float x0 = float(x[xb + 0u]), x1 = float(x[xb + 1u]);
            float x2 = float(x[xb + 2u]), x3 = float(x[xb + 3u]);

            float g0 = x0 * float(suh_g[sb + 0u]), g1 = x1 * float(suh_g[sb + 1u]);
            float g2 = x2 * float(suh_g[sb + 2u]), g3 = x3 * float(suh_g[sb + 3u]);
            fwht_128_simd(g0, g1, g2, g3, lane);
            s_xh_g[col_h + 0u] = T(g0); s_xh_g[col_h + 1u] = T(g1);
            s_xh_g[col_h + 2u] = T(g2); s_xh_g[col_h + 3u] = T(g3);

            float u0 = x0 * float(suh_u[sb + 0u]), u1 = x1 * float(suh_u[sb + 1u]);
            float u2 = x2 * float(suh_u[sb + 2u]), u3 = x3 * float(suh_u[sb + 3u]);
            fwht_128_simd(u0, u1, u2, u3, lane);
            s_xh_u[col_h + 0u] = T(u0); s_xh_u[col_h + 1u] = T(u1);
            s_xh_u[col_h + 2u] = T(u2); s_xh_u[col_h + 3u] = T(u3);
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        Exl3LanePlan plan = make_lane_plan<BITS, IS_HALF>(lane);
        uint r0 = (lane & 3u) * 2u;
        uint c0 = lane >> 2;
        uint c1 = c0 + 8u;
        uint tile_offset = ((expert * n_blocks + n_block) * 128u * 8u + sub_n) * NW;

        if (is_up == 0u) {{
            {pass_gate}
        }} else {{
            {pass_up}
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < 32u) {{
            float g0 = s_gate[lane * 4u + 0u], g1 = s_gate[lane * 4u + 1u];
            float g2 = s_gate[lane * 4u + 2u], g3 = s_gate[lane * 4u + 3u];
            fwht_128_simd(g0, g1, g2, g3, lane);

            float u0 = s_up[lane * 4u + 0u], u1 = s_up[lane * 4u + 1u];
            float u2 = s_up[lane * 4u + 2u], u3 = s_up[lane * 4u + 3u];
            fwht_128_simd(u0, u1, u2, u3, lane);

            uint col = n_block * 128u + lane * 4u;
            uint sbase = expert * out_dim + col;
            g0 *= float(svh_g[sbase + 0u]); g1 *= float(svh_g[sbase + 1u]);
            g2 *= float(svh_g[sbase + 2u]); g3 *= float(svh_g[sbase + 3u]);
            u0 *= float(svh_u[sbase + 0u]); u1 *= float(svh_u[sbase + 1u]);
            u2 *= float(svh_u[sbase + 2u]); u3 *= float(svh_u[sbase + 3u]);

            {clamp_code}
            float a0 = (g0 / (1.0f + exp(-g0))) * u0;
            float a1 = (g1 / (1.0f + exp(-g1))) * u1;
            float a2 = (g2 / (1.0f + exp(-g2))) * u2;
            float a3 = (g3 / (1.0f + exp(-g3))) * u3;

            a0 *= float(suh_d[sbase + 0u]); a1 *= float(suh_d[sbase + 1u]);
            a2 *= float(suh_d[sbase + 2u]); a3 *= float(suh_d[sbase + 3u]);
            fwht_128_simd(a0, a1, a2, a3, lane);

            uint ob = slot * out_dim + col;
            act_h[ob + 0u] = T(a0);
            act_h[ob + 1u] = T(a1);
            act_h[ob + 2u] = T(a2);
            act_h[ob + 3u] = T(a3);
        }}
    """
    lim_tag = str(swiglu_limit).replace(".", "p")
    return mx.fast.metal_kernel(
        name=f"exl3_moe_gu_fromx_b{bits}_h{int(is_half)}_cb{cb}_l{lim_tag}_u{u_step}_tk{top_k}",
        input_names=["x", "suh_g", "suh_u", "trellis_g", "svh_g", "trellis_u", "svh_u", "suh_d", "indices"],
        output_names=["act_h"],
        header=_EXL3_METAL_HEADER,
        source=source,
    )


@lru_cache(maxsize=64)
def _get_moe_gate_up_splitk_from_x_s1_kernel(
    bits: int,
    is_half: bool,
    cb: int,
    u_step: int,
    k_splits: int,
    top_k: int,
):
    """Split-K Stage 1 with inline Hadamard-128 into 1KB SRAM (eliminates separate hadamard_128_dual_broadcast_indexed!)."""
    nw = 4 * (2 * bits + 1) if is_half else 8 * bits
    is_half_str = "true" if is_half else "false"
    assert k_splits == 4  # 2048 / 4 = 512 = 4 Hadamard-128 blocks = 4 warps in 256-thr TG!
    if cb == 2:
        loop_body = f"""
        float2 acc0 = float2(0.0f), acc1 = float2(0.0f), x_sum = float2(0.0f);
        const device uint32_t* ptr = trellis + tile_offset + k_start * 8u * NW;
        for (uint kt = 0u; kt < 32u; kt += {u_step}u) {{
            #pragma unroll
            for (uint u = 0u; u < {u_step}u; ++u, ptr += 8u * NW) {{
                uint32_t w[8];
                exl3_extract_w8_dev<BITS, IS_HALF>(ptr, plan, w);
                uint kb = (kt + u) * 16u + r0;
                float2 x01 = float2(float(s_xh[kb]), float(s_xh[kb + 1u]));
                float2 x23 = float2(float(s_xh[kb + 8u]), float(s_xh[kb + 9u]));
                x_sum += x01 + x23;
                acc0 = fma(float2(exl3_mul1_raw_2(w[0], w[1])), x01, acc0);
                acc0 = fma(float2(exl3_mul1_raw_2(w[2], w[3])), x23, acc0);
                acc1 = fma(float2(exl3_mul1_raw_2(w[4], w[5])), x01, acc1);
                acc1 = fma(float2(exl3_mul1_raw_2(w[6], w[7])), x23, acc1);
            }}
        }}
        float xs = x_sum.x + x_sum.y;
        float a0 = (acc0.x + acc0.y) * 6.9296875f + xs * (-10.3828125f);
        float a1 = (acc1.x + acc1.y) * 6.9296875f + xs * (-10.3828125f);
        """
    else:
        loop_body = f"""
        float2 acc0 = float2(0.0f), acc1 = float2(0.0f);
        const device uint32_t* ptr = trellis + tile_offset + k_start * 8u * NW;
        for (uint kt = 0u; kt < 32u; kt += {u_step}u) {{
            half2 h0 = half2(0.0h), h1 = half2(0.0h);
            #pragma unroll
            for (uint u = 0u; u < {u_step}u; ++u, ptr += 8u * NW) {{
                uint32_t w[8];
                exl3_extract_w8_dev<BITS, IS_HALF>(ptr, plan, w);
                uint kb = (kt + u) * 16u + r0;
                half2 x01 = half2(s_xh[kb], s_xh[kb + 1u]);
                half2 x23 = half2(s_xh[kb + 8u], s_xh[kb + 9u]);
                h0 = fma(exl3_decode_2<CB>(w[0], w[1]), x01, h0);
                h0 = fma(exl3_decode_2<CB>(w[2], w[3]), x23, h0);
                h1 = fma(exl3_decode_2<CB>(w[4], w[5]), x01, h1);
                h1 = fma(exl3_decode_2<CB>(w[6], w[7]), x23, h1);
            }}
            acc0 += float2(h0); acc1 += float2(h1);
        }}
        float a0 = acc0.x + acc0.y, a1 = acc1.x + acc1.y;
        """

    source = f"""
        constexpr int BITS = {bits};
        constexpr bool IS_HALF = {is_half_str};
        constexpr int CB = {cb};
        constexpr uint NW = {nw}u;
        constexpr uint K_SPLITS = {k_splits}u;
        constexpr uint TOP_K = {top_k}u;

        uint tid = thread_position_in_threadgroup.x; // 0..255 (8 warps)
        uint lane = tid & 31u;
        uint sub_n = tid >> 5;
        uint n_block = threadgroup_position_in_grid.x;
        uint slot_gu = threadgroup_position_in_grid.y;
        uint ks = threadgroup_position_in_grid.z;    // 0..3

        uint slot = slot_gu >> 1;
        uint is_up = slot_gu & 1u;
        uint expert = uint(indices[slot]);
        uint row_m = slot / TOP_K;
        uint n_blocks = uint(trellis_g_shape[1]);
        uint out_dim = n_blocks * 128u;
        uint k_start = ks * 32u;

        threadgroup T s_xh[512];
        const device T* suh = is_up ? suh_u : suh_g;
        if (sub_n < 4u) {{
            uint loc = sub_n * 128u + lane * 4u;
            uint col_h = ks * 512u + loc;
            uint xb = row_m * 2048u + col_h;
            uint sb = expert * 2048u + col_h;
            float v0 = float(x[xb + 0u]) * float(suh[sb + 0u]);
            float v1 = float(x[xb + 1u]) * float(suh[sb + 1u]);
            float v2 = float(x[xb + 2u]) * float(suh[sb + 2u]);
            float v3 = float(x[xb + 3u]) * float(suh[sb + 3u]);
            fwht_128_simd(v0, v1, v2, v3, lane);
            s_xh[loc + 0u] = T(v0); s_xh[loc + 1u] = T(v1);
            s_xh[loc + 2u] = T(v2); s_xh[loc + 3u] = T(v3);
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const device uint32_t* trellis = is_up ? trellis_u : trellis_g;
        Exl3LanePlan plan = make_lane_plan<BITS, IS_HALF>(lane);
        uint r0 = (lane & 3u) * 2u;
        uint c0 = lane >> 2;
        uint c1 = c0 + 8u;
        uint tile_offset = ((expert * n_blocks + n_block) * 128u * 8u + sub_n) * NW;

        {loop_body}

        a0 += simd_shuffle_xor(a0, 1); a0 += simd_shuffle_xor(a0, 2);
        a1 += simd_shuffle_xor(a1, 1); a1 += simd_shuffle_xor(a1, 2);
        if ((lane & 3u) == 0u) {{
            uint pbase = ((slot * 2u + is_up) * K_SPLITS + ks) * out_dim + n_block * 128u + sub_n * 16u;
            partials[pbase + c0] = a0;
            partials[pbase + c1] = a1;
        }}
    """
    return mx.fast.metal_kernel(
        name=f"exl3_moe_gu_sk_fromx_s1_b{bits}_h{int(is_half)}_cb{cb}_u{u_step}_ks{k_splits}_tk{top_k}",
        input_names=["x", "suh_g", "suh_u", "trellis_g", "trellis_u", "indices"],
        output_names=["partials"],
        header=_EXL3_METAL_HEADER,
        source=source,
    )


def exl3_moe_gate_up_swiglu_from_x(
    x: mx.array,
    suh_gate: mx.array,
    suh_up: mx.array,
    trellis_gate: mx.array,
    svh_gate: mx.array,
    trellis_up: mx.array,
    svh_up: mx.array,
    suh_down: mx.array,
    indices: mx.array,
    codebook: Codebook = Codebook.MUL1,
    swiglu_limit: float = 0.0,
    *,
    spec: Any = None,
    n_blocks: int | None = None,
    k_tiles: int | None = None,
) -> mx.array:
    """Fused inline-Hadamard MoE gate+up+SwiGLU+down_prehad directly from `x` (in_dim=2048)."""
    if spec is None or n_blocks is None or k_tiles is None:
        _, n_blocks, k_tiles, _, packed_u16 = trellis_gate.shape
        spec = bitrate_from_trellis_width(packed_u16)
    out_features = n_blocks * 128
    top_k = indices.shape[-1]
    slots = indices.size
    rows = slots // top_k
    x2d = x.reshape(rows, 2048)
    idx1d = indices.reshape(slots)
    if idx1d.dtype != mx.uint32:
        idx1d = idx1d.astype(mx.uint32)
    tg_u32 = trellis_gate.view(mx.uint32) if trellis_gate.dtype != mx.uint32 else trellis_gate
    tu_u32 = trellis_up.view(mx.uint32) if trellis_up.dtype != mx.uint32 else trellis_up
    total_blocks = n_blocks * slots

    if total_blocks <= 32 and k_tiles == 128:
        k_s1 = _get_moe_gate_up_splitk_from_x_s1_kernel(spec.bits, spec.is_half, int(codebook), 4, 4, top_k)
        (partials,) = k_s1(
            inputs=[x2d, suh_gate, suh_up, tg_u32, tu_u32, idx1d],
            template=[("T", x.dtype)],
            grid=(n_blocks * 256, slots * 2, 4),
            threadgroup=(256, 1, 1),
            output_shapes=[(slots, 2, 4, out_features)],
            output_dtypes=[mx.float32],
        )
        k_s2 = _get_moe_gate_up_splitk_s2_kernel(float(swiglu_limit), 4)
        (act_h,) = k_s2(
            inputs=[partials, svh_gate, svh_up, suh_down, idx1d],
            template=[("T", x.dtype)],
            grid=(n_blocks * 32, slots, 1),
            threadgroup=(32, 1, 1),
            output_shapes=[(slots, out_features)],
            output_dtypes=[x.dtype],
        )
        return act_h

    kernel = _get_moe_gate_up_from_x_kernel(
        spec.bits, spec.is_half, int(codebook), float(swiglu_limit), 4, top_k
    )
    (act_h,) = kernel(
        inputs=[x2d, suh_gate, suh_up, tg_u32, svh_gate, tu_u32, svh_up, suh_down, idx1d],
        template=[("T", x.dtype)],
        grid=(n_blocks * 512, slots, 1),
        threadgroup=(512, 1, 1),
        output_shapes=[(slots, out_features)],
        output_dtypes=[x.dtype],
    )
    return act_h


# ---------------------------------------------------------------------------
# 7b. Expert-Deduplicated Full-Saturation MoE Kernels (M = 1..6 decode rows):
#     - `exl3_moe_gate_up_dedup_from_x`: reads each unique expert's gate/up
#       trellis ONCE across all M rows (saves 29-41% DRAM at M=3..4 + 256-thread
#       high-occupancy Split-K TGs).
#     - `exl3_moe_down_dedup_weighted_sum`: 16 x U TGs (128 TGs at M=1 vs 16,
#       272 TGs at M=3 vs 48!) + reads each unique expert's down trellis ONCE,
#       followed by an L2-resident slot reduction + shared_expert fusion.
# ---------------------------------------------------------------------------

@lru_cache(maxsize=64)
def _get_moe_gu_dedup_s1_kernel(
    bits: int, is_half: bool, cb: int, u_step: int, k_splits: int, max_m: int
):
    nw = 4 * (2 * bits + 1) if is_half else 8 * bits
    is_half_str = "true" if is_half else "false"
    chunk = 2048 // k_splits
    k_per_split = 128 // k_splits
    n_had_warps = chunk // 128
    assert k_per_split % u_step == 0 and n_had_warps <= 8

    def _emit_scalar_branch(c_fixed: int) -> str:
        """Emit 100% scalar-register unrolled EXL3 loop (ZERO Metal stack spills!)."""
        if cb == 2:
            decls = ", ".join(
                f"acc0_{c} = float2(0.0f), acc1_{c} = float2(0.0f), xs_{c} = float2(0.0f)"
                for c in range(c_fixed)
            )
            fmas = "\n".join(
                f"""                    {{
                        uint cb_{c} = {c}u * CHUNK + kb;
                        float2 x01 = float2(float(s_xh[cb_{c}]), float(s_xh[cb_{c} + 1u]));
                        float2 x23 = float2(float(s_xh[cb_{c} + 8u]), float(s_xh[cb_{c} + 9u]));
                        xs_{c} += x01 + x23;
                        acc0_{c} = fma(d01, x01, fma(d23, x23, acc0_{c}));
                        acc1_{c} = fma(d45, x01, fma(d67, x23, acc1_{c}));
                    }}"""
                for c in range(c_fixed)
            )
            stores = "\n".join(
                f"""            {{
                float xst = xs_{c}.x + xs_{c}.y;
                float a0 = (acc0_{c}.x + acc0_{c}.y) * 6.9296875f + xst * (-10.3828125f);
                float a1 = (acc1_{c}.x + acc1_{c}.y) * 6.9296875f + xst * (-10.3828125f);
                a0 += simd_shuffle_xor(a0, 1); a0 += simd_shuffle_xor(a0, 2);
                a1 += simd_shuffle_xor(a1, 1); a1 += simd_shuffle_xor(a1, 2);
                if ((lane & 3u) == 0u) {{
                    uint pbase = ((r_slots[{c}] * 2u + is_up) * K_SPLITS + ks) * out_dim + n_block * 128u + sub_n * 16u;
                    partials[pbase + c0] = a0;
                    partials[pbase + c1] = a1;
                }}
            }}"""
                for c in range(c_fixed)
            )
            return f"""
            float2 {decls};
            const device uint32_t* ptr = tile_ptr + k_start * 8u * NW;
            for (uint kt = 0u; kt < {k_per_split}u; kt += {u_step}u) {{
                #pragma unroll
                for (uint u = 0u; u < {u_step}u; ++u, ptr += 8u * NW) {{
                    uint32_t w[8];
                    exl3_extract_w8_dev<BITS, IS_HALF>(ptr, plan, w);
                    float2 d01 = float2(exl3_mul1_raw_2(w[0], w[1]));
                    float2 d23 = float2(exl3_mul1_raw_2(w[2], w[3]));
                    float2 d45 = float2(exl3_mul1_raw_2(w[4], w[5]));
                    float2 d67 = float2(exl3_mul1_raw_2(w[6], w[7]));
                    uint kb = (kt + u) * 16u + r0;
{fmas}
                }}
            }}
{stores}"""
        else:
            decls = ", ".join(
                f"acc0_{c} = float2(0.0f), acc1_{c} = float2(0.0f)" for c in range(c_fixed)
            )
            h_decls = ", ".join(
                f"h0_{c} = half2(0.0h), h1_{c} = half2(0.0h)" for c in range(c_fixed)
            )
            fmas = "\n".join(
                f"""                    {{
                        uint cb_{c} = {c}u * CHUNK + kb;
                        half2 x01 = half2(half(s_xh[cb_{c}]), half(s_xh[cb_{c} + 1u]));
                        half2 x23 = half2(half(s_xh[cb_{c} + 8u]), half(s_xh[cb_{c} + 9u]));
                        h0_{c} = fma(d01, x01, fma(d23, x23, h0_{c}));
                        h1_{c} = fma(d45, x01, fma(d67, x23, h1_{c}));
                    }}"""
                for c in range(c_fixed)
            )
            h_adds = " ".join(
                f"acc0_{c} += float2(h0_{c}); acc1_{c} += float2(h1_{c});" for c in range(c_fixed)
            )
            stores = "\n".join(
                f"""            {{
                float a0 = acc0_{c}.x + acc0_{c}.y, a1 = acc1_{c}.x + acc1_{c}.y;
                a0 += simd_shuffle_xor(a0, 1); a0 += simd_shuffle_xor(a0, 2);
                a1 += simd_shuffle_xor(a1, 1); a1 += simd_shuffle_xor(a1, 2);
                if ((lane & 3u) == 0u) {{
                    uint pbase = ((r_slots[{c}] * 2u + is_up) * K_SPLITS + ks) * out_dim + n_block * 128u + sub_n * 16u;
                    partials[pbase + c0] = a0;
                    partials[pbase + c1] = a1;
                }}
            }}"""
                for c in range(c_fixed)
            )
            return f"""
            float2 {decls};
            const device uint32_t* ptr = tile_ptr + k_start * 8u * NW;
            for (uint kt = 0u; kt < {k_per_split}u; kt += {u_step}u) {{
                half2 {h_decls};
                #pragma unroll
                for (uint u = 0u; u < {u_step}u; ++u, ptr += 8u * NW) {{
                    uint32_t w[8];
                    exl3_extract_w8_dev<BITS, IS_HALF>(ptr, plan, w);
                    half2 d01 = exl3_decode_2<CB>(w[0], w[1]);
                    half2 d23 = exl3_decode_2<CB>(w[2], w[3]);
                    half2 d45 = exl3_decode_2<CB>(w[4], w[5]);
                    half2 d67 = exl3_decode_2<CB>(w[6], w[7]);
                    uint kb = (kt + u) * 16u + r0;
{fmas}
                }}
                {h_adds}
            }}
{stores}"""

    branches = [f"if (cnt == 1u) {{{_emit_scalar_branch(1)}\n        }}"]
    for cf in range(2, max_m + 1):
        branches.append(f"else if (cnt == {cf}u) {{{_emit_scalar_branch(cf)}\n        }}")
    dispatch_code = " ".join(branches)

    source = f"""
        constexpr int BITS = {bits};
        constexpr bool IS_HALF = {is_half_str};
        constexpr int CB = {cb};
        constexpr uint NW = {nw}u;
        constexpr uint K_SPLITS = {k_splits}u;
        constexpr uint MAX_M = {max_m}u;
        constexpr uint CHUNK = {chunk}u;

        uint u_idx = threadgroup_position_in_grid.y >> 1;
        uint expert = uniq_exp[u_idx];
        if (expert == 0xFFFFFFFFu) return;

        uint tid = thread_position_in_threadgroup.x;
        uint lane = tid & 31u;
        uint sub_n = tid >> 5;
        uint n_block = threadgroup_position_in_grid.x;
        uint is_up = threadgroup_position_in_grid.y & 1u;
        uint ks = threadgroup_position_in_grid.z;

        uint r_rows[MAX_M];
        uint r_slots[MAX_M];
        uint cnt = 0u;
        #pragma unroll
        for (uint m = 0u; m < MAX_M; ++m) {{
            int sl = uniq_slots[u_idx * MAX_M + m];
            if (sl >= 0) {{
                r_rows[cnt] = m;
                r_slots[cnt] = uint(sl);
                cnt++;
            }}
        }}
        if (cnt == 0u) return;

        uint n_blocks = uint(trellis_g_shape[1]);
        uint out_dim = n_blocks * 128u;
        uint k_start = ks * {k_per_split}u;

        threadgroup T s_xh[MAX_M * CHUNK];
        const device T* suh = is_up ? suh_u : suh_g;
        if (sub_n < {n_had_warps}u) {{
            uint loc = sub_n * 128u + lane * 4u;
            uint col_h = ks * CHUNK + loc;
            uint sb = expert * 2048u + col_h;
            float s0 = float(suh[sb + 0u]);
            float s1 = float(suh[sb + 1u]);
            float s2 = float(suh[sb + 2u]);
            float s3 = float(suh[sb + 3u]);
            for (uint c = 0u; c < cnt; ++c) {{
                uint xb = r_rows[c] * 2048u + col_h;
                float v0 = float(x[xb + 0u]) * s0;
                float v1 = float(x[xb + 1u]) * s1;
                float v2 = float(x[xb + 2u]) * s2;
                float v3 = float(x[xb + 3u]) * s3;
                fwht_128_simd(v0, v1, v2, v3, lane);
                uint dst = c * CHUNK + loc;
                s_xh[dst + 0u] = T(v0); s_xh[dst + 1u] = T(v1);
                s_xh[dst + 2u] = T(v2); s_xh[dst + 3u] = T(v3);
            }}
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const device uint32_t* trellis = is_up ? trellis_u : trellis_g;
        Exl3LanePlan plan = make_lane_plan<BITS, IS_HALF>(lane);
        uint r0 = (lane & 3u) * 2u;
        uint c0 = lane >> 2;
        uint c1 = c0 + 8u;
        const device uint32_t* tile_ptr = trellis + ((expert * n_blocks + n_block) * 128u * 8u + sub_n) * NW;

        {dispatch_code}
    """
    return mx.fast.metal_kernel(
        name=f"exl3_moe_gu_dedup_sr_s1_b{bits}_h{int(is_half)}_cb{cb}_u{u_step}_ks{k_splits}_m{max_m}",
        input_names=["x", "suh_g", "suh_u", "trellis_g", "trellis_u", "uniq_exp", "uniq_slots"],
        output_names=["partials"],
        header=_EXL3_METAL_HEADER,
        source=source,
    )


def exl3_moe_gate_up_dedup_from_x(
    x: mx.array,
    suh_gate: mx.array,
    suh_up: mx.array,
    trellis_gate: mx.array,
    svh_gate: mx.array,
    trellis_up: mx.array,
    svh_up: mx.array,
    suh_down: mx.array,
    indices: mx.array,
    uniq_exp: mx.array,
    uniq_slots: mx.array,
    codebook: Codebook = Codebook.MUL1,
    swiglu_limit: float = 0.0,
    *,
    spec: Any = None,
    n_blocks: int | None = None,
    k_tiles: int | None = None,
) -> mx.array:
    """Expert-deduplicated Split-K inline-Hadamard MoE gate+up+SwiGLU+down_prehad (M=1..6)."""
    if spec is None or n_blocks is None or k_tiles is None:
        _, n_blocks, k_tiles, _, packed_u16 = trellis_gate.shape
        spec = bitrate_from_trellis_width(packed_u16)
    out_features = n_blocks * 128
    top_k = indices.shape[-1]
    slots = indices.size
    rows = slots // top_k
    x2d = x.reshape(rows, 2048)
    idx1d = indices.reshape(slots)
    if idx1d.dtype != mx.uint32:
        idx1d = idx1d.astype(mx.uint32)
    tg_u32 = trellis_gate.view(mx.uint32) if trellis_gate.dtype != mx.uint32 else trellis_gate
    tu_u32 = trellis_up.view(mx.uint32) if trellis_up.dtype != mx.uint32 else trellis_up
    k_splits = 2 if rows >= 2 else 4

    k_s1 = _get_moe_gu_dedup_s1_kernel(spec.bits, spec.is_half, int(codebook), 4, k_splits, rows)
    (partials,) = k_s1(
        inputs=[x2d, suh_gate, suh_up, tg_u32, tu_u32, uniq_exp, uniq_slots],
        template=[("T", x.dtype)],
        grid=(n_blocks * 256, slots * 2, k_splits),
        threadgroup=(256, 1, 1),
        output_shapes=[(slots, 2, k_splits, out_features)],
        output_dtypes=[mx.float32],
    )
    k_s2 = _get_moe_gate_up_splitk_s2_kernel(float(swiglu_limit), k_splits)
    (act_h,) = k_s2(
        inputs=[partials, svh_gate, svh_up, suh_down, idx1d],
        template=[("T", x.dtype)],
        grid=(n_blocks * 32, slots, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(slots, out_features)],
        output_dtypes=[x.dtype],
    )
    return act_h


@lru_cache(maxsize=64)
def _get_moe_down_dedup_s1_kernel(
    bits: int, is_half: bool, cb: int, u_step: int, max_m: int, has_bias: bool
):
    nw = 4 * (2 * bits + 1) if is_half else 8 * bits
    is_half_str = "true" if is_half else "false"
    bias_code = (
        """
                uint bbase = expert * out_dim + col;
                v0 += float(bias[bbase + 0u]); v1 += float(bias[bbase + 1u]);
                v2 += float(bias[bbase + 2u]); v3 += float(bias[bbase + 3u]);
        """
        if has_bias
        else ""
    )

    def _emit_down_branch(c_fixed: int) -> str:
        """100% scalar-register unrolled down_proj dedup branch (ZERO Metal stack spills!)."""
        if cb == 2:
            decls = ", ".join(
                f"acc0_{c} = float2(0.0f), acc1_{c} = float2(0.0f), xs_{c} = float2(0.0f)"
                for c in range(c_fixed)
            )
            fmas = "\n".join(
                f"""                    {{
                        uint kb = r_slots[{c}] * in_dim + koff;
                        float2 x01 = float2(float(x[kb]), float(x[kb + 1u]));
                        float2 x23 = float2(float(x[kb + 8u]), float(x[kb + 9u]));
                        xs_{c} += x01 + x23;
                        acc0_{c} = fma(d01, x01, fma(d23, x23, acc0_{c}));
                        acc1_{c} = fma(d45, x01, fma(d67, x23, acc1_{c}));
                    }}"""
                for c in range(c_fixed)
            )
            fin_exprs = [
                f"float xst = xs_{c}.x + xs_{c}.y; float a0 = (acc0_{c}.x + acc0_{c}.y) * 6.9296875f + xst * (-10.3828125f); float a1 = (acc1_{c}.x + acc1_{c}.y) * 6.9296875f + xst * (-10.3828125f);"
                for c in range(c_fixed)
            ]
            loop_core = f"""
            float2 {decls};
            const device uint32_t* ptr = tile_ptr;
            for (uint kt = 0u; kt < k_tiles; kt += {u_step}u) {{
                #pragma unroll
                for (uint u = 0u; u < {u_step}u; ++u, ptr += 8u * NW) {{
                    uint32_t w[8];
                    exl3_extract_w8_dev<BITS, IS_HALF>(ptr, plan, w);
                    float2 d01 = float2(exl3_mul1_raw_2(w[0], w[1]));
                    float2 d23 = float2(exl3_mul1_raw_2(w[2], w[3]));
                    float2 d45 = float2(exl3_mul1_raw_2(w[4], w[5]));
                    float2 d67 = float2(exl3_mul1_raw_2(w[6], w[7]));
                    uint koff = (kt + u) * 16u + r0;
{fmas}
                }}
            }}"""
        else:
            decls = ", ".join(
                f"acc0_{c} = float2(0.0f), acc1_{c} = float2(0.0f)" for c in range(c_fixed)
            )
            h_decls = ", ".join(
                f"h0_{c} = half2(0.0h), h1_{c} = half2(0.0h)" for c in range(c_fixed)
            )
            fmas = "\n".join(
                f"""                    {{
                        uint kb = r_slots[{c}] * in_dim + koff;
                        half2 x01 = half2(half(x[kb]), half(x[kb + 1u]));
                        half2 x23 = half2(half(x[kb + 8u]), half(x[kb + 9u]));
                        h0_{c} = fma(d01, x01, fma(d23, x23, h0_{c}));
                        h1_{c} = fma(d45, x01, fma(d67, x23, h1_{c}));
                    }}"""
                for c in range(c_fixed)
            )
            h_adds = " ".join(
                f"acc0_{c} += float2(h0_{c}); acc1_{c} += float2(h1_{c});" for c in range(c_fixed)
            )
            fin_exprs = [
                f"float a0 = acc0_{c}.x + acc0_{c}.y; float a1 = acc1_{c}.x + acc1_{c}.y;"
                for c in range(c_fixed)
            ]
            loop_core = f"""
            float2 {decls};
            const device uint32_t* ptr = tile_ptr;
            for (uint kt = 0u; kt < k_tiles; kt += {u_step}u) {{
                half2 {h_decls};
                #pragma unroll
                for (uint u = 0u; u < {u_step}u; ++u, ptr += 8u * NW) {{
                    uint32_t w[8];
                    exl3_extract_w8_dev<BITS, IS_HALF>(ptr, plan, w);
                    half2 d01 = exl3_decode_2<CB>(w[0], w[1]);
                    half2 d23 = exl3_decode_2<CB>(w[2], w[3]);
                    half2 d45 = exl3_decode_2<CB>(w[4], w[5]);
                    half2 d67 = exl3_decode_2<CB>(w[6], w[7]);
                    uint koff = (kt + u) * 16u + r0;
{fmas}
                }}
                {h_adds}
            }}"""

        epilogues = []
        for c in range(c_fixed):
            epilogues.append(
                f"""            {{
                {fin_exprs[c]}
                a0 += simd_shuffle_xor(a0, 1); a0 += simd_shuffle_xor(a0, 2);
                a1 += simd_shuffle_xor(a1, 1); a1 += simd_shuffle_xor(a1, 2);
                if ((lane & 3u) == 0u) {{
                    s_out[sub_n * 16u + c0] = a0;
                    s_out[sub_n * 16u + c1] = a1;
                }}
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (sub_n == 0u) {{
                    float v0 = s_out[lane * 4u + 0u];
                    float v1 = s_out[lane * 4u + 1u];
                    float v2 = s_out[lane * 4u + 2u];
                    float v3 = s_out[lane * 4u + 3u];
                    fwht_128_simd(v0, v1, v2, v3, lane);
                    v0 *= sv0; v1 *= sv1; v2 *= sv2; v3 *= sv3;
                    {bias_code}
                    float w_e = r_w[{c}];
                    uint ob = r_slots[{c}] * out_dim + col;
                    slot_out[ob + 0u] = T(v0 * w_e);
                    slot_out[ob + 1u] = T(v1 * w_e);
                    slot_out[ob + 2u] = T(v2 * w_e);
                    slot_out[ob + 3u] = T(v3 * w_e);
                }}
                {"" if c == c_fixed - 1 else "threadgroup_barrier(mem_flags::mem_threadgroup);"}
            }}"""
            )
        return loop_core + "\n" + "\n".join(epilogues)

    branches = [f"if (cnt == 1u) {{{_emit_down_branch(1)}\n        }}"]
    for cf in range(2, max_m + 1):
        branches.append(f"else if (cnt == {cf}u) {{{_emit_down_branch(cf)}\n        }}")
    dispatch_code = " ".join(branches)

    inputs = ["x", "trellis", "svh", "uniq_exp", "uniq_slots", "uniq_weights"]
    if has_bias:
        inputs.append("bias")

    source = f"""
        constexpr int BITS = {bits};
        constexpr bool IS_HALF = {is_half_str};
        constexpr int CB = {cb};
        constexpr uint NW = {nw}u;
        constexpr uint MAX_M = {max_m}u;

        uint u_idx = threadgroup_position_in_grid.y;
        uint expert = uniq_exp[u_idx];
        if (expert == 0xFFFFFFFFu) return;

        uint tid = thread_position_in_threadgroup.x;
        uint lane = tid & 31u;
        uint sub_n = tid >> 5;
        uint n_block = threadgroup_position_in_grid.x;

        uint r_slots[MAX_M];
        float r_w[MAX_M];
        uint cnt = 0u;
        #pragma unroll
        for (uint m = 0u; m < MAX_M; ++m) {{
            int sl = uniq_slots[u_idx * MAX_M + m];
            if (sl >= 0) {{
                r_slots[cnt] = uint(sl);
                r_w[cnt] = float(uniq_weights[u_idx * MAX_M + m]);
                cnt++;
            }}
        }}
        if (cnt == 0u) return;

        uint n_blocks = uint(trellis_shape[1]);
        uint k_tiles = uint(trellis_shape[2]);
        uint in_dim = k_tiles * 16u;
        uint out_dim = n_blocks * 128u;
        uint col = n_block * 128u + lane * 4u;

        Exl3LanePlan plan = make_lane_plan<BITS, IS_HALF>(lane);
        uint r0 = (lane & 3u) * 2u;
        uint c0 = lane >> 2;
        uint c1 = c0 + 8u;
        const device uint32_t* tile_ptr = trellis + (((expert * n_blocks + n_block) * k_tiles * 8u) + sub_n) * NW;
        threadgroup float s_out[128];

        uint sbase = expert * out_dim + col;
        float sv0 = 0.0f, sv1 = 0.0f, sv2 = 0.0f, sv3 = 0.0f;
        if (sub_n == 0u) {{
            sv0 = float(svh[sbase + 0u]); sv1 = float(svh[sbase + 1u]);
            sv2 = float(svh[sbase + 2u]); sv3 = float(svh[sbase + 3u]);
        }}

        {dispatch_code}
    """
    return mx.fast.metal_kernel(
        name=f"exl3_moe_down_dedup_sr_s1_b{bits}_h{int(is_half)}_cb{cb}_u{u_step}_m{max_m}_bi{int(has_bias)}",
        input_names=inputs,
        output_names=["slot_out"],
        header=_EXL3_METAL_HEADER,
        source=source,
    )


@lru_cache(maxsize=8)
def _get_moe_down_reduce_shared_kernel(top_k: int, out_dim: int, has_shared: bool, is_fp16: bool):
    """L2-hot slot_out reduction over top_k + optional shared * sigmoid(shared_gate)."""
    inputs = ["slot_out"]
    if has_shared:
        inputs.extend(["shared", "shared_gate"])
    if is_fp16:
        sum_code = f"""
        const device half4* so4 = (const device half4*)(slot_out + row * {top_k * out_dim}u);
        float4 acc = float4(0.0f);
        #pragma unroll
        for (uint k = 0u; k < {top_k}u; ++k) {{
            acc += float4(so4[k * {out_dim // 4}u + idx4]);
        }}"""
        sh_code = (
            f"""
        float sg = float(shared_gate[row]);
        float s_sig = 1.0f / (1.0f + exp(-sg));
        const device half4* sh4 = (const device half4*)(shared + row * {out_dim}u);
        acc = fma(float4(sh4[idx4]), s_sig, acc);"""
            if has_shared
            else ""
        )
        store_code = f"((device half4*)(out + row * {out_dim}u))[idx4] = half4(acc);"
    else:
        sum_code = f"""
        uint col = idx4 * 4u;
        float4 acc = float4(0.0f);
        #pragma unroll
        for (uint k = 0u; k < {top_k}u; ++k) {{
            const device T* sp = slot_out + (row * {top_k}u + k) * {out_dim}u + col;
            acc += float4(float(sp[0]), float(sp[1]), float(sp[2]), float(sp[3]));
        }}"""
        sh_code = (
            f"""
        float sg = float(shared_gate[row]);
        float s_sig = 1.0f / (1.0f + exp(-sg));
        const device T* shp = shared + row * {out_dim}u + col;
        acc = fma(float4(float(shp[0]), float(shp[1]), float(shp[2]), float(shp[3])), s_sig, acc);"""
            if has_shared
            else ""
        )
        store_code = f"""
        device T* op = out + row * {out_dim}u + col;
        op[0] = T(acc.x); op[1] = T(acc.y); op[2] = T(acc.z); op[3] = T(acc.w);"""

    source = f"""
        uint idx4 = thread_position_in_grid.x;
        uint row = thread_position_in_grid.y;
        {sum_code}
        {sh_code}
        {store_code}
    """
    return mx.fast.metal_kernel(
        name=f"exl3_moe_down_red_tk{top_k}_d{out_dim}_sh{int(has_shared)}_f{int(is_fp16)}",
        input_names=inputs,
        output_names=["out"],
        source=source,
    )


@lru_cache(maxsize=16)
def _get_moe_down_reduce_sh_q6_kernel(top_k: int, out_dim: int, m_rows: int, is_fp16: bool):
    """Fused slot_out reduction + 6-bit g64 `sh_down(sh_act) * s_sig` (kills 40 sh_down launches!)."""
    assert out_dim == 2048
    if is_fp16:
        body_m = "\n".join(
            f"""        {{
            const device half4* xp = (const device half4*)(sh_act + {m}u * 512u + k_base);
            float4 x0 = float4(xp[0]), x1 = float4(xp[1]), x2 = float4(xp[2]), x3 = float4(xp[3]);
            float xs = (x0.x+x0.y+x0.z+x0.w)+(x1.x+x1.y+x1.z+x1.w)+(x2.x+x2.y+x2.z+x2.w)+(x3.x+x3.y+x3.z+x3.w);
            float acc = fma(sd, dot(q0,x0)+dot(q1,x1)+dot(q2,x2)+dot(q3,x3), bd * xs);
            acc = simd_sum(acc);
            if (lane == 0u) {{
                float tot = acc * float(s_sig[{m}u]);
                #pragma unroll
                for (uint k = 0u; k < {top_k}u; ++k) tot += float(slot_out[({m}u * {top_k}u + k) * 2048u + col]);
                out[{m}u * 2048u + col] = half(tot);
            }}
        }}"""
            for m in range(m_rows)
        )
    else:
        body_m = "\n".join(
            f"""        {{
            const device T* xp = sh_act + {m}u * 512u + k_base;
            float4 x0 = float4(float(xp[0]),float(xp[1]),float(xp[2]),float(xp[3]));
            float4 x1 = float4(float(xp[4]),float(xp[5]),float(xp[6]),float(xp[7]));
            float4 x2 = float4(float(xp[8]),float(xp[9]),float(xp[10]),float(xp[11]));
            float4 x3 = float4(float(xp[12]),float(xp[13]),float(xp[14]),float(xp[15]));
            float xs = (x0.x+x0.y+x0.z+x0.w)+(x1.x+x1.y+x1.z+x1.w)+(x2.x+x2.y+x2.z+x2.w)+(x3.x+x3.y+x3.z+x3.w);
            float acc = fma(sd, dot(q0,x0)+dot(q1,x1)+dot(q2,x2)+dot(q3,x3), bd * xs);
            acc = simd_sum(acc);
            if (lane == 0u) {{
                float tot = acc * float(s_sig[{m}u]);
                #pragma unroll
                for (uint k = 0u; k < {top_k}u; ++k) tot += float(slot_out[({m}u * {top_k}u + k) * 2048u + col]);
                out[{m}u * 2048u + col] = T(tot);
            }}
        }}"""
            for m in range(m_rows)
        )
    source = f"""
        uint tid = thread_position_in_threadgroup.x; // 0..127 (4 warps)
        uint lane = tid & 31u;
        uint warp = tid >> 5;
        uint col = threadgroup_position_in_grid.x * 4u + warp;
        uint g = lane >> 2;   // 0..7 (8 groups of 64 = 512)
        uint sub = lane & 3u; // 0..3 (16 elems/lane)
        uint k_base = lane * 16u;
        const device uint32_t* wp = wq + col * 96u + g * 12u + sub * 3u;
        uint32_t w0 = wp[0], w1 = wp[1], w2 = wp[2];
        float4 q0 = float4(w0 & 63u, (w0 >> 6u) & 63u, (w0 >> 12u) & 63u, (w0 >> 18u) & 63u);
        float4 q1 = float4((w0 >> 24u) & 63u, ((w0 >> 30u) | (w1 << 2u)) & 63u, (w1 >> 4u) & 63u, (w1 >> 10u) & 63u);
        float4 q2 = float4((w1 >> 16u) & 63u, (w1 >> 22u) & 63u, ((w1 >> 28u) | (w2 << 4u)) & 63u, (w2 >> 2u) & 63u);
        float4 q3 = float4((w2 >> 8u) & 63u, (w2 >> 14u) & 63u, (w2 >> 20u) & 63u, (w2 >> 26u) & 63u);
        float sd = float(sc[col * 8u + g]);
        float bd = float(bi[col * 8u + g]);
{body_m}
    """
    return mx.fast.metal_kernel(
        name=f"exl3_moe_down_red_sh_q6_tk{top_k}_m{m_rows}_f{int(is_fp16)}",
        input_names=["slot_out", "sh_act", "s_sig", "wq", "sc", "bi"],
        output_names=["out"],
        source=source,
    )


def exl3_moe_down_dedup_weighted_sum(
    x: mx.array,
    trellis: mx.array,
    svh: mx.array,
    uniq_exp: mx.array,
    uniq_slots: mx.array,
    uniq_weights: mx.array,
    rows: int,
    top_k: int,
    codebook: Codebook = Codebook.MUL1,
    *,
    shared: mx.array | None = None,
    shared_gate: mx.array | None = None,
    shared_q6: tuple[mx.array, mx.array, mx.array, mx.array, mx.array] | None = None,
    bias: mx.array | None = None,
    spec: Any = None,
    n_blocks: int | None = None,
    k_tiles: int | None = None,
    out_features: int | None = None,
) -> mx.array:
    """Full-saturation expert-deduplicated MoE down_proj + weighted sum + shared_expert."""
    if spec is None or n_blocks is None or k_tiles is None:
        _, n_blocks, k_tiles, _, packed_u16 = trellis.shape
        spec = bitrate_from_trellis_width(packed_u16)
    if out_features is None:
        out_features = n_blocks * 128
    slots = rows * top_k
    in_features = k_tiles * 16
    x2d = x.reshape(slots, in_features)
    t_u32 = trellis.view(mx.uint32) if trellis.dtype != mx.uint32 else trellis
    u_step = 4 if k_tiles % 4 == 0 else (2 if k_tiles % 2 == 0 else 1)

    s1_in = [x2d, t_u32, svh, uniq_exp, uniq_slots, uniq_weights]
    if bias is not None:
        s1_in.append(bias)
    k_s1 = _get_moe_down_dedup_s1_kernel(
        spec.bits, spec.is_half, int(codebook), u_step, rows, bias is not None
    )
    (slot_out,) = k_s1(
        inputs=s1_in,
        template=[("T", x.dtype)],
        grid=(n_blocks * 256, slots, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(slots, out_features)],
        output_dtypes=[x.dtype],
    )

    if shared_q6 is not None and out_features == 2048:
        sh_act, s_sig, dn_w, dn_s, dn_b = shared_q6
        k_red = _get_moe_down_reduce_sh_q6_kernel(top_k, out_features, rows, x.dtype == mx.float16)
        (out,) = k_red(
            inputs=[slot_out, sh_act, s_sig, dn_w, dn_s, dn_b],
            template=[("T", x.dtype)],
            grid=(512 * 128, 1, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(rows, out_features)],
            output_dtypes=[x.dtype],
        )
        return out

    has_shared = shared is not None and shared_gate is not None
    r_in = [slot_out]
    if has_shared:
        assert shared is not None and shared_gate is not None
        r_in.append(mx.contiguous(shared.reshape(rows, out_features)))
        r_in.append(mx.contiguous(shared_gate.reshape(rows)))
    k_red = _get_moe_down_reduce_shared_kernel(top_k, out_features, has_shared, x.dtype == mx.float16)
    (out,) = k_red(
        inputs=r_in,
        template=[("T", x.dtype)],
        grid=(out_features // 4, rows, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(rows, out_features)],
        output_dtypes=[x.dtype],
    )
    return out


# ---------------------------------------------------------------------------
# 8. Fused Dense MLP Pipeline (for shared experts + dense SwiGLU layers):
#    Step 1: `hadamard_128_dual` (reads x ONCE -> outputs xh_gate, xh_up)
#    Step 2: `exl3_dense_gate_up_swiglu_prehad` (Split-K parallel gate+up on
#            grid.z = rows*2 -> fused SwiGLU + down_proj pre-Hadamard)
# ---------------------------------------------------------------------------

@lru_cache(maxsize=2)
def _get_hadamard_dual_kernel():
    source = """
        uint lane = thread_position_in_threadgroup.x;
        uint blk = threadgroup_position_in_grid.x;
        uint row = threadgroup_position_in_grid.y;
        uint dim = uint(x_shape[1]);
        uint col = blk * 128u + lane * 4u;
        uint base = row * dim + col;

        float x0 = float(x[base + 0u]), x1 = float(x[base + 1u]);
        float x2 = float(x[base + 2u]), x3 = float(x[base + 3u]);

        float g0 = x0 * float(suh_g[col + 0u]), g1 = x1 * float(suh_g[col + 1u]);
        float g2 = x2 * float(suh_g[col + 2u]), g3 = x3 * float(suh_g[col + 3u]);
        fwht_128_simd(g0, g1, g2, g3, lane);
        xh_g[base + 0u] = T(g0); xh_g[base + 1u] = T(g1);
        xh_g[base + 2u] = T(g2); xh_g[base + 3u] = T(g3);

        float u0 = x0 * float(suh_u[col + 0u]), u1 = x1 * float(suh_u[col + 1u]);
        float u2 = x2 * float(suh_u[col + 2u]), u3 = x3 * float(suh_u[col + 3u]);
        fwht_128_simd(u0, u1, u2, u3, lane);
        xh_u[base + 0u] = T(u0); xh_u[base + 1u] = T(u1);
        xh_u[base + 2u] = T(u2); xh_u[base + 3u] = T(u3);
    """
    return mx.fast.metal_kernel(
        name="exl3_had128_dual",
        input_names=["x", "suh_g", "suh_u"],
        output_names=["xh_g", "xh_u"],
        header=_EXL3_METAL_HEADER,
        source=source,
    )


def hadamard_128_dual(
    x: mx.array,
    suh_gate: mx.array,
    suh_up: mx.array,
) -> tuple[mx.array, mx.array]:
    """Compute pre-Hadamarded (xh_gate, xh_up) for dense MLP in a single Metal dispatch."""
    dim = x.shape[-1]
    x2d = mx.contiguous(x.reshape(-1, dim))
    rows = x2d.shape[0]
    kernel = _get_hadamard_dual_kernel()
    xh_g, xh_u = kernel(
        inputs=[x2d, mx.contiguous(suh_gate), mx.contiguous(suh_up)],
        template=[("T", x.dtype)],
        grid=((dim // HADAMARD_BLOCK_SIZE) * 32, rows, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(rows, dim), (rows, dim)],
        output_dtypes=[x.dtype, x.dtype],
    )
    return xh_g, xh_u


@lru_cache(maxsize=128)
def _get_dense_gu_splitk_s1_kernel(
    bits: int,
    is_half: bool,
    cb: int,
    split_k: int,
    u_step: int,
):
    nw = 4 * (2 * bits + 1) if is_half else 8 * bits
    is_half_str = "true" if is_half else "false"
    if cb == 2:
        loop_code = f"""
        float2 x_sum = float2(0.0f);
        for (uint k_tile = k_start; k_tile < k_end; k_tile += {u_step}u) {{
            #pragma unroll
            for (uint u = 0u; u < {u_step}u; ++u, tile_ptr += 8u * NW) {{
                uint32_t win[8];
                exl3_extract_w8_dev<BITS, IS_HALF>(tile_ptr, plan, win);
                uint k_base = x_row_base + (k_tile + u) * 16u + r0;
                float2 x01 = float2(load_half2(x_buf + k_base));
                float2 x23 = float2(load_half2(x_buf + k_base + 8u));
                x_sum += x01 + x23;
                acc0_v = fma(float2(exl3_mul1_raw_2(win[0], win[1])), x01, acc0_v);
                acc0_v = fma(float2(exl3_mul1_raw_2(win[2], win[3])), x23, acc0_v);
                acc1_v = fma(float2(exl3_mul1_raw_2(win[4], win[5])), x01, acc1_v);
                acc1_v = fma(float2(exl3_mul1_raw_2(win[6], win[7])), x23, acc1_v);
            }}
        }}
        float xs = x_sum.x + x_sum.y;
        float acc0 = (acc0_v.x + acc0_v.y) * 6.9296875f + xs * (-10.3828125f);
        float acc1 = (acc1_v.x + acc1_v.y) * 6.9296875f + xs * (-10.3828125f);
        """
    else:
        loop_code = f"""
        for (uint k_tile = k_start; k_tile < k_end; k_tile += {u_step}u) {{
            half2 hacc0 = half2(0.0h), hacc1 = half2(0.0h);
            #pragma unroll
            for (uint u = 0u; u < {u_step}u; ++u, tile_ptr += 8u * NW) {{
                uint32_t win[8];
                exl3_extract_w8_dev<BITS, IS_HALF>(tile_ptr, plan, win);
                uint k_base = x_row_base + (k_tile + u) * 16u + r0;
                half2 x01 = load_half2(x_buf + k_base);
                half2 x23 = load_half2(x_buf + k_base + 8u);
                hacc0 = fma(exl3_decode_2<CB>(win[0], win[1]), x01, hacc0);
                hacc0 = fma(exl3_decode_2<CB>(win[2], win[3]), x23, hacc0);
                hacc1 = fma(exl3_decode_2<CB>(win[4], win[5]), x01, hacc1);
                hacc1 = fma(exl3_decode_2<CB>(win[6], win[7]), x23, hacc1);
            }}
            acc0_v += float2(hacc0); acc1_v += float2(hacc1);
        }}
        float acc0 = acc0_v.x + acc0_v.y;
        float acc1 = acc1_v.x + acc1_v.y;
        """

    source = f"""
        constexpr int BITS = {bits};
        constexpr bool IS_HALF = {is_half_str};
        constexpr int CB = {cb};
        constexpr uint NW = {nw}u;
        constexpr uint SPLIT_K = {split_k}u;

        uint tid = thread_position_in_threadgroup.x;
        uint lane = tid & 31u;
        uint sub_n = tid >> 5;
        uint n_block = threadgroup_position_in_grid.x;
        uint k_part = threadgroup_position_in_grid.y;
        uint rz = threadgroup_position_in_grid.z;
        uint row = rz >> 1;
        uint is_up = rz & 1u;

        uint n_blocks = uint(tg_shape[0]);
        uint k_tiles = uint(tg_shape[1]);
        uint in_dim = k_tiles * 16u;
        uint out_dim = n_blocks * 128u;

        uint k_per = k_tiles / SPLIT_K;
        uint k_start = k_part * k_per;
        uint k_end = k_start + k_per;

        Exl3LanePlan plan = make_lane_plan<BITS, IS_HALF>(lane);
        uint r0 = (lane & 3u) * 2u;
        uint c0 = lane >> 2;
        uint c1 = c0 + 8u;

        const device T* x_buf = (is_up == 0u) ? xh_g : xh_u;
        const device uint32_t* t_buf = (is_up == 0u) ? tg : tu;

        float2 acc0_v = float2(0.0f), acc1_v = float2(0.0f);
        uint x_row_base = row * in_dim;
        const device uint32_t* tile_ptr = t_buf + ((n_block * k_tiles + k_start) * 8u + sub_n) * NW;

        {loop_code}

        acc0 += simd_shuffle_xor(acc0, 1); acc0 += simd_shuffle_xor(acc0, 2);
        acc1 += simd_shuffle_xor(acc1, 1); acc1 += simd_shuffle_xor(acc1, 2);

        if ((lane & 3u) == 0u) {{
            uint p_base = (rz * SPLIT_K + k_part) * out_dim + n_block * 128u + sub_n * 16u;
            partials[p_base + c0] = acc0;
            partials[p_base + c1] = acc1;
        }}
    """
    return mx.fast.metal_kernel(
        name=f"exl3_dense_gu_s1_b{bits}_h{int(is_half)}_cb{cb}_sk{split_k}_u{u_step}",
        input_names=["xh_g", "xh_u", "tg", "tu"],
        output_names=["partials"],
        header=_EXL3_METAL_HEADER,
        source=source,
    )


@lru_cache(maxsize=32)
def _get_dense_gu_splitk_s2_kernel(split_k: int, swiglu_limit: float):
    clamp_code = f"""
        g0 = min(g0, {swiglu_limit}f); g1 = min(g1, {swiglu_limit}f);
        g2 = min(g2, {swiglu_limit}f); g3 = min(g3, {swiglu_limit}f);
        u0 = clamp(u0, -{swiglu_limit}f, {swiglu_limit}f); u1 = clamp(u1, -{swiglu_limit}f, {swiglu_limit}f);
        u2 = clamp(u2, -{swiglu_limit}f, {swiglu_limit}f); u3 = clamp(u3, -{swiglu_limit}f, {swiglu_limit}f);
    """ if swiglu_limit > 0.0 else ""
    source = f"""
        constexpr uint SPLIT_K = {split_k}u;
        uint lane = thread_position_in_threadgroup.x;
        uint n_block = threadgroup_position_in_grid.x;
        uint row = threadgroup_position_in_grid.y;
        uint out_dim = uint(partials_shape[2]);
        uint col = n_block * 128u + lane * 4u;

        float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
        float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
        #pragma unroll
        for (uint kp = 0u; kp < SPLIT_K; ++kp) {{
            uint pg = ((row * 2u + 0u) * SPLIT_K + kp) * out_dim + col;
            uint pu = ((row * 2u + 1u) * SPLIT_K + kp) * out_dim + col;
            g0 += partials[pg + 0u]; g1 += partials[pg + 1u]; g2 += partials[pg + 2u]; g3 += partials[pg + 3u];
            u0 += partials[pu + 0u]; u1 += partials[pu + 1u]; u2 += partials[pu + 2u]; u3 += partials[pu + 3u];
        }}
        fwht_128_simd(g0, g1, g2, g3, lane);
        fwht_128_simd(u0, u1, u2, u3, lane);

        g0 *= float(svh_g[col + 0u]); g1 *= float(svh_g[col + 1u]);
        g2 *= float(svh_g[col + 2u]); g3 *= float(svh_g[col + 3u]);
        u0 *= float(svh_u[col + 0u]); u1 *= float(svh_u[col + 1u]);
        u2 *= float(svh_u[col + 2u]); u3 *= float(svh_u[col + 3u]);

        {clamp_code}
        float a0 = (g0 / (1.0f + exp(-g0))) * u0 * float(suh_d[col + 0u]);
        float a1 = (g1 / (1.0f + exp(-g1))) * u1 * float(suh_d[col + 1u]);
        float a2 = (g2 / (1.0f + exp(-g2))) * u2 * float(suh_d[col + 2u]);
        float a3 = (g3 / (1.0f + exp(-g3))) * u3 * float(suh_d[col + 3u]);
        fwht_128_simd(a0, a1, a2, a3, lane);

        uint ob = row * out_dim + col;
        act_h[ob + 0u] = T(a0); act_h[ob + 1u] = T(a1);
        act_h[ob + 2u] = T(a2); act_h[ob + 3u] = T(a3);
    """
    lim_tag = str(swiglu_limit).replace(".", "p")
    return mx.fast.metal_kernel(
        name=f"exl3_dense_gu_s2_sk{split_k}_l{lim_tag}",
        input_names=["partials", "svh_g", "svh_u", "suh_d"],
        output_names=["act_h"],
        header=_EXL3_METAL_HEADER,
        source=source,
    )


@lru_cache(maxsize=128)
def _get_dense_gu_splitk_s1_multirow_kernel(
    bits: int,
    is_half: bool,
    cb: int,
    split_k: int,
    u_step: int,
    rows: int,
):
    nw = 4 * (2 * bits + 1) if is_half else 8 * bits
    is_half_str = "true" if is_half else "false"
    if cb == 2:
        init_acc = "\n".join(
            f"        float2 acc0_{r} = float2(0.0f), acc1_{r} = float2(0.0f), xs_{r} = float2(0.0f);"
            for r in range(rows)
        )
        inner_rows = "\n".join(
            f"""                {{
                    uint kb = {r}u * in_dim + (k_tile + u) * 16u + r0;
                    float2 x01 = float2(load_half2(x_buf + kb));
                    float2 x23 = float2(load_half2(x_buf + kb + 8u));
                    xs_{r} += x01 + x23;
                    acc0_{r} = fma(w01, x01, acc0_{r});
                    acc0_{r} = fma(w23, x23, acc0_{r});
                    acc1_{r} = fma(w45, x01, acc1_{r});
                    acc1_{r} = fma(w67, x23, acc1_{r});
                }}"""
            for r in range(rows)
        )
        reduce_rows = "\n".join(
            f"""        {{
            float xs = xs_{r}.x + xs_{r}.y;
            float a0 = (acc0_{r}.x + acc0_{r}.y) * 6.9296875f + xs * (-10.3828125f);
            float a1 = (acc1_{r}.x + acc1_{r}.y) * 6.9296875f + xs * (-10.3828125f);
            a0 += simd_shuffle_xor(a0, 1); a0 += simd_shuffle_xor(a0, 2);
            a1 += simd_shuffle_xor(a1, 1); a1 += simd_shuffle_xor(a1, 2);
            if ((lane & 3u) == 0u) {{
                uint p_base = (({r}u * 2u + is_up) * SPLIT_K + k_part) * out_dim + n_block * 128u + sub_n * 16u;
                partials[p_base + c0] = a0;
                partials[p_base + c1] = a1;
            }}
        }}"""
            for r in range(rows)
        )
        loop_code = f"""
{init_acc}
        for (uint k_tile = k_start; k_tile < k_end; k_tile += {u_step}u) {{
            #pragma unroll
            for (uint u = 0u; u < {u_step}u; ++u, tile_ptr += 8u * NW) {{
                uint32_t win[8];
                exl3_extract_w8_dev<BITS, IS_HALF>(tile_ptr, plan, win);
                float2 w01 = float2(exl3_mul1_raw_2(win[0], win[1]));
                float2 w23 = float2(exl3_mul1_raw_2(win[2], win[3]));
                float2 w45 = float2(exl3_mul1_raw_2(win[4], win[5]));
                float2 w67 = float2(exl3_mul1_raw_2(win[6], win[7]));
{inner_rows}
            }}
        }}
{reduce_rows}
        """
    else:
        init_acc = "\n".join(
            f"        float2 acc0_{r} = float2(0.0f), acc1_{r} = float2(0.0f);"
            for r in range(rows)
        )
        init_h = "\n".join(
            f"            half2 h0_{r} = half2(0.0h), h1_{r} = half2(0.0h);"
            for r in range(rows)
        )
        inner_rows = "\n".join(
            f"""                {{
                    uint kb = {r}u * in_dim + (k_tile + u) * 16u + r0;
                    half2 x01 = load_half2(x_buf + kb);
                    half2 x23 = load_half2(x_buf + kb + 8u);
                    h0_{r} = fma(w01, x01, h0_{r});
                    h0_{r} = fma(w23, x23, h0_{r});
                    h1_{r} = fma(w45, x01, h1_{r});
                    h1_{r} = fma(w67, x23, h1_{r});
                }}"""
            for r in range(rows)
        )
        flush_h = "\n".join(
            f"            acc0_{r} += float2(h0_{r}); acc1_{r} += float2(h1_{r});"
            for r in range(rows)
        )
        reduce_rows = "\n".join(
            f"""        {{
            float a0 = acc0_{r}.x + acc0_{r}.y;
            float a1 = acc1_{r}.x + acc1_{r}.y;
            a0 += simd_shuffle_xor(a0, 1); a0 += simd_shuffle_xor(a0, 2);
            a1 += simd_shuffle_xor(a1, 1); a1 += simd_shuffle_xor(a1, 2);
            if ((lane & 3u) == 0u) {{
                uint p_base = (({r}u * 2u + is_up) * SPLIT_K + k_part) * out_dim + n_block * 128u + sub_n * 16u;
                partials[p_base + c0] = a0;
                partials[p_base + c1] = a1;
            }}
        }}"""
            for r in range(rows)
        )
        loop_code = f"""
{init_acc}
        for (uint k_tile = k_start; k_tile < k_end; k_tile += {u_step}u) {{
{init_h}
            #pragma unroll
            for (uint u = 0u; u < {u_step}u; ++u, tile_ptr += 8u * NW) {{
                uint32_t win[8];
                exl3_extract_w8_dev<BITS, IS_HALF>(tile_ptr, plan, win);
                half2 w01 = exl3_decode_2<CB>(win[0], win[1]);
                half2 w23 = exl3_decode_2<CB>(win[2], win[3]);
                half2 w45 = exl3_decode_2<CB>(win[4], win[5]);
                half2 w67 = exl3_decode_2<CB>(win[6], win[7]);
{inner_rows}
            }}
{flush_h}
        }}
{reduce_rows}
        """

    source = f"""
        constexpr int BITS = {bits};
        constexpr bool IS_HALF = {is_half_str};
        constexpr int CB = {cb};
        constexpr uint NW = {nw}u;
        constexpr uint SPLIT_K = {split_k}u;

        uint tid = thread_position_in_threadgroup.x;
        uint lane = tid & 31u;
        uint sub_n = tid >> 5;
        uint n_block = threadgroup_position_in_grid.x;
        uint k_part = threadgroup_position_in_grid.y;
        uint is_up = threadgroup_position_in_grid.z;

        uint n_blocks = uint(tg_shape[0]);
        uint k_tiles = uint(tg_shape[1]);
        uint in_dim = k_tiles * 16u;
        uint out_dim = n_blocks * 128u;

        uint k_per = k_tiles / SPLIT_K;
        uint k_start = k_part * k_per;
        uint k_end = k_start + k_per;

        Exl3LanePlan plan = make_lane_plan<BITS, IS_HALF>(lane);
        uint r0 = (lane & 3u) * 2u;
        uint c0 = lane >> 2;
        uint c1 = c0 + 8u;

        const device T* x_buf = (is_up == 0u) ? xh_g : xh_u;
        const device uint32_t* t_buf = (is_up == 0u) ? tg : tu;
        const device uint32_t* tile_ptr = t_buf + ((n_block * k_tiles + k_start) * 8u + sub_n) * NW;

        {loop_code}
    """
    return mx.fast.metal_kernel(
        name=f"exl3_dense_gu_mr_s1_m{rows}_b{bits}_h{int(is_half)}_cb{cb}_sk{split_k}_u{u_step}",
        input_names=["xh_g", "xh_u", "tg", "tu"],
        output_names=["partials"],
        header=_EXL3_METAL_HEADER,
        source=source,
    )


def exl3_dense_gate_up_swiglu_prehad(
    xh_gate: mx.array,
    xh_up: mx.array,
    trellis_gate: mx.array,
    svh_gate: mx.array,
    trellis_up: mx.array,
    svh_up: mx.array,
    suh_down: mx.array,
    codebook: Codebook = Codebook.MUL1,
    swiglu_limit: float = 10.0,
) -> mx.array:
    """Fused Split-K dense gate + up + Clamped SwiGLU + down_proj pre-Hadamard (block-major)."""
    n_blocks, k_tiles, _, packed_u16 = trellis_gate.shape
    out_features = n_blocks * 128
    spec = bitrate_from_trellis_width(packed_u16)
    rows = xh_gate.shape[0]

    use_multirow = 2 <= rows <= 4
    z_grid = 2 if use_multirow else (rows * 2)

    # Pick Split-K so total TGs (n_blocks * split_k * z_grid) saturate all GPU cores
    if n_blocks * z_grid <= 64 and k_tiles >= 64 and k_tiles % 4 == 0:
        split_k = 4
    elif n_blocks * z_grid <= 128 and k_tiles >= 32 and k_tiles % 2 == 0:
        split_k = 2
    else:
        split_k = 1

    k_per = k_tiles // split_k
    u_step = 4 if k_per % 4 == 0 else (2 if k_per % 2 == 0 else 1)

    if use_multirow:
        k1 = _get_dense_gu_splitk_s1_multirow_kernel(
            spec.bits, spec.is_half, int(codebook), split_k, u_step, rows
        )
    else:
        k1 = _get_dense_gu_splitk_s1_kernel(spec.bits, spec.is_half, int(codebook), split_k, u_step)

    (partials,) = k1(
        inputs=[
            mx.contiguous(xh_gate),
            mx.contiguous(xh_up),
            mx.contiguous(trellis_gate).view(mx.uint32),
            mx.contiguous(trellis_up).view(mx.uint32),
        ],
        template=[("T", xh_gate.dtype)],
        grid=(n_blocks * 256, split_k, z_grid),
        threadgroup=(256, 1, 1),
        output_shapes=[(rows * 2, split_k, out_features)],
        output_dtypes=[mx.float32],
    )
    k2 = _get_dense_gu_splitk_s2_kernel(split_k, float(swiglu_limit))
    (act_h,) = k2(
        inputs=[partials, mx.contiguous(svh_gate), mx.contiguous(svh_up), mx.contiguous(suh_down)],
        template=[("T", xh_gate.dtype)],
        grid=(n_blocks * 32, rows, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(rows, out_features)],
        output_dtypes=[xh_gate.dtype],
    )
    return act_h
