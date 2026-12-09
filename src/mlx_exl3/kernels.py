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


# ---------------------------------------------------------------------------
# 6. High-level EXL3 Linear Forward (automatic decode GEMV vs chunked prefill)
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


@lru_cache(maxsize=128)
def _get_moe_gate_up_swiglu_prehad_kernel(
    bits: int,
    is_half: bool,
    cb: int,
    swiglu_limit: float,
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

    source = f"""
        constexpr int BITS = {bits};
        constexpr bool IS_HALF = {is_half_str};
        constexpr int CB = {cb};
        constexpr uint NW = {nw}u;

        uint tid = thread_position_in_threadgroup.x;
        uint lane = tid & 31u;
        uint sub_n = tid >> 5;  // 0..7 -> 8 adjacent 16-col tiles (128 cols)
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

        {pass_gate}
        {pass_up}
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
        name=f"exl3_moe_gu_swiglu_ph_b{bits}_h{int(is_half)}_cb{cb}_l{lim_tag}_u{u_step}",
        input_names=["xh_g", "xh_u", "trellis_g", "svh_g", "trellis_u", "svh_u", "suh_d", "indices"],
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

    idx1d = mx.contiguous(indices.reshape(-1).astype(mx.uint32))

    kernel = _get_moe_gate_up_swiglu_prehad_kernel(
        spec.bits, spec.is_half, int(codebook), float(swiglu_limit), u_step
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
            idx1d,
        ],
        template=[("T", xh_gate.dtype)],
        grid=(n_blocks * 256, slots, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(slots, out_features)],
        output_dtypes=[xh_gate.dtype],
    )
    return act_h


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
