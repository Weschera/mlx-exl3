"""Bit-exact CPU/NumPy reference implementation of the EXL3 codec.

Used to validate all custom Metal kernels for exact numerical parity across
all codebooks (3inst, mcg, mul1), all integer bitrates (1..8), and all
half-integer bitrates (1.5, 2.5, 3.5).
"""

from __future__ import annotations

from functools import lru_cache
import numpy as np

from .spec import (
    CB_3INST_ADD,
    CB_3INST_MULT,
    CB_MCG_MULT,
    CB_MUL1_MULT,
    HADAMARD_BLOCK_SIZE,
    HADAMARD_INV_SQRT,
    MUL1_ACC_BITS,
    MUL1_K_BIAS_BITS,
    MUL1_K_INV_BITS,
    TILE_ELEMENTS,
    TILE_SIZE,
    BitrateSpec,
    Codebook,
    bitrate_from_trellis_width,
    parse_bitrate,
    tensor_core_perm,
)


@lru_cache(maxsize=3)
def codebook_lut(codebook: Codebook) -> np.ndarray:
    """Build exact 65536-entry fp16 lookup table matching ExLlamaV3 codebook.cuh."""
    idx = np.arange(65536, dtype=np.uint32)

    if codebook == Codebook.THREE_INST:
        u = np.uint32(idx * np.uint32(CB_3INST_MULT) + np.uint32(CB_3INST_ADD))
        u = (u & np.uint32(0x8FFF8FFF)) ^ np.uint32(0x3B603B60)
        lo = (u & np.uint32(0xFFFF)).astype(np.uint16).view(np.float16)
        hi = (u >> np.uint32(16)).astype(np.uint16).view(np.float16)
        return (lo + hi).astype(np.float16)

    if codebook == Codebook.MCG:
        u = np.uint32(idx * np.uint32(CB_MCG_MULT))
        u = (u & np.uint32(0x8FFF8FFF)) ^ np.uint32(0x3B603B60)
        lo = (u & np.uint32(0xFFFF)).astype(np.uint16).view(np.float16)
        hi = (u >> np.uint32(16)).astype(np.uint16).view(np.float16)
        return (lo + hi).astype(np.float16)

    if codebook == Codebook.MUL1:
        u = np.uint32(idx * np.uint32(CB_MUL1_MULT))
        bsum = (
            (u & np.uint32(0xFF))
            + ((u >> np.uint32(8)) & np.uint32(0xFF))
            + ((u >> np.uint32(16)) & np.uint32(0xFF))
            + (u >> np.uint32(24))
        )
        # 0x6400 + bsum in [0..1020] is exact fp16 for (1024 + bsum)
        h = (np.uint32(MUL1_ACC_BITS) + bsum).astype(np.uint16).view(np.float16)
        k_inv = np.uint16(MUL1_K_INV_BITS).view(np.float16)
        k_bias = np.uint16(MUL1_K_BIAS_BITS).view(np.float16)
        # Match IEEE fp16 FMA: single rounding of (h * k_inv + k_bias)
        return np.float16(
            h.astype(np.float64) * float(k_inv) + float(k_bias)
        )

    raise ValueError(f"Unknown codebook: {codebook}")


def unpack_sign_bitfield(packed: np.ndarray) -> np.ndarray:
    """Unpack legacy EXL3 packed int16 sign bitfield (su/sv) into fp16 {-1.0, +1.0}."""
    u16 = np.asarray(packed).view(np.uint16).astype(np.uint32)
    masks = np.uint32(1) << np.arange(16, dtype=np.uint32)
    bits = ((u16[..., None] & masks) > 0).reshape(-1)
    return (1.0 - bits.astype(np.float16) * np.float16(2.0)).astype(np.float16)


def pack_trellis_ref(unpacked_idx: np.ndarray, k: int | float) -> np.ndarray:
    """Pack 256 trellis state indices per tile into canonical EXL3 int16 format.

    Args:
        unpacked_idx: Array of shape (..., 256) with uint16/int16 trellis states
            in tensor_core_perm order. The lowest D(i) bits of each state are
            packed MSB-first into the circular uint32 bit-ring.
        k: Bitrate (1..8, or 1.5, 2.5, 3.5).

    Returns:
        Array of shape (..., packed_u16) with dtype int16.
    """
    spec = parse_bitrate(k)
    idx = np.asarray(unpacked_idx).view(np.uint16)
    if idx.shape[-1] != TILE_ELEMENTS:
        raise ValueError(f"Expected last dim 256, got {idx.shape[-1]}")

    lead_shape = idx.shape[:-1]
    flat = idx.reshape(-1, TILE_ELEMENTS)
    num_tiles = flat.shape[0]
    nw = spec.packed_u32
    words = np.zeros((num_tiles, nw), dtype=np.uint32)

    pos = 0
    for i in range(TILE_ELEMENTS):
        d = spec.bits + ((i & 1) if spec.is_half else 0)
        v = flat[:, i].astype(np.uint32) & np.uint32((1 << d) - 1)
        for b in range(d - 1, -1, -1):
            bit = (v >> np.uint32(b)) & np.uint32(1)
            words[:, pos >> 5] |= bit << np.uint32(31 - (pos & 31))
            pos += 1

    # Reinterpret uint32 words as int16 pairs (exact match to pack.cu SWAP16 and frac.cu)
    packed = words.view(np.int16).reshape(*lead_shape, spec.packed_u16)
    return np.ascontiguousarray(packed)


def unpack_trellis_ref(packed: np.ndarray, k: int | float | None = None) -> np.ndarray:
    """Unpack canonical EXL3 int16 trellis into 256 16-bit windows per tile.

    Args:
        packed: Array of shape (..., packed_u16) with dtype int16/uint16.
        k: Optional bitrate (inferred from packed.shape[-1] if omitted).

    Returns:
        Array of shape (..., 256) with dtype uint16 in tensor_core_perm order.
    """
    arr = np.ascontiguousarray(packed)
    spec = parse_bitrate(k) if k is not None else bitrate_from_trellis_width(arr.shape[-1])
    if arr.shape[-1] != spec.packed_u16:
        raise ValueError(f"Expected packed width {spec.packed_u16} for K={spec.label}, got {arr.shape[-1]}")

    lead_shape = arr.shape[:-1]
    nw = spec.packed_u32
    ring_bits = spec.ring_bits
    words = arr.view(np.uint32).reshape(-1, nw)
    num_tiles = words.shape[0]

    # Compute window end bit S(i) for each i in 0..255
    out = np.empty((num_tiles, TILE_ELEMENTS), dtype=np.uint16)
    pos = 0
    for i in range(TILE_ELEMENTS):
        d = spec.bits + ((i & 1) if spec.is_half else 0)
        pos += d
        start = (pos - 16) % ring_bits
        wi = start >> 5
        o = start & 31
        w_hi = words[:, wi].astype(np.uint64)
        w_lo = words[:, (wi + 1) % nw].astype(np.uint64)
        merged = (w_hi << np.uint64(32)) | w_lo
        out[:, i] = ((merged >> np.uint64(48 - o)) & np.uint64(0xFFFF)).astype(np.uint16)

    return out.reshape(*lead_shape, TILE_ELEMENTS)


def reconstruct_rotated_ref(
    trellis: np.ndarray,
    codebook: Codebook = Codebook.MUL1,
    k: int | float | None = None,
) -> np.ndarray:
    """Reconstruct rotated-basis weight matrix W_hat of shape (in_features, out_features) in fp16."""
    arr = np.ascontiguousarray(trellis)
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D trellis (k_tiles, n_tiles, packed_u16), got {arr.shape}")
    spec = parse_bitrate(k) if k is not None else bitrate_from_trellis_width(arr.shape[-1])
    if spec.is_half and codebook != Codebook.MUL1:
        raise ValueError("Half-integer EXL3 bitrates require the mul1 codebook")

    k_tiles, n_tiles, _ = arr.shape
    windows = unpack_trellis_ref(arr, spec.k_float)  # (k_tiles, n_tiles, 256)
    lut = codebook_lut(codebook)
    decoded_perm = lut[windows]  # (k_tiles, n_tiles, 256) fp16

    # Scatter from tensor_core_perm order into row-major 16x16 tiles
    perm = tensor_core_perm()
    tiles = np.empty((k_tiles, n_tiles, TILE_ELEMENTS), dtype=np.float16)
    tiles[:, :, perm] = decoded_perm
    w_hat = tiles.reshape(k_tiles, n_tiles, TILE_SIZE, TILE_SIZE)
    w_hat = w_hat.transpose(0, 2, 1, 3).reshape(k_tiles * TILE_SIZE, n_tiles * TILE_SIZE)
    return np.ascontiguousarray(w_hat)


def hadamard_128_ref(
    x: np.ndarray,
    pre_scale: np.ndarray | None = None,
    post_scale: np.ndarray | None = None,
) -> np.ndarray:
    """Apply blockwise normalized 128-point Sylvester Walsh-Hadamard transform along last axis.

    Matches ExLlamaV3 `had_r_128`:
      y = ((x * pre_scale) @ H_128) * post_scale
    """
    arr = np.asarray(x, dtype=np.float32)
    orig_shape = arr.shape
    dim = orig_shape[-1]
    if dim % HADAMARD_BLOCK_SIZE != 0:
        raise ValueError(f"Last dimension {dim} must be divisible by {HADAMARD_BLOCK_SIZE}")

    if pre_scale is not None:
        arr = arr * np.asarray(pre_scale, dtype=np.float32)

    # Reshape into (..., num_blocks, 128) and perform 7 butterfly stages
    y = arr.reshape(-1, dim // HADAMARD_BLOCK_SIZE, HADAMARD_BLOCK_SIZE).copy()
    h = 1
    while h < HADAMARD_BLOCK_SIZE:
        y = y.reshape(-1, HADAMARD_BLOCK_SIZE // (2 * h), 2, h)
        a = y[:, :, 0, :]
        b = y[:, :, 1, :]
        y = np.concatenate([a + b, a - b], axis=-1)
        h *= 2

    y = y.reshape(orig_shape) * np.float32(HADAMARD_INV_SQRT)

    if post_scale is not None:
        y = y * np.asarray(post_scale, dtype=np.float32)

    return y


def reconstruct_weight_ref(
    trellis: np.ndarray,
    suh: np.ndarray,
    svh: np.ndarray,
    codebook: Codebook = Codebook.MUL1,
    k: int | float | None = None,
) -> np.ndarray:
    """Reconstruct original-basis weight matrix W = diag(suh) @ H128 @ W_hat @ H128 @ diag(svh).

    Returns float32 array of shape (in_features, out_features).
    """
    w_hat = reconstruct_rotated_ref(trellis, codebook=codebook, k=k).astype(np.float32)
    # Left Hadamard along rows (axis 0), then multiply by suh[:, None]
    w = hadamard_128_ref(w_hat.T).T
    w = w * np.asarray(suh, dtype=np.float32)[:, None]
    # Right Hadamard along columns (axis 1), then multiply by svh[None, :]
    w = hadamard_128_ref(w, post_scale=svh)
    return w


def linear_forward_ref(
    x: np.ndarray,
    trellis: np.ndarray,
    suh: np.ndarray,
    svh: np.ndarray,
    codebook: Codebook = Codebook.MUL1,
    bias: np.ndarray | None = None,
    k: int | float | None = None,
) -> np.ndarray:
    """Reference EXL3 linear forward pass: y = (((x * suh) @ H) @ W_hat) @ H * svh + bias."""
    xh = hadamard_128_ref(x, pre_scale=suh)
    w_hat = reconstruct_rotated_ref(trellis, codebook=codebook, k=k).astype(np.float32)
    yh = xh @ w_hat
    y = hadamard_128_ref(yh, post_scale=svh)
    if bias is not None:
        y = y + np.asarray(bias, dtype=np.float32)
    return y
