"""EXL3 format specification constants, bitrate helpers, and tile permutations."""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from functools import lru_cache
import math

import numpy as np

# Block Hadamard transform size used by EXL3 incoherence processing
HADAMARD_BLOCK_SIZE: int = 128
HADAMARD_INV_SQRT: float = 1.0 / math.sqrt(HADAMARD_BLOCK_SIZE)  # 0.08838834764831845

# Tile dimensions (16x16 = 256 weights per trellis ring)
TILE_SIZE: int = 16
TILE_ELEMENTS: int = TILE_SIZE * TILE_SIZE  # 256

# Codebook procedural hash constants
CB_3INST_MULT: int = 89226354
CB_3INST_ADD: int = 64248484
CB_MCG_MULT: int = 0xCBAC1FED
CB_MUL1_MULT: int = 0x83DCD12D

# Half-integer bitrate alternating mask (period 16: odd indices carry +1 bit)
FRAC_ALT_MASK: int = 0xAAAA

# mul1 exact fp16 bit patterns for affine map fma(1024 + bsum, k_inv, k_bias)
MUL1_ACC_BITS: int = 0x6400
MUL1_K_INV_BITS: int = 0x1EEE
MUL1_K_BIAS_BITS: int = 0xC931


class Codebook(IntEnum):
    """Canonical EXL3 procedural codebooks."""

    THREE_INST = 0  # Default when neither .mcg nor .mul1 marker exists
    MCG = 1         # .mcg marker present
    MUL1 = 2        # .mul1 marker present (required for half-integer bitrates)


@dataclass(frozen=True)
class BitrateSpec:
    """Decomposed EXL3 bitrate parameters for a 16x16 trellis tile."""

    k_float: float       # e.g. 2.5, 4.0
    bits: int            # Integer part KA (1..8)
    is_half: bool        # True for 1.5, 2.5, 3.5
    packed_u16: int      # uint16 elements per tile (trellis.shape[-1])
    packed_u32: int      # uint32 words per tile (packed_u16 // 2)
    ring_bits: int       # Total bits in circular tile ring (packed_u32 * 32)

    @property
    def k2(self) -> int:
        """Half-bit units (2 * bits + is_half): 2..16."""
        return 2 * self.bits + (1 if self.is_half else 0)

    @property
    def label(self) -> str:
        return f"{self.bits}.5" if self.is_half else f"{self.bits}"


def parse_bitrate(k: int | float) -> BitrateSpec:
    """Validate and decompose an EXL3 bitrate K (integer 1..8 or half-integer 1.5/2.5/3.5)."""
    kf = float(k)
    bits = int(math.floor(kf + 1e-9))
    frac = kf - bits
    if abs(frac) < 1e-6:
        if not (1 <= bits <= 8):
            raise ValueError(f"Unsupported EXL3 integer bitrate: {k} (expected 1..8)")
        packed_u16 = 16 * bits
        return BitrateSpec(
            k_float=float(bits),
            bits=bits,
            is_half=False,
            packed_u16=packed_u16,
            packed_u32=packed_u16 // 2,
            ring_bits=256 * bits,
        )
    if abs(frac - 0.5) < 1e-6 and 1 <= bits <= 3:
        packed_u16 = 16 * bits + 8
        return BitrateSpec(
            k_float=bits + 0.5,
            bits=bits,
            is_half=True,
            packed_u16=packed_u16,
            packed_u32=packed_u16 // 2,
            ring_bits=128 * (2 * bits + 1),
        )
    raise ValueError(
        f"Unsupported EXL3 bitrate: {k} (supported: integers 1..8, or half-integers 1.5, 2.5, 3.5)"
    )


def bitrate_from_trellis_width(packed_u16: int) -> BitrateSpec:
    """Infer BitrateSpec from trellis.shape[-1] (uint16 words per 16x16 tile)."""
    if packed_u16 % 8 != 0:
        raise ValueError(f"Invalid EXL3 trellis tile width: {packed_u16} (must be divisible by 8)")
    return parse_bitrate(packed_u16 / 16.0)


def codebook_from_markers(has_mcg: bool = False, has_mul1: bool = False) -> Codebook:
    """Determine codebook from EXL3 safetensors marker presence."""
    if has_mcg and has_mul1:
        raise ValueError("EXL3 layer cannot have both 'mcg' and 'mul1' codebook markers")
    if has_mul1:
        return Codebook.MUL1
    if has_mcg:
        return Codebook.MCG
    return Codebook.THREE_INST


@lru_cache(maxsize=1)
def tensor_core_perm() -> np.ndarray:
    """Return length-256 int32 array mapping ring index i -> row-major 16x16 index r*16 + c."""
    perm = np.empty(TILE_ELEMENTS, dtype=np.int32)
    for t in range(32):
        r0 = (t & 3) * 2
        r1 = r0 + 1
        r2 = r0 + 8
        r3 = r0 + 9
        c0 = t >> 2
        c1 = c0 + 8
        base = t * 8
        perm[base + 0] = r0 * 16 + c0
        perm[base + 1] = r1 * 16 + c0
        perm[base + 2] = r2 * 16 + c0
        perm[base + 3] = r3 * 16 + c0
        perm[base + 4] = r0 * 16 + c1
        perm[base + 5] = r1 * 16 + c1
        perm[base + 6] = r2 * 16 + c1
        perm[base + 7] = r3 * 16 + c1
    return perm


@lru_cache(maxsize=1)
def tensor_core_perm_inv() -> np.ndarray:
    """Inverse of tensor_core_perm(): maps row-major 16x16 index -> ring index i."""
    return np.argsort(tensor_core_perm()).astype(np.int32)
