"""Unit tests for the bit-exact EXL3 CPU reference codec."""

import numpy as np
import pytest

from mlx_exl3.reference import (
    codebook_lut,
    hadamard_128_ref,
    linear_forward_ref,
    pack_trellis_ref,
    reconstruct_rotated_ref,
    reconstruct_weight_ref,
    unpack_sign_bitfield,
    unpack_trellis_ref,
)
from mlx_exl3.spec import Codebook, parse_bitrate, tensor_core_perm, tensor_core_perm_inv

ALL_INTEGER_RATES = [1, 2, 3, 4, 5, 6, 7, 8]
ALL_HALF_RATES = [1.5, 2.5, 3.5]
ALL_RATES = ALL_INTEGER_RATES + ALL_HALF_RATES


def _make_valid_trellis_states(rng: np.random.Generator, shape: tuple[int, ...], k: float) -> np.ndarray:
    """Generate a valid circular trellis ring of 256 states for bitrate k."""
    spec = parse_bitrate(k)
    # Pack random words directly, then unpack: any packed bit-ring is a valid trellis!
    packed = rng.integers(
        -32768, 32768, size=(*shape, spec.packed_u16), dtype=np.int16
    )
    return unpack_trellis_ref(packed, k), packed


def test_tensor_core_perm_is_bijection():
    perm = tensor_core_perm()
    inv = tensor_core_perm_inv()
    assert perm.shape == (256,)
    assert np.array_equal(np.sort(perm), np.arange(256))
    assert np.array_equal(perm[inv], np.arange(256))
    assert np.array_equal(inv[perm], np.arange(256))


@pytest.mark.parametrize("cb", [Codebook.THREE_INST, Codebook.MCG, Codebook.MUL1])
def test_codebook_lut_statistics(cb: Codebook):
    lut = codebook_lut(cb)
    assert lut.shape == (65536,)
    assert lut.dtype == np.float16
    assert np.all(np.isfinite(lut))
    # Procedural EXL3 codebooks are zero-mean, roughly unit-variance Gaussian-like distributions
    mean = float(np.mean(lut.astype(np.float64)))
    std = float(np.std(lut.astype(np.float64)))
    assert abs(mean) < 0.05, f"Unexpected mean {mean} for {cb}"
    assert 0.8 < std < 1.3, f"Unexpected std {std} for {cb}"
    if cb == Codebook.MUL1:
        # mul1 is bounded within ~[-3.46, +3.46]
        assert float(np.max(np.abs(lut.astype(np.float32)))) < 3.6


@pytest.mark.parametrize("k", ALL_RATES)
def test_pack_unpack_roundtrip(k: float):
    rng = np.random.default_rng(1234 + int(k * 10))
    states, packed = _make_valid_trellis_states(rng, (3, 5), k)
    repacked = pack_trellis_ref(states, k)
    assert repacked.shape == packed.shape
    assert repacked.dtype == np.int16
    assert np.array_equal(repacked, packed)
    reunpacked = unpack_trellis_ref(repacked, k)
    assert np.array_equal(reunpacked, states)


def test_hadamard_involution_and_orthogonality():
    rng = np.random.default_rng(42)
    x = rng.standard_normal((7, 256)).astype(np.float32)
    hx = hadamard_128_ref(x)
    # H is orthogonal: ||Hx|| == ||x||
    np.testing.assert_allclose(np.linalg.norm(hx, axis=-1), np.linalg.norm(x, axis=-1), rtol=1e-5, atol=1e-5)
    # H is symmetric involution: H(H(x)) == x
    hhx = hadamard_128_ref(hx)
    np.testing.assert_allclose(hhx, x, rtol=1e-5, atol=1e-5)


def test_unpack_sign_bitfield():
    # Bit 0 = 1 -> -1.0, Bit 1 = 0 -> +1.0, etc.
    packed = np.array([0b0000_0000_0000_0101], dtype=np.uint16).view(np.int16)
    unpacked = unpack_sign_bitfield(packed)
    assert unpacked.shape == (16,)
    assert unpacked[0] == -1.0
    assert unpacked[1] == 1.0
    assert unpacked[2] == -1.0
    assert np.all(unpacked[3:] == 1.0)


@pytest.mark.parametrize("k,cb", [
    (2, Codebook.THREE_INST),
    (3, Codebook.MCG),
    (4, Codebook.MUL1),
    (2.5, Codebook.MUL1),
    (3.5, Codebook.MUL1),
    (6, Codebook.MUL1),
])
def test_linear_forward_matches_reconstructed_weight(k: float, cb: Codebook):
    rng = np.random.default_rng(99 + int(k * 10))
    in_f, out_f = 256, 384
    spec = parse_bitrate(k)
    trellis = rng.integers(
        -32768, 32768, size=(in_f // 16, out_f // 16, spec.packed_u16), dtype=np.int16
    )
    suh = (rng.choice([-1.0, 1.0], size=in_f) * rng.uniform(0.5, 1.5, size=in_f)).astype(np.float16)
    svh = (rng.choice([-1.0, 1.0], size=out_f) * rng.uniform(0.5, 1.5, size=out_f)).astype(np.float16)
    bias = rng.standard_normal(out_f).astype(np.float16)
    x = rng.standard_normal((5, in_f)).astype(np.float32)

    y_factored = linear_forward_ref(x, trellis, suh, svh, codebook=cb, bias=bias)
    w_full = reconstruct_weight_ref(trellis, suh, svh, codebook=cb)
    y_dense = x @ w_full + bias.astype(np.float32)

    np.testing.assert_allclose(y_factored, y_dense, rtol=1e-4, atol=1e-4)
