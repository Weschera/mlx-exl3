"""Unit tests for native ExLlamaV3 `exl3_ngram_trellis` mmap PLE table decoding."""

from __future__ import annotations

from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest
from safetensors.numpy import save_file

from mlx_exl3.loader import _is_exl3_ngram_safetensors, _safetensors_files
from mlx_exl3.models.qwen4_moe import (
    EXL3TrellisMMapNGramEmbedding,
    _exl3_ngram_mul1_lut_f32,
)
from mlx_exl3.reference import Codebook, codebook_lut


def _ref_pack_rows(states: np.ndarray, scales_f16: np.ndarray, k_bits: int) -> np.ndarray:
    """Reference encoder matching `exllamav3/modules/quant/exl3_lib/ngram_codec.py::pack_rows`."""
    n, dim = states.shape
    new_bits = states.astype(np.int64) & ((1 << k_bits) - 1)
    bits = (new_bits[:, :, None] >> np.arange(k_bits, dtype=np.int64)) & 1
    bits = bits.reshape(n, (dim * k_bits) // 16, 16)
    words = (bits << np.arange(16, dtype=np.int64)).sum(axis=-1).astype(np.uint16).view(np.int16)
    scale_words = scales_f16.astype(np.float16).view(np.int16)[:, None]
    return np.ascontiguousarray(np.concatenate([scale_words, words], axis=1))


def _ref_dequant_rows(
    packed: np.ndarray,
    k_bits: int,
    head_bias: np.ndarray,
    head_offsets: np.ndarray,
    row_ids: np.ndarray,
) -> np.ndarray:
    """Independent reference decoder matching ExLlamaV3 `ngram_codec.dequant_rows`."""
    n, total_words = packed.shape
    words = total_words - 1
    dim = (words * 16) // k_bits
    scales = packed[:, 0].view(np.float16).astype(np.float32)
    stream = packed[:, 1:].view(np.uint16).astype(np.int64)
    bit = np.arange(dim, dtype=np.int64) * k_bits
    window = stream[:, bit >> 4] | (stream[:, ((bit >> 4) + 1) % words] << 16)
    symbols = (window >> (bit & 15)) & ((1 << k_bits) - 1)
    states = np.zeros_like(symbols)
    for j in range((15 + k_bits) // k_bits):
        states |= np.roll(symbols, j, axis=1) << (j * k_bits)
    states &= 0xFFFF
    lut = codebook_lut(Codebook.MUL1).astype(np.float32)
    heads = np.clip(np.searchsorted(head_offsets, row_ids, side="right") - 1, 0, len(head_offsets) - 1)
    bias = head_bias.astype(np.float16).astype(np.float32)[heads]
    return (lut[states] * scales[:, None] + bias).astype(np.float16)


def test_mul1_lut_matches_reference_codebook() -> None:
    lut_ngram = _exl3_ngram_mul1_lut_f32()
    lut_ref = codebook_lut(Codebook.MUL1).astype(np.float32)
    assert lut_ngram.shape == (65536,)
    assert np.array_equal(lut_ngram, lut_ref)


@pytest.mark.parametrize("k_bits,row_dim", [(2, 128), (3, 128), (4, 128), (6, 128), (4, 160)])
@pytest.mark.parametrize("sharded", [False, True])
def test_exl3_trellis_mmap_bit_exact(tmp_path: Path, k_bits: int, row_dim: int, sharded: bool) -> None:
    rng = np.random.default_rng(1000 + k_bits * 31 + row_dim)
    num_heads = 4
    rows_per_head = 16
    num_rows = num_heads * rows_per_head
    head_vocab_sizes = np.full(num_heads, rows_per_head, dtype=np.int64)
    head_offsets = np.arange(num_heads, dtype=np.int64) * rows_per_head
    layer_multipliers = np.array([11, 23, 37], dtype=np.int64)
    head_bias = rng.standard_normal((num_heads, row_dim)).astype(np.float16) * np.float16(0.25)

    # Generate valid tail-biting ring symbols and pack them
    symbols = rng.integers(0, 1 << k_bits, size=(num_rows, row_dim), dtype=np.int64)
    states = np.zeros_like(symbols)
    for j in range((15 + k_bits) // k_bits):
        states |= np.roll(symbols, j, axis=1) << (j * k_bits)
    states &= 0xFFFF
    scales = (rng.uniform(0.05, 1.5, size=(num_rows,))).astype(np.float16)
    packed = _ref_pack_rows(states, scales, k_bits)

    prefix = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding"
    tensors: dict[str, np.ndarray] = {
        f"{prefix}.head_bias": head_bias,
        f"{prefix}.head_offsets": head_offsets,
        f"{prefix}.head_vocab_sizes": head_vocab_sizes,
        f"{prefix}.layer_multipliers": layer_multipliers,
    }
    if sharded:
        half = num_rows // 2
        tensors[f"{prefix}.shard_0.trellis"] = packed[:half].copy()
        tensors[f"{prefix}.shard_1.trellis"] = packed[half:].copy()
    else:
        tensors[f"{prefix}.trellis"] = packed

    sf_path = tmp_path / "ngram_embedding.safetensors"
    save_file(
        tensors,
        str(sf_path),
        metadata={"format": "exl3_ngram_trellis", "K": str(k_bits), "row_dim": str(row_dim)},
    )
    # Also add a regular dummy shard so _safetensors_files() verifies exclusion
    regular_sf = tmp_path / "model-00001-of-00001.safetensors"
    save_file({"dummy.weight": np.zeros((2, 2), dtype=np.float16)}, str(regular_sf))

    assert _is_exl3_ngram_safetensors(sf_path) is True
    assert _is_exl3_ngram_safetensors(regular_sf) is False
    assert _safetensors_files(tmp_path) == [regular_sf]

    table = EXL3TrellisMMapNGramEmbedding.from_safetensors(
        sf_path, key_prefix=prefix, row_width=row_dim, cache_rows=16
    )
    assert table is not None
    assert table.k_bits == k_bits
    assert table.row_count == num_rows
    assert table.row_width == row_dim
    assert np.array_equal(table.head_offsets, head_offsets)
    assert np.array_equal(table.head_vocab_sizes, head_vocab_sizes)
    assert np.array_equal(table.layer_multipliers, layer_multipliers)

    query_ids = np.array([[0, 15, 16, 31], [32, 47, 48, 63], [16, 0, 63, 15]], dtype=np.int64)
    got_mx = table.lookup_np(query_ids, out_dtype=mx.float16)
    mx.eval(got_mx)
    got = np.asarray(got_mx, dtype=np.float16)

    flat_ids = query_ids.reshape(-1)
    expected = _ref_dequant_rows(packed[flat_ids], k_bits, head_bias, head_offsets, flat_ids).reshape(
        *query_ids.shape, row_dim
    )
    assert np.array_equal(got, expected), f"max_abs={np.max(np.abs(got.astype(np.float32) - expected.astype(np.float32)))}"
