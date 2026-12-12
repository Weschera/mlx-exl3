"""MLX implementation of Qwen4-35B-A3B (`qwen4_moe` / `Qwen4MoeForConditionalGeneration`).

Supports Mia-AiLab and standard EXL3 quantizations of Qwen4-35B-A3B with:
  - 4-stream GatedResidual hyper-connections (`hc_count=4`, `hc_lowrank=256`) with
    fused Metal inject + grouped `(1+w)` RMSNorm and stream-mix collapse.
  - 30 Gated DeltaNet (GDN) linear-attention layers (`16` Q/K heads, `32` V heads,
    `D=128`, `conv_k=4`, `sigmoid` or `silu` output gate) via a single-pass
    register-resident fused Metal mega-kernel with O(1) speculative step rollback.
  - 10 Qwen Sparse Attention (QSA) layers (`16` Q / `2` KV / `256` D, partial RoPE
    `rotary_dim=64`, output sigmoid gate, compressed-block sparse indexer with
    native SDPA below `indexer_budget` and fused sparse Metal attention above it).
  - Per-Layer Embedding (PLE / Engram) on `ple_layer_ids` (`[2]` -> `layer_idx=1`)
    backed by zero-copy `np.memmap` directly over the 128 BF16 safetensors shards
    (+ LRU row cache), saving ~41 GB of GPU unified memory with bit-exact lookups
    and exact O(1) speculative rollback.
  - 256-expert top-8 EXL3 MoE + sigmoid-gated shared expert reusing `mlx-exl3`'s
    fused Split-K and pre-Hadamard MoE Metal kernels (`swiglu_limit=0.0`).
  - Native hyper-connection Multi-Token Prediction (`mtp.layers.0.*`) built into
    the checkpoint for lossless `M=2..4` speculative decoding.
"""

from __future__ import annotations

from bisect import bisect_right
from collections import OrderedDict
from dataclasses import dataclass, field, replace
import json
import math
import os
from pathlib import Path
import struct
from typing import Any

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models.cache import ArraysCache
from mlx_lm.models.switch_layers import SwitchLinear
import numpy as np

from ..kernels import (
    exl3_dense_gate_up_swiglu_prehad,
    exl3_gemv_post_had,
    exl3_moe_down_dedup_weighted_sum,
    exl3_moe_down_weighted_sum,
    exl3_moe_gate_up_dedup_from_x,
    exl3_moe_gate_up_swiglu_from_x,
    exl3_moe_gate_up_swiglu_prehad,
    exl3_moe_gemv_post_had,
    exl3_moe_prefill_gather_mm,
    hadamard_128_dual,
    hadamard_128_dual_broadcast_indexed,
    moe_build_dedup_plan,
)
from ..nn import EXL3Linear, EXL3SwitchLinear
from ..qwen4_kernels import (
    qsa_indexer_score_metal,
    qsa_sparse_attention_metal,
    qwen4_coarse_top64_rescore_q6_metal,
    qwen4_coarse_top_rescore_q6_batch_metal,
    qwen4_coarse_top_rescore_q6_metal,
    qwen4_gdn_mega_fused_metal,
    qwen4_grouped_rmsnorm_metal,
    qwen4_hc_down_inj_q8_metal,
    qwen4_hc_down_only_q8_metal,
    qwen4_hc_inject_and_norm_metal,
    qwen4_hc_inject_norm_down_inj_q8_metal,
    qwen4_hc_mix_collapse_metal,
    qwen4_hc_up_mix_collapse_q8_metal,
    qwen4_moe_router_topk_dedup_metal,
    qwen4_moe_router_topk_metal,
    qwen4_qsa_prep_rope_metal,
    qwen4_shared_gu_and_router_q6_metal,
    qwen4_shared_gu_swiglu_q6_metal,
)


# ---------------------------------------------------------------------------
# PLE n-gram hashing & zero-copy BF16 mmap storage
# ---------------------------------------------------------------------------

_MASK64 = (1 << 64) - 1
_SPLITMIX_GAMMA = 0x9E3779B97F4A7C15
_SPLITMIX_M1 = 0xBF58476D1CE4E5B9
_SPLITMIX_M2 = 0x94D049BB133111EB
_PRIME_1 = 10007
_PLE_SHARD_MARKER = ".ple.ple_embedding.ngram_embedding.shard_"


def _splitmix64(value: int) -> int:
    value = (value + _SPLITMIX_GAMMA) & _MASK64
    value = ((value ^ (value >> 30)) * _SPLITMIX_M1) & _MASK64
    value = ((value ^ (value >> 27)) * _SPLITMIX_M2) & _MASK64
    return (value ^ (value >> 31)) & _MASK64


def _build_layer_multipliers_np(
    unigram_vocab_size: int, ngram_size: int, ple_layer_index: int, seed: int
) -> np.ndarray:
    max_long = (1 << 63) - 1
    multiplier_max = max_long // max(unigram_vocab_size, 1)
    half_bound = max(1, multiplier_max // 2)
    base_seed = seed + _PRIME_1 * ple_layer_index
    multipliers = []
    for index in range(ngram_size):
        value = (base_seed + _SPLITMIX_GAMMA * (index + 1)) & _MASK64
        multipliers.append(2 * (_splitmix64(value) % half_bound) + 1)
    return np.array(multipliers, dtype=np.int64)


def _is_prime(value: int) -> bool:
    if value < 2:
        return False
    if value % 2 == 0:
        return value == 2
    for divisor in range(3, math.isqrt(value) + 1, 2):
        if value % divisor == 0:
            return False
    return True


def _find_nth_prime_after(start: int, count: int) -> int:
    prime = start
    for _ in range(count):
        prime += 1
        while not _is_prime(prime):
            prime += 1
    return prime


class BF16MMapNGramEmbedding:
    """Zero-copy `np.memmap` reader over sharded BF16 PLE safetensors tensors.

    Avoids wiring ~41 GB of cold n-gram lookup tables into Metal GPU RAM;
    materializes only the ~16 rows needed per token (3 KB/token) with an LRU
    row cache for hot n-grams.
    """

    def __init__(
        self,
        shards: list[tuple[int, int, np.memmap]],
        row_width: int,
        *,
        cache_rows: int = 65536,
    ):
        self._shards = shards
        self._starts = [s[0] for s in shards]
        self.row_count = shards[-1][1] if shards else 0
        self.row_width = row_width
        self.cache_rows = cache_rows
        self._cache: OrderedDict[int, np.ndarray] = OrderedDict()

    @classmethod
    def from_safetensors(
        cls,
        model_path: Path,
        key_prefix: str,
        num_shards: int,
        row_width: int,
        *,
        cache_rows: int = 65536,
    ) -> BF16MMapNGramEmbedding | None:
        sf_files = sorted(model_path.glob("*.safetensors"))
        if not sf_files:
            return None

        # Parse safetensors JSON headers to locate byte offsets of shard_0..shard_{N-1}.weight
        found: dict[int, tuple[Path, int, tuple[int, ...], str]] = {}
        for sf_path in sf_files:
            with open(sf_path, "rb") as f:
                header_len = struct.unpack("<Q", f.read(8))[0]
                header = json.loads(f.read(header_len))
            data_base = 8 + header_len
            for k, meta in header.items():
                if k == "__metadata__":
                    continue
                if not k.startswith(key_prefix) or not k.endswith(".weight"):
                    continue
                idx_str = k[len(key_prefix) : -len(".weight")]
                if not idx_str.isdigit():
                    continue
                s_idx = int(idx_str)
                off0, _off1 = meta["data_offsets"]
                found[s_idx] = (sf_path, data_base + int(off0), tuple(meta["shape"]), meta["dtype"])

        if len(found) != num_shards:
            return None

        shards: list[tuple[int, int, np.memmap]] = []
        row_cursor = 0
        for s_idx in range(num_shards):
            sf_path, byte_off, shape, dtype_str = found[s_idx]
            if dtype_str not in ("BF16", "F16"):
                raise ValueError(f"Unsupported PLE shard dtype '{dtype_str}' in {sf_path}")
            rows, cols = shape
            if cols != row_width:
                raise ValueError(f"PLE shard {s_idx} width {cols} != expected {row_width}")
            mm = np.memmap(
                sf_path,
                dtype=np.dtype("<u2"),
                mode="r",
                offset=byte_off,
                shape=(rows, cols),
            )
            shards.append((row_cursor, row_cursor + rows, mm))
            row_cursor += rows
        return cls(shards, row_width, cache_rows=cache_rows)

    def lookup_np(self, row_ids: np.ndarray, out_dtype: mx.Dtype = mx.float16) -> mx.array:
        """Gather `(..., H)` row IDs into an MLX array of shape `(..., H, row_width)`."""
        orig_shape = row_ids.shape
        flat_ids = row_ids.reshape(-1)
        n = flat_ids.shape[0]
        raw_u16 = np.empty((n, self.row_width), dtype=np.uint16)

        cache = self._cache
        cache_limit = self.cache_rows
        starts = self._starts
        shards = self._shards

        for i in range(n):
            rid = int(flat_ids[i])
            hit = cache.get(rid)
            if hit is not None:
                raw_u16[i] = hit
                if cache_limit > 0:
                    cache.move_to_end(rid)
                continue
            s_idx = bisect_right(starts, rid) - 1
            s_start, _s_end, mm = shards[s_idx]
            row = np.array(mm[rid - s_start], copy=True)
            raw_u16[i] = row
            if cache_limit > 0:
                cache[rid] = row
                if len(cache) > cache_limit:
                    cache.popitem(last=False)

        # Convert raw BF16 uint16 bit pattern -> MLX bfloat16 -> out_dtype
        arr = mx.array(raw_u16.reshape(*orig_shape, self.row_width)).view(mx.bfloat16)
        return arr.astype(out_dtype) if out_dtype != mx.bfloat16 else arr


_IQ4_NL_KVALUES = np.array(
    [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113],
    dtype=np.float32,
)


class GGUFIQ4NLMMapNGramEmbedding:
    """Zero-copy `np.memmap` reader over a GGUF `IQ4_NL` PLE/Engram file (`~11 GB`).

    Drop-in compact alternative to the 41 GB BF16 safetensors PLE table,
    compatible with standard `Qwen4-35B-A3B-engram-IQ4_NL.gguf_file` files.
    """

    def __init__(
        self,
        mm: np.memmap,
        row_width: int,
        *,
        cache_rows: int = 65536,
    ):
        self._mm = mm
        self.row_count = int(mm.shape[0])
        self.row_width = row_width
        self._blocks_per_row = row_width // 32
        self.cache_rows = cache_rows
        self._cache: OrderedDict[int, np.ndarray] = OrderedDict()

    @classmethod
    def from_gguf(
        cls,
        gguf_path: Path,
        row_width: int,
        *,
        cache_rows: int = 65536,
    ) -> GGUFIQ4NLMMapNGramEmbedding | None:
        if not gguf_path.exists() or row_width % 32 != 0:
            return None
        with open(gguf_path, "rb") as f:
            if f.read(4) != b"GGUF":
                return None
            _ver, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))

            def _rstr() -> str:
                ln = struct.unpack("<Q", f.read(8))[0]
                return f.read(ln).decode("utf-8", "replace")

            def _rval(t: int) -> Any:
                if t in (0, 1, 7):
                    return struct.unpack("<B", f.read(1))[0]
                if t in (2, 3):
                    return struct.unpack("<H", f.read(2))[0]
                if t in (4, 5):
                    return struct.unpack("<I", f.read(4))[0]
                if t == 6:
                    return struct.unpack("<f", f.read(4))[0]
                if t in (10, 11):
                    return struct.unpack("<Q", f.read(8))[0]
                if t == 12:
                    return struct.unpack("<d", f.read(8))[0]
                if t == 8:
                    return _rstr()
                if t == 9:
                    et, ln = struct.unpack("<IQ", f.read(12))
                    return [_rval(et) for _ in range(ln)]
                raise ValueError(f"Unsupported GGUF metadata type {t}")

            align = 32
            for _ in range(n_kv):
                k = _rstr()
                vt = struct.unpack("<I", f.read(4))[0]
                val = _rval(vt)
                if k == "general.alignment":
                    align = int(val)

            target: tuple[tuple[int, ...], int, int] | None = None
            for _ in range(n_tensors):
                name = _rstr()
                nd = struct.unpack("<I", f.read(4))[0]
                dims = struct.unpack(f"<{nd}Q", f.read(8 * nd))
                ttype, off = struct.unpack("<IQ", f.read(12))
                if target is None or "per_layer_token_embd" in name:
                    target = (dims, int(ttype), int(off))
            pos = f.tell()

        if target is None:
            return None
        dims, ttype, off = target
        if ttype != 20 or len(dims) != 2 or int(dims[0]) != row_width:
            raise ValueError(
                f"Expected GGML IQ4_NL (type=20) with dim0={row_width} in {gguf_path}, got type={ttype} dims={dims}"
            )
        data_start = ((pos + align - 1) // align) * align + off
        row_bytes = (row_width // 32) * 18
        mm = np.memmap(
            gguf_path,
            dtype=np.uint8,
            mode="r",
            offset=data_start,
            shape=(int(dims[1]), row_bytes),
        )
        return cls(mm, row_width, cache_rows=cache_rows)

    def lookup_np(self, row_ids: np.ndarray, out_dtype: mx.Dtype = mx.float16) -> mx.array:
        orig_shape = row_ids.shape
        flat_ids = row_ids.reshape(-1)
        n = flat_ids.shape[0]
        out_f16 = np.empty((n, self.row_width), dtype=np.float16)

        cache = self._cache
        cache_limit = self.cache_rows
        mm = self._mm
        bpr = self._blocks_per_row
        kval = _IQ4_NL_KVALUES

        for i in range(n):
            rid = int(flat_ids[i])
            hit = cache.get(rid)
            if hit is not None:
                out_f16[i] = hit
                if cache_limit > 0:
                    cache.move_to_end(rid)
                continue
            raw = np.array(mm[rid], copy=True).reshape(bpr, 18)
            d = raw[:, :2].view(np.float16).astype(np.float32)
            qs = raw[:, 2:]
            row = (np.concatenate([kval[qs & 0x0F], kval[qs >> 4]], axis=1) * d).reshape(
                self.row_width
            ).astype(np.float16)
            out_f16[i] = row
            if cache_limit > 0:
                cache[rid] = row
                if len(cache) > cache_limit:
                    cache.popitem(last=False)

        arr = mx.array(out_f16.reshape(*orig_shape, self.row_width))
        return arr.astype(out_dtype) if out_dtype != mx.float16 else arr


_EXL3_NGRAM_MUL1_LUT_F32: np.ndarray | None = None


def _exl3_ngram_mul1_lut_f32() -> np.ndarray:
    """Bit-exact 65536-entry `mul1` fp16 codebook matching ExLlamaV3 `ngram_codec.mul1_codebook`."""
    global _EXL3_NGRAM_MUL1_LUT_F32
    if _EXL3_NGRAM_MUL1_LUT_F32 is None:
        s = np.arange(65536, dtype=np.uint64)
        prod = (s * np.uint64(0x83DCD12D)) & np.uint64(0xFFFFFFFF)
        bsum = (
            (prod & np.uint64(255))
            + ((prod >> np.uint64(8)) & np.uint64(255))
            + ((prod >> np.uint64(16)) & np.uint64(255))
            + ((prod >> np.uint64(24)) & np.uint64(255))
        )
        h = (np.uint64(1024) + bsum).astype(np.float32)
        k_inv = np.array([0x1EEE], dtype=np.uint16).view(np.float16).astype(np.float32)[0]
        k_bias = np.array([0xC931], dtype=np.uint16).view(np.float16).astype(np.float32)[0]
        _EXL3_NGRAM_MUL1_LUT_F32 = (h * k_inv + k_bias).astype(np.float16).astype(np.float32)
    return _EXL3_NGRAM_MUL1_LUT_F32


class EXL3TrellisMMapNGramEmbedding:
    """Zero-copy `np.memmap` reader for ExLlamaV3 `exl3_ngram_trellis` safetensors tables.

    Natively decodes the compact `~9.8 GB` `K=4` (or any `K=1..8`) tail-biting `mul1`
    trellis n-gram table written by ExLlamaV3 v1.7.1+ (`convert.py -ngb K` /
    `util/convert_ngram.py`), matching `NgramTableReader.dequant()` bit-for-bit.
    """

    def __init__(
        self,
        mm: np.memmap,
        *,
        k_bits: int,
        row_width: int,
        head_bias: np.ndarray,
        head_offsets: np.ndarray,
        head_vocab_sizes: np.ndarray | None = None,
        layer_multipliers: np.ndarray | None = None,
        cache_rows: int = 65536,
    ):
        self._mm = mm
        self.k_bits = int(k_bits)
        self.row_count = int(mm.shape[0])
        self.row_width = int(row_width)
        self.head_bias_f32 = np.asarray(head_bias, dtype=np.float16).astype(np.float32)
        self.head_offsets = np.asarray(head_offsets, dtype=np.int64)
        self.head_vocab_sizes = (
            np.asarray(head_vocab_sizes, dtype=np.int64) if head_vocab_sizes is not None else None
        )
        self.layer_multipliers = (
            np.asarray(layer_multipliers, dtype=np.int64) if layer_multipliers is not None else None
        )
        self._num_heads = int(self.head_offsets.shape[0])
        self._lut = _exl3_ngram_mul1_lut_f32()
        self.cache_rows = cache_rows
        self._cache: OrderedDict[int, np.ndarray] = OrderedDict()

        # Precompute ring unpack indices once for fast per-row vectorized decode
        stream_words = int(mm.shape[1]) - 1
        bit = np.arange(self.row_width, dtype=np.int64) * self.k_bits
        self._w0 = bit >> 4
        self._w1 = (self._w0 + 1) % stream_words
        self._bit_shift = (bit & 15).astype(np.uint32)
        self._sym_mask = np.uint32((1 << self.k_bits) - 1)
        n_steps = (15 + self.k_bits) // self.k_bits
        base_idx = np.arange(self.row_width, dtype=np.int64)
        self._roll_steps = [
            ((base_idx - j) % self.row_width, np.uint32(j * self.k_bits))
            for j in range(n_steps)
        ]

    @classmethod
    def from_safetensors(
        cls,
        sf_path: Path,
        *,
        key_prefix: str | None = None,
        row_width: int | None = None,
        cache_rows: int = 65536,
    ) -> EXL3TrellisMMapNGramEmbedding | None:
        if not sf_path.exists() or not sf_path.is_file():
            return None
        try:
            with open(sf_path, "rb") as f:
                raw_len = f.read(8)
                if len(raw_len) < 8:
                    return None
                hlen = struct.unpack("<Q", raw_len)[0]
                if hlen <= 0 or hlen > 64 * 1024 * 1024:
                    return None
                header = json.loads(f.read(hlen))
        except Exception:
            return None

        meta = header.pop("__metadata__", None)
        if not isinstance(meta, dict) or meta.get("format") != "exl3_ngram_trellis":
            return None

        k_bits = int(meta["K"])
        meta_dim = int(meta.get("row_dim", 160))
        if row_width is not None and meta_dim != row_width:
            return None
        data_base = 8 + hlen

        entries = header
        if key_prefix is not None:
            matched = {k: v for k, v in header.items() if k.startswith(key_prefix + ".")}
            if matched:
                entries = matched

        def _resolve(suffix: str) -> str | None:
            keys = [k for k in entries if k.endswith(suffix)]
            return keys[0] if len(keys) == 1 else None

        def _read_small(suffix: str, dtype: Any) -> np.ndarray | None:
            k = _resolve(suffix)
            if k is None:
                return None
            info = entries[k]
            s0, s1 = info["data_offsets"]
            with open(sf_path, "rb") as f:
                f.seek(data_base + s0)
                raw = f.read(s1 - s0)
            return np.frombuffer(raw, dtype=dtype).copy().reshape(tuple(info["shape"]))

        head_bias = _read_small(".head_bias", np.float16)
        head_offsets = _read_small(".head_offsets", np.int64)
        if head_bias is None or head_offsets is None:
            return None
        head_vocab_sizes = _read_small(".head_vocab_sizes", np.int64)
        layer_multipliers = _read_small(".layer_multipliers", np.int64)

        shard_keys = [k for k in entries if k.endswith(".trellis") and ".shard_" in k]
        if shard_keys:
            shard_keys.sort(key=lambda k: int(k.rsplit(".shard_", 1)[1].split(".")[0]))
            infos = [entries[k] for k in shard_keys]
            num_rows = sum(int(i["shape"][0]) for i in infos)
            row_words = int(infos[0]["shape"][1])
            if not all(int(i["shape"][1]) == row_words for i in infos):
                return None
            if not all(a["data_offsets"][1] == b["data_offsets"][0] for a, b in zip(infos, infos[1:])):
                return None
            info0 = infos[0]
        else:
            tk = _resolve(".trellis")
            if tk is None:
                return None
            info0 = entries[tk]
            num_rows, row_words = int(info0["shape"][0]), int(info0["shape"][1])

        expected_words = 1 + (meta_dim * k_bits) // 16
        if row_words != expected_words:
            raise ValueError(
                f"{sf_path}: expected {expected_words} uint16 words/row for K={k_bits}, dim={meta_dim}, got {row_words}"
            )

        trellis_offset = data_base + int(info0["data_offsets"][0])
        mm = np.memmap(
            sf_path,
            dtype=np.uint16,
            mode="r",
            offset=trellis_offset,
            shape=(num_rows, row_words),
        )
        return cls(
            mm,
            k_bits=k_bits,
            row_width=meta_dim,
            head_bias=head_bias,
            head_offsets=head_offsets,
            head_vocab_sizes=head_vocab_sizes,
            layer_multipliers=layer_multipliers,
            cache_rows=cache_rows,
        )

    def _decode_row(self, rid: int) -> np.ndarray:
        raw = np.array(self._mm[rid], copy=True)
        scale = raw[:1].view(np.float16).astype(np.float32)[0]
        stream = raw[1:].astype(np.uint32)
        window = stream[self._w0] | (stream[self._w1] << np.uint32(16))
        symbols = (window >> self._bit_shift) & self._sym_mask
        states = np.zeros(self.row_width, dtype=np.uint32)
        for ridx, sh in self._roll_steps:
            states |= symbols[ridx] << sh
        states &= np.uint32(0xFFFF)
        head = int(np.searchsorted(self.head_offsets, rid, side="right")) - 1
        if head < 0:
            head = 0
        elif head >= self._num_heads:
            head = self._num_heads - 1
        return (self._lut[states] * scale + self.head_bias_f32[head]).astype(np.float16)

    def _decode_rows(self, rids: np.ndarray) -> np.ndarray:
        """Vectorized batch trellis decode for `(M,)` row IDs -> `(M, row_width)` float16."""
        raw = np.array(self._mm[rids], copy=True)  # (M, 1 + stream_words) uint16
        scales = raw[:, :1].view(np.float16).astype(np.float32)  # (M, 1)
        stream = raw[:, 1:].astype(np.uint32)  # (M, stream_words)
        window = stream[:, self._w0] | (stream[:, self._w1] << np.uint32(16))
        symbols = (window >> self._bit_shift[None, :]) & self._sym_mask
        states = np.zeros((rids.shape[0], self.row_width), dtype=np.uint32)
        for ridx, sh in self._roll_steps:
            states |= symbols[:, ridx] << sh
        states &= np.uint32(0xFFFF)
        heads = np.clip(
            np.searchsorted(self.head_offsets, rids, side="right") - 1,
            0,
            self._num_heads - 1,
        )
        return (self._lut[states] * scales + self.head_bias_f32[heads]).astype(np.float16)

    def lookup_np(self, row_ids: np.ndarray, out_dtype: mx.Dtype = mx.float16) -> mx.array:
        orig_shape = row_ids.shape
        flat_ids = row_ids.reshape(-1)
        n = flat_ids.shape[0]
        out_f16 = np.empty((n, self.row_width), dtype=np.float16)

        cache = self._cache
        cache_limit = self.cache_rows
        miss_positions: list[int] = []
        miss_rids: list[int] = []
        for i in range(n):
            rid = int(flat_ids[i])
            hit = cache.get(rid)
            if hit is not None:
                out_f16[i] = hit
                if cache_limit > 0:
                    cache.move_to_end(rid)
            else:
                miss_positions.append(i)
                miss_rids.append(rid)

        if miss_rids:
            # Deduplicate misses so repeated n-grams in prefill/batch decode only once
            uniq_rids, inv = np.unique(np.asarray(miss_rids, dtype=np.int64), return_inverse=True)
            decoded_uniq = self._decode_rows(uniq_rids)
            out_f16[miss_positions] = decoded_uniq[inv]
            if cache_limit > 0:
                for u_idx, rid_val in enumerate(uniq_rids.tolist()):
                    cache[rid_val] = decoded_uniq[u_idx]
                    if len(cache) > cache_limit:
                        cache.popitem(last=False)

        arr = mx.array(out_f16.reshape(*orig_shape, self.row_width))
        return arr.astype(out_dtype) if out_dtype != mx.float16 else arr


# ---------------------------------------------------------------------------
# Layer Caches with O(1) Speculative Verify / Rollback & MTP Snapshot
# ---------------------------------------------------------------------------

class Qwen4LinearLayerCache(ArraysCache):
    """Per-layer cache for GDN linear attention (+ optional PLE conv & token history)."""

    def __init__(self, has_ple: bool = False):
        super().__init__(size=3 if has_ple else 2)
        self.has_ple = has_ple
        self.offset: int = 0
        self.ple_tok_hist: np.ndarray | None = None

        # Speculative verify staging buffers
        self._spec_verifying: bool = False
        self._spec_conv_steps: mx.array | None = None
        self._spec_state_steps: mx.array | None = None
        self._spec_replay: tuple[Any, mx.array | None, mx.array | None, mx.array] | None = None
        self._spec_ple_conv_window: mx.array | None = None
        self._spec_ple_tok_window: np.ndarray | None = None

    def begin_speculative_verify(self) -> None:
        self._spec_verifying = True
        self._spec_conv_steps = None
        self._spec_state_steps = None
        self._spec_replay = None
        self._spec_ple_conv_window = None
        self._spec_ple_tok_window = None

    def commit_speculative_step(self, keep_steps: int, total_steps: int) -> None:
        self._spec_verifying = False
        trim_n = total_steps - keep_steps
        if keep_steps > 0 and self._spec_conv_steps is not None and self._spec_state_steps is not None:
            idx = keep_steps - 1
            self[0] = self._spec_conv_steps[idx]
            self[1] = self._spec_state_steps[idx]
        elif trim_n > 0 and keep_steps > 0 and self._spec_replay is not None:
            # Zero-overhead rollback: only replay the `keep_steps` accepted tokens on rejection!
            gdn_mod, prev_conv, prev_state, qkvzab = self._spec_replay
            new_conv, new_state = gdn_mod._replay_state(
                prev_conv, prev_state, qkvzab[:, :keep_steps, :]
            )
            self[0] = new_conv
            self[1] = new_state
        if self.has_ple and trim_n > 0 and keep_steps > 0:
            if self._spec_ple_conv_window is not None:
                # _spec_ple_conv_window has shape (B, state_len + total_steps, C)
                state_len = self._spec_ple_conv_window.shape[1] - total_steps
                self[2] = self._spec_ple_conv_window[:, keep_steps : keep_steps + state_len, :]
            if self._spec_ple_tok_window is not None:
                ctx_len = self._spec_ple_tok_window.shape[1] - total_steps
                self.ple_tok_hist = self._spec_ple_tok_window[:, keep_steps : keep_steps + ctx_len].copy()
        if trim_n > 0:
            self.offset = max(0, self.offset - trim_n)
        self._spec_conv_steps = None
        self._spec_state_steps = None
        self._spec_replay = None
        self._spec_ple_conv_window = None
        self._spec_ple_tok_window = None


class Qwen4QSACache(ArraysCache):
    """Pre-allocated KV + QSA compressed-indexer cache with O(1) rollback & MTP snapshot."""

    step: int = 256
    max_step: int = 4096

    def __init__(self, compress_ratio: int = 4):
        super().__init__(size=4)
        # self[0]: keys (B, Hkv, cap, D)
        # self[1]: values (B, Hkv, cap, D)
        # self[2]: raw_idx_keys (B, cap, D_idx)
        # self[3]: idx_block_keys (B, 1, blk_cap, D_idx)
        self.offset: int = 0
        self.blk_offset: int = 0
        self.compress_ratio = compress_ratio

    @classmethod
    def _next_cap(cls, cur_cap: int, needed: int, min_step: int = 256, max_step: int = 4096) -> int:
        if cur_cap <= 0:
            return ((needed + min_step - 1) // min_step) * min_step
        chunk = min(max(min_step, cur_cap), max_step)
        target = max(needed, cur_cap + chunk)
        return ((target + min_step - 1) // min_step) * min_step

    def update_kv(self, keys: mx.array, values: mx.array) -> tuple[mx.array, mx.array]:
        prev = self.offset
        b, hkv, s, d = keys.shape
        if self[0] is None or (prev + s) > self[0].shape[2]:
            cur_cap = self[0].shape[2] if self[0] is not None else 0
            new_cap = self._next_cap(cur_cap, prev + s, self.step, self.max_step)
            add_steps = new_cap - prev
            new_k = mx.zeros((b, hkv, add_steps, d), dtype=keys.dtype)
            new_v = mx.zeros((b, hkv, add_steps, d), dtype=values.dtype)
            if self[0] is not None:
                if prev < self[0].shape[2]:
                    self[0] = self[0][..., :prev, :]
                    self[1] = self[1][..., :prev, :]
                self[0] = mx.concatenate([self[0], new_k], axis=2)
                self[1] = mx.concatenate([self[1], new_v], axis=2)
            else:
                self[0], self[1] = new_k, new_v
        self.offset = prev + s
        self[0][..., prev : self.offset, :] = keys
        self[1][..., prev : self.offset, :] = values
        return self[0][..., : self.offset, :], self[1][..., : self.offset, :]

    def update_raw_index_keys(self, raw_k: mx.array, prev_offset: int) -> mx.array:
        b, s, d = raw_k.shape
        new_end = prev_offset + s
        if self[2] is None or new_end > self[2].shape[1]:
            cur_cap = self[2].shape[1] if self[2] is not None else 0
            new_cap = self._next_cap(cur_cap, new_end, self.step, self.max_step)
            add_steps = new_cap - prev_offset
            new_buf = mx.zeros((b, add_steps, d), dtype=raw_k.dtype)
            if self[2] is not None:
                if prev_offset < self[2].shape[1]:
                    self[2] = self[2][:, :prev_offset, :]
                self[2] = mx.concatenate([self[2], new_buf], axis=1)
            else:
                self[2] = new_buf
        self[2][:, prev_offset:new_end, :] = raw_k
        return self[2][:, :new_end, :]

    def update_blk_keys(
        self, pooled: mx.array | None, first_new: int, max_complete: int
    ) -> tuple[mx.array | None, int]:
        """Append compressed indexer blocks in-place into pre-allocated contiguous `self[3]`."""
        if pooled is not None and max_complete > first_new:
            b, _, _, d = pooled.shape
            if self[3] is None or max_complete > self[3].shape[2]:
                cur_cap = self[3].shape[2] if self[3] is not None else 0
                new_cap = self._next_cap(cur_cap, max_complete, 64, 1024)
                add_blks = new_cap - first_new
                new_buf = mx.zeros((b, 1, add_blks, d), dtype=pooled.dtype)
                if self[3] is not None and first_new > 0:
                    prefix = (
                        self[3][:, :, :first_new, :] if first_new < self[3].shape[2] else self[3]
                    )
                    self[3] = mx.concatenate([prefix, new_buf], axis=2)
                else:
                    self[3] = new_buf
            self[3][:, :, first_new:max_complete, :] = pooled
            self.blk_offset = max_complete
        elif self[3] is not None and self.blk_offset > max_complete:
            self.blk_offset = max_complete
        return self[3], self.blk_offset

    def begin_speculative_verify(self) -> None:
        pass

    def commit_speculative_step(self, keep_steps: int, total_steps: int) -> None:
        trim_n = total_steps - keep_steps
        if trim_n > 0:
            self.offset = max(0, self.offset - trim_n)
            max_blk = self.offset // self.compress_ratio
            if self.blk_offset > max_blk:
                self.blk_offset = max_blk

    def trim(self, n: int) -> int:
        n = min(self.offset, n)
        self.offset -= n
        max_blk = self.offset // self.compress_ratio
        if self.blk_offset > max_blk:
            self.blk_offset = max_blk
        return n

    def snapshot(self) -> tuple[Any, ...]:
        return (self.offset, self.blk_offset, self[0], self[1], self[2], self[3])

    def restore(self, snap: tuple[Any, ...]) -> None:
        self.offset, self.blk_offset, self[0], self[1], self[2], self[3] = snap


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class Qwen4MoeModelArgs:
    """Configuration dataclass for Qwen4-35B-A3B (`qwen4_moe` / `qwen4_exp`)."""

    model_type: str = "qwen4_moe"
    vocab_size: int = 248320
    hidden_size: int = 2048
    num_hidden_layers: int = 40
    num_attention_heads: int = 16
    num_key_value_heads: int = 2
    head_dim: int = 256
    rms_norm_eps: float = 1e-6
    attention_bias: bool = False
    tie_word_embeddings: bool = False
    eos_token_id: int = 248044

    # RoPE
    rope_theta: float = 10_000_000.0
    partial_rotary_factor: float = 0.25

    # Layer schedule
    layer_types: list[str] = field(default_factory=list)
    full_attention_interval: int = 4

    # Linear attention (GDN)
    linear_num_key_heads: int = 16
    linear_num_value_heads: int = 32
    linear_key_head_dim: int = 128
    linear_value_head_dim: int = 128
    linear_conv_kernel_dim: int = 4
    output_gate_type: str = "sigmoid"

    # QSA sparse indexer
    indexer_n_heads: int = 4
    indexer_kv_heads: int = 1
    indexer_head_dim: int = 128
    indexer_budget: int = 2048
    indexer_compress_ratio: int = 4

    # Hyper-connections (GatedResidual)
    hc_count: int = 4
    hc_lowrank: int = 256

    # MoE
    num_experts: int = 256
    num_experts_per_tok: int = 8
    moe_intermediate_size: int = 512
    shared_expert_intermediate_size: int = 512
    norm_topk_prob: bool = True

    # PLE / Engram
    ple_layer_ids: list[int] = field(default_factory=lambda: [2])
    ple_embed_dim: int = 2048
    ple_conv_kernel_size: int = 4
    ngram_size: int = 3
    heads_per_ngram: int = 8
    ngram_vocab_size_base: int = 10_000_000
    make_ngram_vocab_size_divisible_by: int = 512
    split_ngram_parts: int = 128
    seed: int = 42

    # MTP
    mtp_num_hidden_layers: int = 1
    mtp_rope_theta: float = 10_000_000.0

    @classmethod
    def from_dict(cls, params: dict[str, Any]) -> Qwen4MoeModelArgs:
        text = params.get("text_config", params)
        rope = text.get("rope_parameters") or {}
        mtp = text.get("mtp") or {}
        num_layers = int(text.get("num_hidden_layers", 40))
        interval = int(text.get("full_attention_interval", 4))

        layer_types = list(text.get("layer_types") or [])
        if not layer_types:
            layer_types = [
                "full_attention" if (i + 1) % interval == 0 else "linear_attention"
                for i in range(num_layers)
            ]

        eos_raw = text.get("eos_token_id", params.get("eos_token_id", 248044))
        eos_id = int(eos_raw[0]) if isinstance(eos_raw, list) else int(eos_raw)

        return cls(
            model_type=str(params.get("model_type", "qwen4_moe")),
            vocab_size=int(text.get("vocab_size", 248320)),
            hidden_size=int(text.get("hidden_size", 2048)),
            num_hidden_layers=num_layers,
            num_attention_heads=int(text.get("num_attention_heads", 16)),
            num_key_value_heads=int(text.get("num_key_value_heads", 2)),
            head_dim=int(text.get("head_dim", 256)),
            rms_norm_eps=float(text.get("rms_norm_eps", 1e-6)),
            attention_bias=bool(text.get("attention_bias", False)),
            tie_word_embeddings=bool(
                params.get("tie_word_embeddings", text.get("tie_word_embeddings", False))
            ),
            eos_token_id=eos_id,
            rope_theta=float(rope.get("rope_theta", text.get("rope_theta", 10_000_000.0))),
            partial_rotary_factor=float(
                rope.get("partial_rotary_factor", text.get("partial_rotary_factor", 0.25))
            ),
            layer_types=layer_types,
            full_attention_interval=interval,
            linear_num_key_heads=int(text.get("linear_num_key_heads", 16)),
            linear_num_value_heads=int(text.get("linear_num_value_heads", 32)),
            linear_key_head_dim=int(text.get("linear_key_head_dim", 128)),
            linear_value_head_dim=int(text.get("linear_value_head_dim", 128)),
            linear_conv_kernel_dim=int(text.get("linear_conv_kernel_dim", 4)),
            output_gate_type=str(text.get("output_gate_type") or text.get("hidden_act") or "sigmoid"),
            indexer_n_heads=int(text.get("indexer_n_heads", 4)),
            indexer_kv_heads=int(text.get("indexer_kv_heads", 1)),
            indexer_head_dim=int(text.get("indexer_head_dim", 128)),
            indexer_budget=int(text.get("indexer_budget", 2048)),
            indexer_compress_ratio=int(text.get("indexer_compress_ratio", 4)),
            hc_count=int(text.get("hc_count", 4)),
            hc_lowrank=int(text.get("hc_lowrank", 256)),
            num_experts=int(text.get("num_experts", 256)),
            num_experts_per_tok=int(text.get("num_experts_per_tok", 8)),
            moe_intermediate_size=int(text.get("moe_intermediate_size", 512)),
            shared_expert_intermediate_size=int(text.get("shared_expert_intermediate_size", 512)),
            norm_topk_prob=bool(text.get("norm_topk_prob", True)),
            ple_layer_ids=[int(i) for i in (text.get("ple_layer_ids") or [])],
            ple_embed_dim=int(text.get("ple_embed_dim", text.get("hidden_size", 2048))),
            ple_conv_kernel_size=int(text.get("ple_conv_kernel_size", 4)),
            ngram_size=int(text.get("ngram_size", 3)),
            heads_per_ngram=int(text.get("heads_per_ngram", 8)),
            ngram_vocab_size_base=int(text.get("ngram_vocab_size_base", 10_000_000)),
            make_ngram_vocab_size_divisible_by=int(text.get("make_ngram_vocab_size_divisible_by", 512)),
            split_ngram_parts=int(text.get("split_ngram_parts", 128)),
            seed=int(text.get("seed", 42)),
            mtp_num_hidden_layers=int(
                text.get("mtp_num_hidden_layers", mtp.get("num_hidden_layers", 1))
            ),
            mtp_rope_theta=float(mtp.get("rope_theta", rope.get("rope_theta", 10_000_000.0))),
        )


# ---------------------------------------------------------------------------
# Norms & GatedResidual (Hyper-Connections)
# ---------------------------------------------------------------------------

class Qwen4RMSNorm(nn.Module):
    """Zero-centered `(1 + weight)` RMSNorm with optional grouping."""

    def __init__(self, dim: int, group_size: int | None = None, eps: float = 1e-6):
        super().__init__()
        self.dim = dim
        self.group_size = group_size
        self.eps = eps
        self.weight = mx.zeros((dim,), dtype=mx.float16)

    def __call__(self, x: mx.array) -> mx.array:
        if self.group_size is not None and self.group_size != self.dim:
            return qwen4_grouped_rmsnorm_metal(
                x, self.weight, group_size=self.group_size, eps=self.eps
            )
        xf = x.astype(mx.float32)
        xf = xf * mx.rsqrt(mx.mean(xf * xf, axis=-1, keepdims=True) + self.eps)
        return (xf * (1.0 + self.weight.astype(mx.float32))).astype(x.dtype)


@mx.compile
def _split_down_inj(out: mx.array, lowrank: int, inv_hc: float) -> tuple[mx.array, mx.array]:
    return nn.silu(out[..., :lowrank] * inv_hc), 2.0 * mx.sigmoid(out[..., lowrank:] * inv_hc)


@mx.compile
def _route_topk_compiled(
    gates: mx.array,
    top_k: int,
    norm_topk_prob: bool,
) -> tuple[mx.array, mx.array]:
    probs = mx.softmax(gates, axis=-1, precise=True)
    inds = mx.argpartition(probs, kth=-top_k, axis=-1)[..., -top_k:]
    scores = mx.take_along_axis(probs, inds, axis=-1)
    if norm_topk_prob:
        scores = scores / (mx.sum(scores, axis=-1, keepdims=True) + 1e-20)
    return inds.astype(mx.uint32), scores.astype(gates.dtype)


@mx.compile
def _fused_swiglu_split(gu: mx.array) -> mx.array:
    g, u = mx.split(gu, 2, axis=-1)
    return nn.silu(g) * u


@mx.compile
def _fused_swiglu_split_with_sgate(gug: mx.array) -> tuple[mx.array, mx.array]:
    half = (gug.shape[-1] - 1) // 2
    g = gug[..., :half]
    u = gug[..., half : 2 * half]
    sg = gug[..., -1]
    return nn.silu(g) * u, sg


@mx.compile
def _ple_signed_sqrt_gate(key_normed: mx.array, query_normed: mx.array, value: mx.array) -> mx.array:
    inv_sqrt_d = key_normed.shape[-1] ** -0.5
    gate = mx.sum(
        key_normed.astype(mx.float32) * query_normed.astype(mx.float32),
        axis=-1,
        keepdims=True,
    ) * inv_sqrt_d
    gate = mx.sqrt(mx.maximum(mx.abs(gate), 1e-6)) * mx.sign(gate)
    return (mx.sigmoid(gate) * value[:, :, None, :].astype(mx.float32)).astype(value.dtype)


def _reconstruct_linear_weight(mod: nn.Module) -> tuple[mx.array, mx.array | None]:
    """Reconstruct exact `(out_features, in_features)` FP16 weight & optional bias from EXL3Linear/Linear."""
    if isinstance(mod, EXL3Linear):
        w = mod(mx.eye(mod.in_features, dtype=mx.float16)).T
        bias = mod["bias"].astype(mx.float16) if "bias" in mod else None
        if bias is not None:
            w = w - bias[:, None]
        return w.astype(mx.float16), bias
    assert isinstance(mod, nn.Linear)
    bias = mod["bias"].astype(mx.float16) if "bias" in mod else None
    return mod.weight.astype(mx.float16), bias


def _make_qlinear(
    weight: mx.array,
    bits: int,
    *,
    group_size: int = 64,
    bias: mx.array | None = None,
) -> nn.QuantizedLinear:
    """Pack an FP16 `(out, in)` weight into an Apple MLX native `QuantizedLinear`."""
    out_f, in_f = weight.shape
    lin = nn.Linear(in_f, out_f, bias=(bias is not None))
    lin.weight = weight
    if bias is not None:
        lin.bias = bias
    return nn.QuantizedLinear.from_linear(lin, group_size=group_size, bits=bits)


class Qwen4GatedResidual(nn.Module):
    """Qwen4 4-stream hyper-connection mix & residual injection gate."""

    def __init__(self, args: Qwen4MoeModelArgs, use_combine: bool = True):
        super().__init__()
        self.hc_count = args.hc_count
        self.hidden_size = args.hidden_size
        self.hc_lowrank = args.hc_lowrank
        self._inv_hc = 1.0 / float(self.hc_count)
        hc_hidden = self.hc_count * self.hidden_size
        self.hc_norm = Qwen4RMSNorm(hc_hidden, group_size=self.hidden_size, eps=args.rms_norm_eps)
        self.input_mix_weight_down = nn.Linear(hc_hidden, args.hc_lowrank, bias=False)
        self.input_mix_weight_up = nn.Linear(args.hc_lowrank, hc_hidden, bias=False)
        self.down_inj_proj: nn.Module | None = None
        self.use_combine = use_combine
        if use_combine:
            self.block_inject_weight = nn.Linear(hc_hidden, self.hc_count, bias=False)

    def from_normed(
        self,
        normed: mx.array,
        *,
        suh_pre: mx.array | None = None,
    ):
        """Compute `(mixed_input[, mixed_h], injection_weights)` from already-normalized streams."""
        fast = self.__dict__.get("_fast_q8")
        if fast is not None and suh_pre is None:
            rows_n = normed.shape[0] * normed.shape[1]
            if rows_n <= 8:
                di_w, di_s, di_b, up_w, up_s, up_b = fast
                mix, inj = qwen4_hc_down_inj_q8_metal(
                    normed, di_w, di_s, di_b, lowrank=256, hc_count=4
                )
                mixed = qwen4_hc_up_mix_collapse_q8_metal(
                    mix, normed, up_w, up_s, up_b, hc_count=4, hidden_size=2048
                )
                return mixed, inj
        fast_mix = self.__dict__.get("_fast_q8_mix")
        if fast_mix is not None and suh_pre is None:
            rows_n = normed.shape[0] * normed.shape[1]
            if rows_n <= 8:
                dn_w, dn_s, dn_b, up_w, up_s, up_b = fast_mix
                mix = qwen4_hc_down_only_q8_metal(
                    normed, dn_w, dn_s, dn_b, lowrank=256
                )
                return qwen4_hc_up_mix_collapse_q8_metal(
                    mix, normed, up_w, up_s, up_b, hc_count=4, hidden_size=2048
                )
        inv_hc = self._inv_hc
        if self.down_inj_proj is not None and self.use_combine:
            di_mod = self.down_inj_proj
            up = self.input_mix_weight_up
            rows_n = normed.shape[0] * normed.shape[1]
            if (
                suh_pre is None
                and rows_n <= 4
                and self.hc_count == 4
                and self.hc_lowrank == 256
                and self.hidden_size == 2048
                and isinstance(di_mod, nn.QuantizedLinear)
                and di_mod.bits == 8
                and di_mod.group_size == 64
                and di_mod.biases is not None
                and isinstance(up, nn.QuantizedLinear)
                and up.bits == 8
                and up.group_size == 64
                and up.biases is not None
            ):
                mix, inj = qwen4_hc_down_inj_q8_metal(
                    normed,
                    di_mod.weight,
                    di_mod.scales,
                    di_mod.biases,
                    lowrank=256,
                    hc_count=4,
                )
                mixed = qwen4_hc_up_mix_collapse_q8_metal(
                    mix,
                    normed,
                    up.weight,
                    up.scales,
                    up.biases,
                    hc_count=4,
                    hidden_size=2048,
                )
                return mixed, inj
            di = di_mod(normed)
            mix, inj = _split_down_inj(di, self.hc_lowrank, inv_hc)
            w_up = up(mix)
            mixed_res = qwen4_hc_mix_collapse_metal(
                w_up,
                normed,
                hc_count=self.hc_count,
                hidden_size=self.hidden_size,
                suh_pre=suh_pre,
            )
            if suh_pre is not None:
                mixed, mixed_h = mixed_res
                return mixed, mixed_h, inj
            return mixed_res, inj

        mix = nn.silu(self.input_mix_weight_down(normed) * inv_hc)
        w_up = self.input_mix_weight_up(mix)
        mixed_res = qwen4_hc_mix_collapse_metal(
            w_up,
            normed,
            hc_count=self.hc_count,
            hidden_size=self.hidden_size,
            suh_pre=suh_pre,
        )
        if not self.use_combine:
            return mixed_res
        inj = 2.0 * mx.sigmoid(self.block_inject_weight(normed) * inv_hc)
        if suh_pre is not None:
            mixed, mixed_h = mixed_res
            return mixed, mixed_h, inj
        return mixed_res, inj

    def __call__(self, hyper_input: mx.array, *, suh_pre: mx.array | None = None):
        normed = self.hc_norm(hyper_input)
        return self.from_normed(normed, suh_pre=suh_pre)


# ---------------------------------------------------------------------------
# Dense MLP (Shared Expert) & Sparse MoE
# ---------------------------------------------------------------------------

class Qwen4MLP(nn.Module):
    """Unclamped SwiGLU MLP (shared expert) using fused Split-K EXL3 or MLX QuantizedLinear."""

    def __init__(self, hidden_size: int, intermediate_size: int):
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)
        self.gate_up_proj: nn.Module | None = None

    def __call__(self, x: mx.array) -> mx.array:
        if self.gate_up_proj is not None:
            return self.down_proj(_fused_swiglu_split(self.gate_up_proj(x)))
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
            rows = 1
            for d in x.shape[:-1]:
                rows *= d
            if rows <= self.gate_proj.gemv_threshold:
                orig_lead = x.shape[:-1]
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
                    swiglu_limit=0.0,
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
        return self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))


@mx.compile
def _moe_combine_shared_compiled(
    y: mx.array,
    weights: mx.array,
    shared: mx.array,
    shared_gate: mx.array,
) -> mx.array:
    return mx.sum(y * weights[..., None], axis=-2) + mx.sigmoid(shared_gate) * shared


class Qwen4SparseMoeBlock(nn.Module):
    """256-expert top-8 EXL3 MoE + sigmoid-gated shared expert."""

    def __init__(self, args: Qwen4MoeModelArgs):
        super().__init__()
        self.num_experts = args.num_experts
        self.top_k = args.num_experts_per_tok
        self.norm_topk_prob = args.norm_topk_prob

        self.gate = nn.Linear(args.hidden_size, args.num_experts, bias=False)
        self.switch_mlp = _Qwen4SwitchMLP(args.hidden_size, args.moe_intermediate_size, args.num_experts)
        self.shared_expert = Qwen4MLP(args.hidden_size, args.shared_expert_intermediate_size)
        self.shared_expert_gate = nn.Linear(args.hidden_size, 1, bias=False)

    def _route(self, x: mx.array) -> tuple[mx.array, mx.array]:
        logits = self.gate(x)
        if self.num_experts == 256 and self.top_k <= 16:
            return qwen4_moe_router_topk_metal(logits, self.top_k, self.norm_topk_prob)
        return _route_topk_compiled(logits, self.top_k, self.norm_topk_prob)

    def __call__(self, x: mx.array) -> mx.array:
        fast = self.__dict__.get("_fast_moe")
        if fast is not None:
            orig_lead = x.shape[:-1]
            rows = 1
            for d in orig_lead:
                rows *= d
            if rows <= 8:
                (
                    gate_fn,
                    top_k,
                    norm_topk,
                    sh_gu_sgate,
                    sh_down,
                    suh_g,
                    suh_u,
                    tg_u32,
                    svh_g,
                    tu_u32,
                    svh_u,
                    suh_d,
                    td_u32,
                    svh_d,
                    down_bias,
                    spec_gu,
                    cb_gu,
                    nb_gu,
                    kt_gu,
                    spec_d,
                    cb_d,
                    nb_d,
                    kt_d,
                    out_dim,
                ) = fast
                if rows <= 7:
                    sh_q6 = self.__dict__.get("_fast_sh_q6")
                    if sh_q6 is not None:
                        gu_w, gu_s, gu_b, dn_w, dn_s, dn_b, rw = sh_q6
                        if rw is not None and x.dtype == mx.float16:
                            sh_act, s_sig, r_logits = qwen4_shared_gu_and_router_q6_metal(
                                x, gu_w, gu_s, gu_b, rw
                            )
                        else:
                            sh_act, s_sig = qwen4_shared_gu_swiglu_q6_metal(x, gu_w, gu_s, gu_b)
                            r_logits = gate_fn(x)
                        shared = None
                        s_gate = None
                        shared_q6_arg = (sh_act, s_sig, dn_w, dn_s, dn_b)
                    else:
                        gug = sh_gu_sgate(x)
                        sh_act, s_gate = _fused_swiglu_split_with_sgate(gug)
                        shared = sh_down(sh_act)
                        shared_q6_arg = None
                        r_logits = gate_fn(x)
                    inds, _scores, u_exp, u_slots, u_w = qwen4_moe_router_topk_dedup_metal(
                        r_logits, top_k, norm_topk
                    )
                    act_h = exl3_moe_gate_up_dedup_from_x(
                        x,
                        suh_g,
                        suh_u,
                        tg_u32,
                        svh_g,
                        tu_u32,
                        svh_u,
                        suh_d,
                        inds,
                        u_exp,
                        u_slots,
                        codebook=cb_gu,
                        swiglu_limit=0.0,
                        spec=spec_gu,
                        n_blocks=nb_gu,
                        k_tiles=kt_gu,
                    )
                    out = exl3_moe_down_dedup_weighted_sum(
                        act_h,
                        td_u32,
                        svh_d,
                        u_exp,
                        u_slots,
                        u_w,
                        rows,
                        top_k,
                        codebook=cb_d,
                        shared=shared,
                        shared_gate=s_gate,
                        shared_q6=shared_q6_arg,
                        bias=down_bias,
                        spec=spec_d,
                        n_blocks=nb_d,
                        k_tiles=kt_d,
                        out_features=out_dim,
                    )
                    return out.reshape(*orig_lead, out_dim)
                gug = sh_gu_sgate(x)
                sh_act, s_gate = _fused_swiglu_split_with_sgate(gug)
                shared = sh_down(sh_act)
                inds, scores = qwen4_moe_router_topk_metal(gate_fn(x), top_k, norm_topk)
                act_h = exl3_moe_gate_up_swiglu_from_x(
                    x,
                    suh_g,
                    suh_u,
                    tg_u32,
                    svh_g,
                    tu_u32,
                    svh_u,
                    suh_d,
                    inds,
                    codebook=cb_gu,
                    swiglu_limit=0.0,
                    spec=spec_gu,
                    n_blocks=nb_gu,
                    k_tiles=kt_gu,
                )
                out = exl3_moe_down_weighted_sum(
                    act_h,
                    td_u32,
                    svh_d,
                    inds,
                    scores,
                    codebook=cb_d,
                    shared=shared,
                    shared_gate=s_gate,
                    bias=down_bias,
                    out_dtype=x.dtype,
                    spec=spec_d,
                    n_blocks=nb_d,
                    k_tiles=kt_d,
                )
                return out.reshape(*orig_lead, out_dim)

        inds, scores = self._route(x)
        if hasattr(self, "_sh_gu_sgate") and self._sh_gu_sgate is not None:
            gug = self._sh_gu_sgate(x)
            shared = self.shared_expert.down_proj(_fused_swiglu_split(gug[..., :-1]))
            s_gate = gug[..., -1:]
        else:
            shared = self.shared_expert(x)
            s_gate = self.shared_expert_gate(x)

        gate_proj = self.switch_mlp.gate_proj
        up_proj = self.switch_mlp.up_proj
        down_proj = self.switch_mlp.down_proj

        if (
            isinstance(gate_proj, EXL3SwitchLinear)
            and isinstance(up_proj, EXL3SwitchLinear)
            and isinstance(down_proj, EXL3SwitchLinear)
            and gate_proj.block_major
            and up_proj.block_major
            and down_proj.block_major
            and gate_proj.bitrate == up_proj.bitrate
            and gate_proj.codebook == up_proj.codebook
        ):
            orig_lead = x.shape[:-1]
            rows = 1
            for d in orig_lead:
                rows *= d
            down_bias = down_proj["bias"] if "bias" in down_proj else None
            if rows >= 256:
                y = exl3_moe_prefill_gather_mm(
                    x,
                    gate_proj["trellis"],
                    gate_proj["suh"],
                    gate_proj["svh"],
                    up_proj["trellis"],
                    up_proj["suh"],
                    up_proj["svh"],
                    down_proj["trellis"],
                    down_proj["suh"],
                    down_proj["svh"],
                    inds,
                    codebook_gu=gate_proj.codebook,
                    codebook_d=down_proj.codebook,
                    swiglu_limit=0.0,
                    down_bias=down_bias,
                    expert_chunk=16,
                ).reshape(*orig_lead, self.top_k, down_proj.output_dims)
            elif rows <= 8 and gate_proj["trellis"].shape[2] == 128:
                # Zero-overhead inline-Hadamard gate+up + fused down_weighted_sum+shared!
                act_h = exl3_moe_gate_up_swiglu_from_x(
                    x,
                    gate_proj["suh"],
                    up_proj["suh"],
                    gate_proj["trellis"],
                    gate_proj["svh"],
                    up_proj["trellis"],
                    up_proj["svh"],
                    down_proj["suh"],
                    inds,
                    codebook=gate_proj.codebook,
                    swiglu_limit=0.0,
                )
                out = exl3_moe_down_weighted_sum(
                    act_h,
                    down_proj["trellis"],
                    down_proj["svh"],
                    inds,
                    scores,
                    codebook=down_proj.codebook,
                    shared=shared,
                    shared_gate=s_gate,
                    bias=down_bias,
                    out_dtype=x.dtype,
                )
                return out.reshape(*orig_lead, down_proj.output_dims)
            else:
                # For small-N experts (e.g. Qwen4 N=512), Split-K direct MoE beats dedup by ~1.8x
                n_blocks = gate_proj["trellis"].shape[1]
                use_dedup = (n_blocks >= 8) and (rows * self.top_k <= 32) and (3 <= rows <= 4)
                plan = moe_build_dedup_plan(inds, max_m=rows) if use_dedup else None
                xh_g, xh_u = hadamard_128_dual_broadcast_indexed(
                    x, gate_proj["suh"], up_proj["suh"], inds
                )
                act_h = exl3_moe_gate_up_swiglu_prehad(
                    xh_g,
                    xh_u,
                    gate_proj["trellis"],
                    gate_proj["svh"],
                    up_proj["trellis"],
                    up_proj["svh"],
                    down_proj["suh"],
                    inds,
                    codebook=gate_proj.codebook,
                    swiglu_limit=0.0,
                    dedup_plan=plan,
                )
                if plan is None and rows <= 8:
                    out = exl3_moe_down_weighted_sum(
                        act_h,
                        down_proj["trellis"],
                        down_proj["svh"],
                        inds,
                        scores,
                        codebook=down_proj.codebook,
                        shared=shared,
                        shared_gate=s_gate,
                        bias=down_bias,
                        out_dtype=x.dtype,
                    )
                    return out.reshape(*orig_lead, down_proj.output_dims)
                y = exl3_moe_gemv_post_had(
                    act_h,
                    down_proj["trellis"],
                    down_proj["svh"],
                    inds,
                    codebook=down_proj.codebook,
                    bias=down_bias,
                    out_dtype=x.dtype,
                    block_major=True,
                    dedup_plan=plan,
                ).reshape(*orig_lead, self.top_k, down_proj.output_dims)
        else:
            x_exp = mx.expand_dims(x, (-2, -3))
            g = gate_proj(x_exp, inds)
            u = up_proj(x_exp, inds)
            y = down_proj(nn.silu(g) * u, inds).squeeze(-2)

        return _moe_combine_shared_compiled(y, scores, shared, s_gate)


class _Qwen4SwitchMLP(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int, num_experts: int):
        super().__init__()
        self.gate_proj = SwitchLinear(hidden_size, intermediate_size, num_experts, bias=False)
        self.up_proj = SwitchLinear(hidden_size, intermediate_size, num_experts, bias=False)
        self.down_proj = SwitchLinear(intermediate_size, hidden_size, num_experts, bias=False)


# ---------------------------------------------------------------------------
# Gated DeltaNet (GDN) Linear Attention (30/40 layers)
# ---------------------------------------------------------------------------

class Qwen4GatedDeltaNet(nn.Module):
    """Qwen4 Gated DeltaNet with single-pass register-resident Metal mega-kernel."""

    def __init__(self, args: Qwen4MoeModelArgs, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.hidden_size = args.hidden_size
        self.num_k_heads = args.linear_num_key_heads
        self.num_v_heads = args.linear_num_value_heads
        self.head_k_dim = args.linear_key_head_dim
        self.head_v_dim = args.linear_value_head_dim
        self.key_dim = self.num_k_heads * self.head_k_dim
        self.value_dim = self.num_v_heads * self.head_v_dim
        self.conv_dim = 2 * self.key_dim + self.value_dim
        self.conv_kernel_size = args.linear_conv_kernel_dim
        self.output_gate_type = args.output_gate_type
        self.rms_norm_eps = args.rms_norm_eps

        self.in_proj_qkv = nn.Linear(self.hidden_size, self.conv_dim, bias=False)
        self.in_proj_z = nn.Linear(self.hidden_size, self.value_dim, bias=False)
        self.in_proj_a = nn.Linear(self.hidden_size, self.num_v_heads, bias=False)
        self.in_proj_b = nn.Linear(self.hidden_size, self.num_v_heads, bias=False)
        self.in_proj_qkvz: nn.Module | None = None
        self.in_proj_ab: nn.Module | None = None
        self.in_proj_qkvzab: nn.Module | None = None

        # Stored squeezed as (conv_dim, conv_kernel_size) after sanitize()
        self.conv1d_weight = mx.zeros((self.conv_dim, self.conv_kernel_size), dtype=mx.float16)
        self.A_log = mx.zeros((self.num_v_heads,), dtype=mx.float32)
        self.dt_bias = mx.ones((self.num_v_heads,), dtype=mx.float32)
        self.norm_weight = mx.ones((self.head_v_dim,), dtype=mx.float32)
        self.out_proj = nn.Linear(self.value_dim, self.hidden_size, bias=False)

    def _replay_state(
        self,
        prev_conv: mx.array | None,
        prev_state: mx.array | None,
        qkvzab_keep: mx.array,
    ) -> tuple[mx.array, mx.array]:
        """Replay `keep_steps` accepted tokens on speculative rejection (exact FP32, lazy)."""
        _out, new_conv, new_state = qwen4_gdn_mega_fused_metal(
            qkvzab_keep,
            prev_conv,
            self.conv1d_weight,
            None,
            None,
            self.dt_bias,
            self.A_log,
            None,
            self.norm_weight,
            prev_state,
            num_k_heads=self.num_k_heads,
            num_v_heads=self.num_v_heads,
            head_dim=self.head_v_dim,
            conv_kernel_size=self.conv_kernel_size,
            output_gate_type=self.output_gate_type,
            rms_norm_eps=self.rms_norm_eps,
            suh_o=None,
            save_step_states=False,
            packed_qkvzab=True,
        )
        return new_conv, new_state

    def __call__(
        self,
        x: mx.array,
        cache: Qwen4LinearLayerCache | None = None,
        *,
        xh_qkv: mx.array | None = None,
    ) -> mx.array:
        b, s, _ = x.shape

        conv_state = cache[0] if cache is not None else None
        s_state = cache[1] if cache is not None else None
        is_spec_verify = bool(cache is not None and cache._spec_verifying and s > 1)

        if self.in_proj_qkvzab is not None:
            qkvzab = self.in_proj_qkvzab(x)
            core_out, new_conv, new_state = qwen4_gdn_mega_fused_metal(
                qkvzab,
                conv_state,
                self.conv1d_weight,
                None,
                None,
                self.dt_bias,
                self.A_log,
                None,
                self.norm_weight,
                s_state,
                num_k_heads=self.num_k_heads,
                num_v_heads=self.num_v_heads,
                head_dim=self.head_v_dim,
                conv_kernel_size=self.conv_kernel_size,
                output_gate_type=self.output_gate_type,
                rms_norm_eps=self.rms_norm_eps,
                suh_o=None,
                save_step_states=False,
                packed_qkvzab=True,
            )
            if is_spec_verify:
                assert cache is not None
                cache._spec_replay = (self, conv_state, s_state, qkvzab)
            if cache is not None:
                cache[0] = new_conv
                cache[1] = new_state
                cache.offset += s
            return self.out_proj(core_out)

        if self.in_proj_qkvz is not None:
            qkvz = self.in_proj_qkvz(x)
            mixed_qkv = qkvz[..., : self.conv_dim]
            z = qkvz[..., self.conv_dim :]
        else:
            if (
                xh_qkv is not None
                and isinstance(self.in_proj_qkv, EXL3Linear)
                and self.in_proj_qkv.block_major
                and (b * s) <= self.in_proj_qkv.gemv_threshold
            ):
                mixed_qkv = exl3_gemv_post_had(
                    xh_qkv,
                    self.in_proj_qkv["trellis"],
                    self.in_proj_qkv["svh"],
                    codebook=self.in_proj_qkv.codebook,
                    bias=self.in_proj_qkv["bias"] if "bias" in self.in_proj_qkv else None,
                    out_dtype=x.dtype,
                    block_major=True,
                ).reshape(b, s, self.in_proj_qkv.out_features)
            else:
                mixed_qkv = self.in_proj_qkv(x)
            z = self.in_proj_z(x)

        if self.in_proj_ab is not None:
            ab = self.in_proj_ab(x)
            a_raw = ab[..., : self.num_v_heads]
            b_raw = ab[..., self.num_v_heads :]
        else:
            a_raw = self.in_proj_a(x)
            b_raw = self.in_proj_b(x)

        save_steps = is_spec_verify

        can_prehad_out = (
            isinstance(self.out_proj, EXL3Linear)
            and self.out_proj.block_major
            and self.head_v_dim == 128
            and (b * s) <= self.out_proj.gemv_threshold
        )
        suh_o = self.out_proj["suh"] if can_prehad_out else None

        res = qwen4_gdn_mega_fused_metal(
            mixed_qkv,
            conv_state,
            self.conv1d_weight,
            a_raw,
            b_raw,
            self.dt_bias,
            self.A_log,
            z,
            self.norm_weight,
            s_state,
            num_k_heads=self.num_k_heads,
            num_v_heads=self.num_v_heads,
            head_dim=self.head_v_dim,
            conv_kernel_size=self.conv_kernel_size,
            output_gate_type=self.output_gate_type,
            rms_norm_eps=self.rms_norm_eps,
            suh_o=suh_o,
            save_step_states=save_steps,
        )
        if save_steps:
            core_out, new_conv, new_state, conv_steps, state_steps = res
            assert cache is not None
            cache._spec_conv_steps = conv_steps
            cache._spec_state_steps = state_steps
        else:
            core_out, new_conv, new_state = res

        if cache is not None:
            cache[0] = new_conv
            cache[1] = new_state
            cache.offset += s

        if can_prehad_out:
            assert isinstance(self.out_proj, EXL3Linear)
            return exl3_gemv_post_had(
                core_out,
                self.out_proj["trellis"],
                self.out_proj["svh"],
                codebook=self.out_proj.codebook,
                bias=self.out_proj["bias"] if "bias" in self.out_proj else None,
                out_dtype=x.dtype,
                block_major=True,
            ).reshape(b, s, self.out_proj.out_features)
        return self.out_proj(core_out)


# ---------------------------------------------------------------------------
# QSA Sparse Attention (10/40 layers + MTP layer)
# ---------------------------------------------------------------------------

def _apply_partial_rope_positions(
    x: mx.array,
    positions: mx.array,
    rotary_dim: int,
    rope_theta: float,
) -> mx.array:
    """Apply non-traditional partial RoPE at explicit integer `positions` `(L,)` to `(B, H, L, D)`."""
    half = rotary_dim // 2
    inv_freq = 1.0 / (rope_theta ** (mx.arange(0, rotary_dim, 2, dtype=mx.float32) / float(rotary_dim)))
    angles = positions.astype(mx.float32)[..., None] * inv_freq[None, :]  # (L, half)
    cos = mx.cos(angles)[None, None, :, :]
    sin = mx.sin(angles)[None, None, :, :]

    x_rot = x[..., :rotary_dim].astype(mx.float32)
    x_pass = x[..., rotary_dim:]
    x1 = x_rot[..., :half]
    x2 = x_rot[..., half:]
    r1 = x1 * cos - x2 * sin
    r2 = x2 * cos + x1 * sin
    return mx.concatenate([mx.concatenate([r1, r2], axis=-1).astype(x.dtype), x_pass], axis=-1)


class Qwen4QSAIndexer(nn.Module):
    """Compressed-block Qwen Sparse Attention (QSA) indexer."""

    def __init__(self, args: Qwen4MoeModelArgs, rotary_dim: int, rope_theta: float):
        super().__init__()
        self.n_heads = args.indexer_n_heads
        self.kv_heads = args.indexer_kv_heads
        self.head_dim = args.indexer_head_dim
        self.token_budget = args.indexer_budget
        self.compress_ratio = args.indexer_compress_ratio
        self.block_topk = self.token_budget // self.compress_ratio
        self.rotary_dim = rotary_dim
        self.rope_theta = rope_theta

        self.index_qk_proj = nn.Linear(
            args.hidden_size,
            (self.n_heads + self.kv_heads) * self.head_dim,
            bias=False,
        )
        self.q_layernorm = Qwen4RMSNorm(self.head_dim, eps=args.rms_norm_eps)
        self.k_layernorm = Qwen4RMSNorm(self.head_dim, eps=args.rms_norm_eps)

    def select_blocks(
        self,
        hidden_states: mx.array,
        cache: Qwen4QSACache | None,
        prev_offset: int,
        *,
        precomputed_qk: mx.array | None = None,
    ) -> tuple[mx.array, mx.array] | None:
        """Update compressed indexer cache; return `(selected_blocks, query_ends)` iff sparse is active."""
        b, s, _ = hidden_states.shape
        qk_flat = precomputed_qk if precomputed_qk is not None else self.index_qk_proj(hidden_states)
        qk = qk_flat.reshape(b, s, self.n_heads + self.kv_heads, self.head_dim)
        k_raw = qk[:, :, self.n_heads :, :].squeeze(2)  # (B, S, D_idx)

        if cache is not None:
            all_k = cache.update_raw_index_keys(k_raw, prev_offset)
        else:
            all_k = k_raw

        key_len = all_k.shape[1]
        max_complete_blocks = key_len // self.compress_ratio

        # Fast path: entire sequence fits inside budget -> exact dense causal SDPA!
        if max_complete_blocks <= self.block_topk:
            return None

        q_raw = qk[:, :, : self.n_heads, :]

        # Incremental block compression: only summarize newly completed blocks into pre-allocated buffer
        if cache is not None:
            first_new = cache.blk_offset if cache[3] is not None else 0
            pooled = None
            if max_complete_blocks > first_new:
                start_tok = first_new * self.compress_ratio
                end_tok = max_complete_blocks * self.compress_ratio
                new_k = all_k[:, start_tok:end_tok, :].reshape(
                    b, max_complete_blocks - first_new, self.compress_ratio, self.head_dim
                )
                pooled = mx.mean(new_k.astype(mx.float32), axis=2).astype(all_k.dtype)
                pooled = self.k_layernorm(pooled)[:, None, :, :]  # (B, 1, new_B, D_idx)
                blk_pos = mx.arange(first_new, max_complete_blocks, dtype=mx.int32) * self.compress_ratio
                pooled = _apply_partial_rope_positions(pooled, blk_pos, self.rotary_dim, self.rope_theta)
            blk_keys_buf, _ = cache.update_blk_keys(pooled, first_new, max_complete_blocks)
            assert blk_keys_buf is not None
        else:
            end_tok = max_complete_blocks * self.compress_ratio
            new_k = all_k[:, :end_tok, :].reshape(
                b, max_complete_blocks, self.compress_ratio, self.head_dim
            )
            pooled = mx.mean(new_k.astype(mx.float32), axis=2).astype(all_k.dtype)
            pooled = self.k_layernorm(pooled)[:, None, :, :]
            blk_pos = mx.arange(0, max_complete_blocks, dtype=mx.int32) * self.compress_ratio
            blk_keys_buf = _apply_partial_rope_positions(pooled, blk_pos, self.rotary_dim, self.rope_theta)

        q = self.q_layernorm(q_raw).transpose(0, 2, 1, 3)  # (B, H_idx, S, D_idx)
        q = mx.fast.rope(
            q,
            dims=self.rotary_dim,
            traditional=False,
            base=self.rope_theta,
            scale=1.0,
            offset=prev_offset,
        )

        if s == 1:
            end_pos = prev_offset + 1
            query_ends = mx.array([end_pos], dtype=mx.int32)
            complete_counts = mx.array([end_pos // self.compress_ratio], dtype=mx.int32)
        else:
            query_ends = prev_offset + mx.arange(s, dtype=mx.int32) + 1
            complete_counts = query_ends // self.compress_ratio

        # Fused Metal scoring directly from fp16/bf16 pre-allocated blk_keys_buf (zero slice/fp32 copy!)
        if self.head_dim % 32 == 0 and blk_keys_buf.dtype in (mx.float16, mx.bfloat16):
            scores = qsa_indexer_score_metal(
                q,
                blk_keys_buf,
                complete_counts,
                num_blocks=max_complete_blocks,
                scale=self.head_dim ** -0.5,
            )
        else:
            blk_slice = blk_keys_buf[:, :, :max_complete_blocks, :]
            scores = q.astype(mx.float32) @ blk_slice.astype(mx.float32).transpose(0, 1, 3, 2)
            scores = mx.sum(mx.maximum(scores, 0.0), axis=1) * (self.head_dim ** -0.5)
            blk_ids = mx.arange(max_complete_blocks, dtype=mx.int32)
            valid_mask = blk_ids[None, :] < complete_counts[:, None]
            scores = mx.where(valid_mask[None, :, :], scores, -mx.inf)

        sel = mx.argpartition(scores, kth=-self.block_topk, axis=-1)[..., -self.block_topk :].astype(
            mx.int32
        )
        sel = mx.where(sel < complete_counts[None, :, None], sel, -1)
        q_ends_b = mx.broadcast_to(query_ends[None, :], (b, s))
        return sel, q_ends_b


@mx.compile
def _qsa_gate_out(attn_out: mx.array, gate: mx.array) -> mx.array:
    b, nh, s, hd = attn_out.shape
    return attn_out.transpose(0, 2, 1, 3).reshape(b, s, nh * hd) * mx.sigmoid(gate)


@mx.compile
def _qsa_prep_qk_gate(
    qg: mx.array,
    k_in: mx.array,
    q_w: mx.array,
    k_w: mx.array,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    eps: float,
) -> tuple[mx.array, mx.array, mx.array]:
    b, s, _ = qg.shape
    qg4 = qg.reshape(b, s, num_heads, head_dim * 2)
    q, gate = mx.split(qg4, 2, axis=-1)
    gate = gate.reshape(b, s, num_heads * head_dim)
    q = mx.fast.rms_norm(q, (1.0 + q_w.astype(mx.float32)).astype(q.dtype), eps).transpose(0, 2, 1, 3)
    k = mx.fast.rms_norm(
        k_in.reshape(b, s, num_kv_heads, head_dim),
        (1.0 + k_w.astype(mx.float32)).astype(k_in.dtype),
        eps,
    ).transpose(0, 2, 1, 3)
    return q, k, gate


class Qwen4Attention(nn.Module):
    """Qwen4 QSA GQA attention (`16 Q / 2 KV / 256 D`, partial RoPE `64`, output sigmoid gate)."""

    def __init__(self, args: Qwen4MoeModelArgs, layer_idx: int, *, rope_theta: float | None = None):
        super().__init__()
        self.layer_idx = layer_idx
        self.num_heads = args.num_attention_heads
        self.num_kv_heads = args.num_key_value_heads
        self.head_dim = args.head_dim
        self.scale = self.head_dim ** -0.5
        self.rope_theta = rope_theta if rope_theta is not None else args.rope_theta
        self.rotary_dim = int(self.head_dim * args.partial_rotary_factor)

        self.q_proj = nn.Linear(
            args.hidden_size, self.num_heads * self.head_dim * 2, bias=args.attention_bias
        )
        self.k_proj = nn.Linear(
            args.hidden_size, self.num_kv_heads * self.head_dim, bias=args.attention_bias
        )
        self.v_proj = nn.Linear(
            args.hidden_size, self.num_kv_heads * self.head_dim, bias=args.attention_bias
        )
        self.qkv_proj: nn.Module | None = None
        self._qkv_has_indexer: bool = False
        self.o_proj = nn.Linear(
            self.num_heads * self.head_dim, args.hidden_size, bias=args.attention_bias
        )
        self.q_norm = Qwen4RMSNorm(self.head_dim, eps=args.rms_norm_eps)
        self.k_norm = Qwen4RMSNorm(self.head_dim, eps=args.rms_norm_eps)
        self.indexer = Qwen4QSAIndexer(args, self.rotary_dim, self.rope_theta)

    def __call__(
        self,
        x: mx.array,
        cache: Qwen4QSACache | None = None,
        *,
        xh_q: mx.array | None = None,
    ) -> mx.array:
        b, s, _ = x.shape
        prev_offset = cache.offset if cache is not None else 0
        precomputed_idx_qk: mx.array | None = None

        if self.qkv_proj is not None:
            qkv = self.qkv_proj(x)
            q_end = self.num_heads * self.head_dim * 2
            k_end = q_end + self.num_kv_heads * self.head_dim
            v_end = k_end + self.num_kv_heads * self.head_dim
            if self._qkv_has_indexer:
                precomputed_idx_qk = qkv[..., v_end:]
            if (
                b == 1
                and self.num_heads == 16
                and self.num_kv_heads == 2
                and self.head_dim == 256
                and self.rotary_dim == 64
            ):
                q, k, v, gate = qwen4_qsa_prep_rope_metal(
                    qkv,
                    self.q_norm.weight,
                    self.k_norm.weight,
                    offset=prev_offset,
                    head_dim=self.head_dim,
                    rotary_dim=self.rotary_dim,
                    rope_theta=self.rope_theta,
                    eps=self.q_norm.eps,
                )
            else:
                qg = qkv[..., :q_end]
                k_raw_in = qkv[..., q_end:k_end]
                v = qkv[..., k_end:v_end].reshape(b, s, self.num_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
                q, k, gate = _qsa_prep_qk_gate(
                    qg,
                    k_raw_in,
                    self.q_norm.weight,
                    self.k_norm.weight,
                    self.num_heads,
                    self.num_kv_heads,
                    self.head_dim,
                    self.q_norm.eps,
                )
                q = mx.fast.rope(
                    q,
                    dims=self.rotary_dim,
                    traditional=False,
                    base=self.rope_theta,
                    scale=1.0,
                    offset=prev_offset,
                )
                k = mx.fast.rope(
                    k,
                    dims=self.rotary_dim,
                    traditional=False,
                    base=self.rope_theta,
                    scale=1.0,
                    offset=prev_offset,
                )
        else:
            if (
                xh_q is not None
                and isinstance(self.q_proj, EXL3Linear)
                and self.q_proj.block_major
                and (b * s) <= self.q_proj.gemv_threshold
            ):
                qg = exl3_gemv_post_had(
                    xh_q,
                    self.q_proj["trellis"],
                    self.q_proj["svh"],
                    codebook=self.q_proj.codebook,
                    bias=self.q_proj["bias"] if "bias" in self.q_proj else None,
                    out_dtype=x.dtype,
                    block_major=True,
                ).reshape(b, s, self.q_proj.out_features)
            else:
                qg = self.q_proj(x)
            k_raw_in = self.k_proj(x)
            v = self.v_proj(x).reshape(b, s, self.num_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
            q, k, gate = _qsa_prep_qk_gate(
                qg,
                k_raw_in,
                self.q_norm.weight,
                self.k_norm.weight,
                self.num_heads,
                self.num_kv_heads,
                self.head_dim,
                self.q_norm.eps,
            )
            q = mx.fast.rope(
                q,
                dims=self.rotary_dim,
                traditional=False,
                base=self.rope_theta,
                scale=1.0,
                offset=prev_offset,
            )
            k = mx.fast.rope(
                k,
                dims=self.rotary_dim,
                traditional=False,
                base=self.rope_theta,
                scale=1.0,
                offset=prev_offset,
            )

        if cache is not None:
            k, v = cache.update_kv(k, v)

        selection = self.indexer.select_blocks(x, cache, prev_offset, precomputed_qk=precomputed_idx_qk)
        if selection is None:
            mask = "causal" if s > 1 else None
            attn_out = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale, mask=mask)
        else:
            sel_blocks, query_ends = selection
            if cache is not None and cache[0] is not None and cache[1] is not None:
                attn_out = qsa_sparse_attention_metal(
                    q,
                    cache[0],
                    cache[1],
                    sel_blocks,
                    query_ends,
                    scale=self.scale,
                    block_size=self.indexer.compress_ratio,
                    kv_len=cache.offset,
                )
            else:
                attn_out = qsa_sparse_attention_metal(
                    q,
                    k,
                    v,
                    sel_blocks,
                    query_ends,
                    scale=self.scale,
                    block_size=self.indexer.compress_ratio,
                )

        attn_out = _qsa_gate_out(attn_out, gate)
        return self.o_proj(attn_out)


# ---------------------------------------------------------------------------
# Per-Layer Embedding (PLE / Engram) on layer_idx = ple_layer_ids - 1
# ---------------------------------------------------------------------------

class Qwen4NGramEmbedding(nn.Module):
    """Hashed n-gram embedding table (CPU int64 hash + zero-copy BF16 mmap lookup)."""

    def __init__(self, args: Qwen4MoeModelArgs, layer_idx: int, ple_layer_index: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.ngram_size = args.ngram_size
        self.context_len = self.ngram_size - 1
        self.heads_per_ngram = args.heads_per_ngram
        self.ngram_heads = self.context_len * self.heads_per_ngram
        self.head_dim = args.ple_embed_dim // self.ngram_heads
        self.eos_token_id = args.eos_token_id
        self.split_ngram_parts = args.split_ngram_parts

        head_vocab_sizes = []
        head_offsets = []
        total_vocab_size = 0
        for head_idx in range(self.ngram_heads):
            global_head_idx = ple_layer_index * self.ngram_heads + head_idx
            size = _find_nth_prime_after(args.ngram_vocab_size_base - 1, global_head_idx + 1)
            head_vocab_sizes.append(size)
            head_offsets.append(total_vocab_size)
            total_vocab_size += size

        self._multipliers = _build_layer_multipliers_np(
            args.vocab_size, self.ngram_size, ple_layer_index, args.seed
        )
        self._head_vocab_sizes = np.array(head_vocab_sizes, dtype=np.int64)
        self._head_offsets = np.array(head_offsets, dtype=np.int64)
        # Registered as model attributes so checkpoint tensors load verbatim via load_weights()
        self.layer_multipliers = mx.array(self._multipliers, dtype=mx.int64)
        self.ngram_heads_vocab_sizes = mx.array(self._head_vocab_sizes, dtype=mx.int64)
        self.ngram_heads_offsets = mx.array(self._head_offsets, dtype=mx.int64)
        divisor = args.make_ngram_vocab_size_divisible_by
        self.padded_vocab_size = math.ceil(total_vocab_size / divisor) * divisor

        # Attached during load_exl3_model() via attach_ple_mmap(); avoids 41 GB GPU RAM!
        self._mmap_table: (
            BF16MMapNGramEmbedding | GGUFIQ4NLMMapNGramEmbedding | EXL3TrellisMMapNGramEmbedding | None
        ) = None

    def sync_tables_from_weights(self) -> None:
        """Refresh CPU int64 hash tables from checkpoint-loaded `layer_multipliers`/offsets/sizes."""
        mx.eval(self.layer_multipliers, self.ngram_heads_vocab_sizes, self.ngram_heads_offsets)
        self._multipliers = np.asarray(self.layer_multipliers, dtype=np.int64)
        self._head_vocab_sizes = np.asarray(self.ngram_heads_vocab_sizes, dtype=np.int64)
        self._head_offsets = np.asarray(self.ngram_heads_offsets, dtype=np.int64)

    def attach_mmap(
        self,
        table: BF16MMapNGramEmbedding | GGUFIQ4NLMMapNGramEmbedding | EXL3TrellisMMapNGramEmbedding,
    ) -> None:
        if isinstance(table, EXL3TrellisMMapNGramEmbedding):
            # ExLlamaV3 quantized ngram tables store their own authoritative hash metadata
            if table.layer_multipliers is not None:
                self.layer_multipliers = mx.array(table.layer_multipliers, dtype=mx.int64)
            if table.head_vocab_sizes is not None:
                self.ngram_heads_vocab_sizes = mx.array(table.head_vocab_sizes, dtype=mx.int64)
            if table.head_offsets is not None:
                self.ngram_heads_offsets = mx.array(table.head_offsets, dtype=mx.int64)
        self.sync_tables_from_weights()
        self._mmap_table = table

    def _shift_right_ignore_eos_np(self, token_ids: np.ndarray, shift: int) -> np.ndarray:
        if shift == 0:
            return token_ids
        b, seq_len = token_ids.shape
        positions = np.arange(seq_len, dtype=np.int64)
        eos_pos = np.where(token_ids == self.eos_token_id, positions[None, :], -1)
        prev_eos_inc = np.maximum.accumulate(eos_pos, axis=1)
        prev_eos = np.concatenate([np.full((b, 1), -1, dtype=np.int64), prev_eos_inc[:, :-1]], axis=1)
        seg_start = prev_eos + 1
        pos_in_seg = positions[None, :] - seg_start
        src_pos = positions - shift
        gather_pos = np.broadcast_to(np.maximum(src_pos, 0)[None, :], (b, seq_len))
        shifted = np.take_along_axis(token_ids, gather_pos, axis=1)
        valid = (pos_in_seg >= shift) & (src_pos[None, :] >= 0)
        return np.where(valid, shifted, self.eos_token_id)

    def __call__(
        self,
        input_ids_np: np.ndarray,
        cache: Qwen4LinearLayerCache | None,
        *,
        out_dtype: mx.Dtype = mx.float16,
    ) -> mx.array:
        b, s = input_ids_np.shape
        if cache is not None and cache.ple_tok_hist is not None:
            prev_ctx = cache.ple_tok_hist
        else:
            prev_ctx = np.full((b, self.context_len), self.eos_token_id, dtype=np.int64)

        token_history = np.concatenate([prev_ctx, input_ids_np], axis=1)  # (B, context_len + S)
        if cache is not None:
            if cache._spec_verifying and s > 1:
                cache._spec_ple_tok_window = token_history
            cache.ple_tok_hist = token_history[:, -self.context_len :].copy()

        shifted = [self._shift_right_ignore_eos_np(token_history, sh) for sh in range(self.ngram_size)]
        blocks = []
        for ngram in range(2, self.ngram_size + 1):
            start = (ngram - 2) * self.heads_per_ngram
            end = start + self.heads_per_ngram
            mixed = shifted[0] * self._multipliers[0]
            for pos in range(1, ngram):
                mixed = np.bitwise_xor(mixed, shifted[pos] * self._multipliers[pos])
            sizes = self._head_vocab_sizes[start:end]
            offsets = self._head_offsets[start:end]
            # Python/NumPy `%` matches PyTorch `torch.remainder` (always in [0, size-1])
            nids = np.remainder(mixed[:, -s:, None], sizes[None, None, :]) + offsets[None, None, :]
            blocks.append(nids)

        ngram_ids = np.concatenate(blocks, axis=-1)  # (B, S, ngram_heads)
        if self._mmap_table is not None:
            emb = self._mmap_table.lookup_np(ngram_ids, out_dtype=out_dtype)
            return emb.reshape(b, s, self.ngram_heads * self.head_dim)
        # Fallback for synthetic unit tests with no mmap table attached
        return mx.zeros((b, s, self.ngram_heads * self.head_dim), dtype=out_dtype)


class Qwen4PLELayer(nn.Module):
    """Per-Layer Embedding (PLE / Engram) lexical feature injection block."""

    def __init__(self, args: Qwen4MoeModelArgs, layer_idx: int, ple_layer_index: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.hidden_size = args.hidden_size
        self.hc_count = args.hc_count
        self.hc_hidden_size = self.hidden_size * self.hc_count
        self.conv_kernel_size = args.ple_conv_kernel_size
        self.conv_dilation = args.ngram_size
        self.short_conv_state_len = (self.conv_kernel_size - 1) * self.conv_dilation

        self.ple_embedding = Qwen4NGramEmbedding(args, layer_idx, ple_layer_index)
        self.key_proj = nn.Linear(args.ple_embed_dim, self.hc_hidden_size, bias=False)
        self.value_proj = nn.Linear(args.ple_embed_dim, self.hidden_size, bias=False)
        self.norm_key = Qwen4RMSNorm(
            self.hc_hidden_size, group_size=self.hidden_size, eps=args.rms_norm_eps
        )
        self.norm_query = Qwen4RMSNorm(
            self.hc_hidden_size, group_size=self.hidden_size, eps=args.rms_norm_eps
        )
        self.norm_conv = Qwen4RMSNorm(
            self.hc_hidden_size, group_size=self.hidden_size, eps=args.rms_norm_eps
        )
        # Squeezed to (hc_hidden_size, conv_kernel_size) in sanitize()
        self.conv1d_weight = mx.zeros((self.hc_hidden_size, self.conv_kernel_size), dtype=mx.float16)

    def _short_conv(
        self,
        x: mx.array,
        cache: Qwen4LinearLayerCache | None,
    ) -> mx.array:
        b, s, c = x.shape
        state_len = self.short_conv_state_len
        if cache is not None and cache[2] is not None:
            prev = cache[2]
        else:
            prev = mx.zeros((b, state_len, c), dtype=x.dtype)

        x_ext = mx.concatenate([prev, x], axis=1)  # (B, state_len + S, C)
        if cache is not None:
            if cache._spec_verifying and s > 1:
                cache._spec_ple_conv_window = x_ext
            cache[2] = x_ext[:, -state_len:, :]

        # Dilated depthwise causal conv1d: taps at t - (k-1-j)*d for j in 0..k-1
        # Weight order matches PyTorch conv1d: w[:, 0] is oldest tap (offset 0), w[:, k-1] is newest tap
        d = self.conv_dilation
        k = self.conv_kernel_size
        w = self.conv1d_weight.astype(mx.float32)  # (C, k)
        acc = x_ext[:, state_len : state_len + s, :].astype(mx.float32) * w[:, k - 1][None, None, :]
        for j in range(k - 1):
            tap_start = j * d
            acc = acc + x_ext[:, tap_start : tap_start + s, :].astype(mx.float32) * w[:, j][None, None, :]
        return nn.silu(acc).astype(x.dtype)

    def __call__(
        self,
        hidden_states: mx.array,
        input_ids_np: np.ndarray,
        cache: Qwen4LinearLayerCache | None,
    ) -> mx.array:
        b, s, _ = hidden_states.shape
        embeddings = self.ple_embedding(input_ids_np, cache, out_dtype=hidden_states.dtype)

        key_normed = self.norm_key(self.key_proj(embeddings)).reshape(
            b, s, self.hc_count, self.hidden_size
        )
        value = self.value_proj(embeddings)  # (B, S, D)
        query_normed = self.norm_query(hidden_states).reshape(
            b, s, self.hc_count, self.hidden_size
        )

        # Signed sqrt gate in FP32 (compiled single Metal dispatch)
        gated_val = _ple_signed_sqrt_gate(key_normed, query_normed, value)
        gated_flat = gated_val.reshape(b, s, self.hc_hidden_size)
        gated_normed = self.norm_conv(gated_flat)
        return gated_flat + self._short_conv(gated_normed, cache)


# ---------------------------------------------------------------------------
# Decoder Layer, Text Backbone, Native MTP Layer, and Top-Level Model
# ---------------------------------------------------------------------------

class Qwen4DecoderLayer(nn.Module):
    """Single Qwen4-35B-A3B decoder block (optional PLE + GDN or QSA + MoE)."""

    def __init__(
        self,
        args: Qwen4MoeModelArgs,
        layer_idx: int,
        *,
        force_full_attn: bool = False,
        rope_theta: float | None = None,
        allow_ple: bool = True,
    ):
        super().__init__()
        self.layer_idx = layer_idx
        self.layer_type = "full_attention" if force_full_attn else args.layer_types[layer_idx]
        if self.layer_type == "linear_attention":
            self.linear_attn = Qwen4GatedDeltaNet(args, layer_idx)
        else:
            self.self_attn = Qwen4Attention(args, layer_idx, rope_theta=rope_theta)
        self.mlp = Qwen4SparseMoeBlock(args)

        if allow_ple and (layer_idx + 1) in args.ple_layer_ids:
            ple_idx = args.ple_layer_ids.index(layer_idx + 1)
            self.ple = Qwen4PLELayer(args, layer_idx, ple_idx)
        else:
            self.ple = None

        self.attn_hyper_connection = Qwen4GatedResidual(args, use_combine=True)
        self.mlp_hyper_connection = Qwen4GatedResidual(args, use_combine=True)


class Qwen4LanguageModel(nn.Module):
    """Text backbone matching `model.language_model.*` checkpoint prefix."""

    def __init__(self, args: Qwen4MoeModelArgs):
        super().__init__()
        self.args = args
        self.embed_tokens = nn.Embedding(args.vocab_size, args.hidden_size)
        self.layers = [Qwen4DecoderLayer(args, i) for i in range(args.num_hidden_layers)]
        self.hyper_connection_mixer = Qwen4GatedResidual(args, use_combine=False)

    def _attn_prehad_suh(self, layer: Qwen4DecoderLayer, rows: int) -> mx.array | None:
        if layer.layer_type == "linear_attention":
            proj = layer.linear_attn.in_proj_qkv
        else:
            proj = layer.self_attn.q_proj
        if isinstance(proj, EXL3Linear) and proj.block_major and rows <= proj.gemv_threshold:
            return proj["suh"]
        return None

    def forward_streams(
        self,
        inputs: mx.array,
        cache: list[Any] | None = None,
        *,
        input_ids_np: np.ndarray | None = None,
    ) -> mx.array:
        """Run all 40 layers and return pre-mixer 4-stream hidden `(B, S, 4 * hidden_size)`."""
        b, s = inputs.shape
        rows = b * s
        # Extract token IDs on CPU once for PLE n-gram hashing (if PLE is enabled)
        if self.args.ple_layer_ids and input_ids_np is None:
            input_ids_np = np.asarray(inputs, dtype=np.int64)

        x = self.embed_tokens(inputs).astype(mx.float16)  # (B, S, D)
        streams = mx.tile(x, (1, 1, self.args.hc_count))  # (B, S, 4*D)

        if cache is None:
            cache = [None] * len(self.layers)

        hc_count = self.args.hc_count
        hidden_size = self.args.hidden_size
        eps = self.args.rms_norm_eps
        num_layers = len(self.layers)

        fast_layers = self.__dict__.get("_fast_layers")
        if fast_layers is not None and rows <= 8:
            # Zero-overhead fast decode loop (eliminates ~1,700 nn.Module.__getattr__ calls/token)
            first_ple, first_norm_w = fast_layers[0][6], fast_layers[0][7]
            if first_ple is not None:
                assert input_ids_np is not None
                streams = streams + first_ple(streams, input_ids_np, cache[0])
            normed = qwen4_grouped_rmsnorm_metal(streams, first_norm_w, group_size=hidden_size, eps=eps)
            for idx, (
                _is_linear,
                attn_hc_fn,
                attn_fn,
                mlp_norm_w,
                mlp_hc_fn,
                mlp_fn,
                _ple,
                _norm_w,
                next_ple,
                next_norm_w,
            ) in enumerate(fast_layers):
                h_in, inj_attn = attn_hc_fn(normed)
                block_out = attn_fn(h_in, cache=cache[idx])
                streams, normed = qwen4_hc_inject_and_norm_metal(
                    streams, block_out, inj_attn, mlp_norm_w,
                    hc_count=hc_count, hidden_size=hidden_size, eps=eps,
                )
                h_mlp, inj_mlp = mlp_hc_fn(normed)
                mlp_out = mlp_fn(h_mlp)
                if next_norm_w is not None:
                    if next_ple is not None:
                        inj_exp = (mlp_out[:, :, None, :] * inj_mlp[:, :, :, None]).reshape(
                            b, s, hc_count * hidden_size
                        )
                        streams = streams + inj_exp
                        assert input_ids_np is not None
                        streams = streams + next_ple(streams, input_ids_np, cache[idx + 1])
                        normed = qwen4_grouped_rmsnorm_metal(
                            streams, next_norm_w, group_size=hidden_size, eps=eps
                        )
                    else:
                        streams, normed = qwen4_hc_inject_and_norm_metal(
                            streams, mlp_out, inj_mlp, next_norm_w,
                            hc_count=hc_count, hidden_size=hidden_size, eps=eps,
                        )
                    # Pipeline GPU execution with Python graph construction: flush every layer so
                    # Metal starts executing layer 0 at ~0.05 ms instead of idling 1.6 ms until layer 39!
                    mx.async_eval(streams, normed)
                else:
                    inj_exp = (mlp_out[:, :, None, :] * inj_mlp[:, :, :, None]).reshape(
                        b, s, hc_count * hidden_size
                    )
                    streams = streams + inj_exp
            return streams

        # Prime layer 0 norm (if layer 0 had PLE, run PLE first)
        layer0 = self.layers[0]
        if layer0.ple is not None:
            assert input_ids_np is not None
            streams = streams + layer0.ple(streams, input_ids_np, cache[0])
        normed = layer0.attn_hyper_connection.hc_norm(streams)

        for idx, (layer, layer_cache) in enumerate(zip(self.layers, cache)):
            # 1. Attention sub-block
            suh_attn = self._attn_prehad_suh(layer, rows)
            if suh_attn is not None:
                h_in, xh_attn, inj_attn = layer.attn_hyper_connection.from_normed(
                    normed, suh_pre=suh_attn
                )
            else:
                h_in, inj_attn = layer.attn_hyper_connection.from_normed(normed)
                xh_attn = None

            if layer.layer_type == "linear_attention":
                block_out = layer.linear_attn(h_in, cache=layer_cache, xh_qkv=xh_attn)
            else:
                block_out = layer.self_attn(h_in, cache=layer_cache, xh_q=xh_attn)

            # Fused residual inject + MLP hyper-connection grouped RMSNorm!
            streams, normed = qwen4_hc_inject_and_norm_metal(
                streams,
                block_out,
                inj_attn,
                layer.mlp_hyper_connection.hc_norm.weight,
                hc_count=hc_count,
                hidden_size=hidden_size,
                eps=eps,
            )

            # 2. MoE sub-block
            h_mlp, inj_mlp = layer.mlp_hyper_connection.from_normed(normed)
            mlp_out = layer.mlp(h_mlp)

            if idx + 1 < num_layers:
                next_layer = self.layers[idx + 1]
                if next_layer.ple is not None:
                    # Must inject mlp_out first, then add PLE, then compute next_layer.attn hc_norm
                    inj_exp = (mlp_out[:, :, None, :] * inj_mlp[:, :, :, None]).reshape(
                        b, s, hc_count * hidden_size
                    )
                    streams = streams + inj_exp
                    assert input_ids_np is not None
                    streams = streams + next_layer.ple(streams, input_ids_np, cache[idx + 1])
                    normed = next_layer.attn_hyper_connection.hc_norm(streams)
                else:
                    # Fused MLP residual inject + next layer's attention grouped RMSNorm!
                    streams, normed = qwen4_hc_inject_and_norm_metal(
                        streams,
                        mlp_out,
                        inj_mlp,
                        next_layer.attn_hyper_connection.hc_norm.weight,
                        hc_count=hc_count,
                        hidden_size=hidden_size,
                        eps=eps,
                    )
            else:
                # Final layer: inject mlp_out into streams (kept as 4-stream for MTP!)
                inj_exp = (mlp_out[:, :, None, :] * inj_mlp[:, :, :, None]).reshape(
                    b, s, hc_count * hidden_size
                )
                streams = streams + inj_exp

        return streams

    def collapse_streams(self, streams: mx.array) -> mx.array:
        return self.hyper_connection_mixer(streams)

    def __call__(
        self,
        inputs: mx.array,
        cache: list[Any] | None = None,
    ) -> mx.array:
        streams = self.forward_streams(inputs, cache=cache)
        return self.collapse_streams(streams)


class Qwen4MTPLayer(nn.Module):
    """Native Qwen4 hyper-connection MTP head (`mtp.*` keys inside checkpoint)."""

    def __init__(self, args: Qwen4MoeModelArgs):
        super().__init__()
        self.args = args
        self.hc_count = args.hc_count
        self.hidden_size = args.hidden_size
        hc_hidden = self.hc_count * self.hidden_size

        self.pre_fc_norm_embedding = Qwen4RMSNorm(self.hidden_size, eps=args.rms_norm_eps)
        # Global RMSNorm across all hc_count * hidden_size elements (group_size=None!)
        self.pre_fc_norm_hidden = Qwen4RMSNorm(hc_hidden, group_size=None, eps=args.rms_norm_eps)
        self.fc_embedding = nn.Linear(self.hidden_size, self.hidden_size, bias=False)
        self.fc_hidden = nn.Linear(self.hidden_size, self.hidden_size, bias=False)

        self.layers = [
            Qwen4DecoderLayer(
                args,
                layer_idx=0,
                force_full_attn=True,
                rope_theta=args.mtp_rope_theta,
                allow_ple=False,
            )
        ]
        self.hyper_connection_mixer = Qwen4GatedResidual(args, use_combine=False)

    def __call__(
        self,
        hidden_streams: mx.array,
        next_embeds: mx.array,
        cache: Qwen4QSACache | None = None,
        *,
        collapse_last_only: bool = False,
        skip_collapse: bool = False,
    ) -> tuple[mx.array, mx.array | None]:
        """Run MTP layer -> `(next_4stream_hidden, collapsed_for_lm_head)`."""
        b, s, _ = hidden_streams.shape
        proj_emb = self.fc_embedding(self.pre_fc_norm_embedding(next_embeds))
        h_norm = self.pre_fc_norm_hidden(hidden_streams).reshape(
            b, s, self.hc_count, self.hidden_size
        )
        proj_h = self.fc_hidden(h_norm)
        streams = (proj_emb[:, :, None, :] + proj_h).reshape(b, s, self.hc_count * self.hidden_size)

        layer = self.layers[0]
        rows = b * s
        suh_q = (
            layer.self_attn.q_proj["suh"]
            if isinstance(layer.self_attn.q_proj, EXL3Linear)
            and layer.self_attn.q_proj.block_major
            and rows <= layer.self_attn.q_proj.gemv_threshold
            else None
        )
        normed = layer.attn_hyper_connection.hc_norm(streams)
        if suh_q is not None:
            h_attn, xh_q, inj_attn = layer.attn_hyper_connection.from_normed(normed, suh_pre=suh_q)
        else:
            h_attn, inj_attn = layer.attn_hyper_connection.from_normed(normed)
            xh_q = None

        attn_out = layer.self_attn(h_attn, cache=cache, xh_q=xh_q)
        streams, normed = qwen4_hc_inject_and_norm_metal(
            streams,
            attn_out,
            inj_attn,
            layer.mlp_hyper_connection.hc_norm.weight,
            hc_count=self.hc_count,
            hidden_size=self.hidden_size,
            eps=self.args.rms_norm_eps,
        )
        h_mlp, inj_mlp = layer.mlp_hyper_connection.from_normed(normed)
        mlp_out = layer.mlp(h_mlp)
        inj_exp = (mlp_out[:, :, None, :] * inj_mlp[:, :, :, None]).reshape(
            b, s, self.hc_count * self.hidden_size
        )
        streams = streams + inj_exp
        if skip_collapse:
            return streams, None
        mix_in = streams[:, -1:, :] if (collapse_last_only and s > 1) else streams
        collapsed = self.hyper_connection_mixer(mix_in)
        return streams, collapsed


class _Qwen4Container(nn.Module):
    def __init__(self, args: Qwen4MoeModelArgs):
        super().__init__()
        self.language_model = Qwen4LanguageModel(args)


class Qwen4MoeModel(nn.Module):
    """Top-level `mlx-lm` & `mlx-exl3` compatible Qwen4-35B-A3B model with native MTP."""

    def __init__(self, args: Qwen4MoeModelArgs):
        super().__init__()
        self.args = args
        self.model_type = args.model_type
        self.model = _Qwen4Container(args)
        if not args.tie_word_embeddings:
            self.lm_head = nn.Linear(args.hidden_size, args.vocab_size, bias=False)
        self.mtp_lm_head: nn.Module | None = None
        self.mtp: Qwen4MTPLayer | None = None

    @property
    def layers(self):
        return self.model.language_model.layers

    @property
    def has_mtp(self) -> bool:
        return self.mtp is not None

    def enable_mtp(self) -> None:
        if self.mtp is None:
            self.mtp = Qwen4MTPLayer(self.args)

    def make_cache(self) -> list[Any]:
        caches: list[Any] = []
        ple_indices = {lid - 1 for lid in self.args.ple_layer_ids}
        for i, ltype in enumerate(self.args.layer_types):
            if ltype == "linear_attention":
                caches.append(Qwen4LinearLayerCache(has_ple=(i in ple_indices)))
            else:
                caches.append(Qwen4QSACache(compress_ratio=self.args.indexer_compress_ratio))
        return caches

    def make_mtp_cache(self) -> Qwen4QSACache:
        return Qwen4QSACache(compress_ratio=self.args.indexer_compress_ratio)

    def project_logits(self, hidden_states: mx.array) -> mx.array:
        if self.args.tie_word_embeddings:
            return self.model.language_model.embed_tokens.as_linear(hidden_states)
        return self.lm_head(hidden_states)

    def forward_hidden(
        self,
        inputs: mx.array,
        cache: list[Any] | None = None,
        *,
        input_ids_np: np.ndarray | None = None,
    ) -> mx.array:
        """Return pre-mixer 4-stream hidden state `(B, S, 4 * hidden_size)` for MTP."""
        return self.model.language_model.forward_streams(
            inputs, cache=cache, input_ids_np=input_ids_np
        )

    def forward_with_hidden(
        self,
        inputs: mx.array,
        cache: list[Any] | None = None,
        *,
        input_ids_np: np.ndarray | None = None,
        last_only: bool = False,
    ) -> tuple[mx.array, mx.array]:
        """Run backbone -> `(logits, pre_mixer_4stream_hidden)`."""
        streams = self.model.language_model.forward_streams(
            inputs, cache=cache, input_ids_np=input_ids_np
        )
        if last_only and streams.shape[1] > 1:
            collapsed = self.model.language_model.collapse_streams(streams[:, -1:, :])
        else:
            collapsed = self.model.language_model.collapse_streams(streams)
        return self.project_logits(collapsed), streams

    def forward_with_hidden_greedy(
        self,
        inputs: mx.array,
        cache: list[Any] | None = None,
        *,
        input_ids_np: np.ndarray | None = None,
    ) -> tuple[mx.array, mx.array]:
        """Run backbone + greedy exact-6bit argmax -> `(argmax_ids_int32[S], pre_mixer_4stream_hidden)`."""
        streams = self.model.language_model.forward_streams(
            inputs, cache=cache, input_ids_np=input_ids_np
        )
        collapsed = self.model.language_model.collapse_streams(streams)  # (1, S, D)
        coarse_head = self.mtp_lm_head
        exact_head = self.lm_head
        if (
            coarse_head is not None
            and not self.args.tie_word_embeddings
            and isinstance(exact_head, nn.QuantizedLinear)
            and exact_head.bits == 6
            and exact_head.group_size == 64
            and exact_head.biases is not None
            and "bias" not in exact_head
            and collapsed.shape[0] == 1
            and collapsed.shape[-1] == 2048
            and collapsed.dtype == mx.float16
        ):
            x_rows = collapsed[0]  # (S, 2048)
            c_logits = coarse_head(x_rows)  # (S, V)
            tok_ids = qwen4_coarse_top_rescore_q6_batch_metal(
                c_logits, x_rows, exact_head.weight, exact_head.scales, exact_head.biases
            )
            return tok_ids, streams
        logits = self.project_logits(collapsed)
        return mx.argmax(logits[0], axis=-1).astype(mx.int32), streams

    def mtp_advance_only(
        self,
        hidden_states: mx.array,
        next_tokens: mx.array,
        mtp_cache: Qwen4QSACache | None = None,
    ) -> mx.array:
        """Advance native Qwen4 MTP cache without running mixer or lm_head -> `next_4stream_hidden`."""
        if self.mtp is None:
            raise RuntimeError("MTP layer is not enabled/loaded on this Qwen4MoeModel")
        next_embeds = self.model.language_model.embed_tokens(next_tokens).astype(mx.float16)
        next_streams, _ = self.mtp(hidden_states, next_embeds, cache=mtp_cache, skip_collapse=True)
        return next_streams

    def mtp_step(
        self,
        hidden_states: mx.array,
        next_tokens: mx.array,
        mtp_cache: Qwen4QSACache | None = None,
        *,
        last_only: bool = False,
    ) -> tuple[mx.array, mx.array]:
        """Run native Qwen4 MTP layer -> `(logits, next_4stream_hidden)`."""
        if self.mtp is None:
            raise RuntimeError("MTP layer is not enabled/loaded on this Qwen4MoeModel")
        next_embeds = self.model.language_model.embed_tokens(next_tokens).astype(mx.float16)
        next_streams, collapsed = self.mtp(
            hidden_states, next_embeds, cache=mtp_cache, collapse_last_only=last_only
        )
        assert collapsed is not None
        proj_in = collapsed[:, -1:, :] if last_only else collapsed
        if self.mtp_lm_head is not None and isinstance(self.lm_head, nn.QuantizedLinear):
            # Coarse-to-fine MTP head: 2-bit g128 scores all 248K vocab in ~0.35ms, then exact
            # 6-bit lm_head rescores ONLY the top-64 rows (~96 KB, ~0.015ms) -> exact 6-bit argmax!
            return self.mtp_lm_head(proj_in), next_streams
        if self.mtp_lm_head is not None:
            return self.mtp_lm_head(proj_in), next_streams
        return self.project_logits(proj_in), next_streams

    def mtp_step_topk64(
        self,
        hidden_states: mx.array,
        next_tokens: mx.array,
        mtp_cache: Qwen4QSACache | None = None,
    ) -> tuple[mx.array, mx.array, mx.array] | None:
        """Run MTP layer + coarse-to-fine exact-6bit top-64 rescore -> `(top_ids[64], q6_scores[64], next_streams)`.

        Returns `None` if this checkpoint does not have a 6-bit g64 `lm_head` + coarse `mtp_lm_head`,
        in which case callers fall back cleanly to `mtp_step()`.
        """
        if self.mtp is None:
            return None
        coarse_head = self.mtp_lm_head
        exact_head = self.lm_head
        if (
            coarse_head is None
            or self.args.tie_word_embeddings
            or not isinstance(exact_head, nn.QuantizedLinear)
            or exact_head.bits != 6
            or exact_head.group_size != 64
            or exact_head.biases is None
            or self.args.hidden_size != 2048
        ):
            return None
        next_embeds = self.model.language_model.embed_tokens(next_tokens).astype(mx.float16)
        next_streams, x_last = self.mtp(
            hidden_states, next_embeds, cache=mtp_cache, collapse_last_only=True
        )
        assert x_last is not None
        c_logits = coarse_head(x_last)[0, 0, :]  # (V,)
        bias_arr = exact_head["bias"] if "bias" in exact_head else None
        top_ids, q6_scores = qwen4_coarse_top64_rescore_q6_metal(
            c_logits,
            x_last,
            exact_head.weight,
            exact_head.scales,
            exact_head.biases,
            bias=bias_arr,
        )
        return top_ids, q6_scores, next_streams

    def mtp_step_greedy(
        self,
        hidden_states: mx.array,
        next_tokens: mx.array,
        mtp_cache: Qwen4QSACache | None = None,
        *,
        return_prob: bool = False,
        vocab_cap: int | None = None,
    ):
        """Run MTP layer + coarse-to-fine greedy argmax -> `(tok_scalar_int32, next_4stream_hidden[, prob_f32])`."""
        if self.mtp is None:
            raise RuntimeError("MTP layer is not enabled/loaded on this Qwen4MoeModel")
        next_embeds = self.model.language_model.embed_tokens(next_tokens).astype(mx.float16)
        next_streams, x_last = self.mtp(
            hidden_states, next_embeds, cache=mtp_cache, collapse_last_only=True
        )  # x_last is (1, 1, D)
        assert x_last is not None
        coarse_head = self.mtp_lm_head
        exact_head = self.lm_head
        if coarse_head is not None and isinstance(exact_head, nn.QuantizedLinear):
            if (
                vocab_cap is not None
                and isinstance(coarse_head, nn.QuantizedLinear)
                and 0 < vocab_cap < coarse_head.weight.shape[0]
            ):
                slices = self.__dict__.setdefault("_mtp_coarse_slices", {})
                s_tup = slices.get(vocab_cap)
                if s_tup is None:
                    cw = coarse_head.weight[:vocab_cap]
                    cs = coarse_head.scales[:vocab_cap]
                    cb = coarse_head.biases[:vocab_cap] if coarse_head.biases is not None else None
                    s_tup = (cw, cs, cb)
                    slices[vocab_cap] = s_tup
                else:
                    cw, cs, cb = s_tup
                c_logits = mx.quantized_matmul(
                    x_last[0],
                    cw,
                    scales=cs,
                    biases=cb,
                    transpose=True,
                    group_size=coarse_head.group_size,
                    bits=coarse_head.bits,
                )[0]  # (vocab_cap,)
            else:
                c_logits = coarse_head(x_last)[0, 0]  # (V,)
            if exact_head.bits == 6 and exact_head.group_size == 64 and exact_head.biases is not None:
                res = qwen4_coarse_top_rescore_q6_metal(
                    c_logits,
                    x_last,
                    exact_head.weight,
                    exact_head.scales,
                    exact_head.biases,
                    bias=exact_head.bias if "bias" in exact_head else None,
                    top_k=64,
                    return_prob=return_prob,
                )
                if return_prob:
                    tok, prob = res
                    return tok, next_streams, prob
                return res, next_streams
            top_idx = mx.argpartition(-c_logits, 64)[:64]  # (64,)
            w_sub = mx.take(exact_head.weight, top_idx, axis=0)
            s_sub = mx.take(exact_head.scales, top_idx, axis=0)
            b_sub = mx.take(exact_head.biases, top_idx, axis=0) if exact_head.biases is not None else None
            exact_scores = mx.quantized_matmul(
                x_last[0], w_sub, scales=s_sub, biases=b_sub,
                transpose=True, group_size=exact_head.group_size, bits=exact_head.bits,
            )[0]  # (64,)
            if "bias" in exact_head:
                exact_scores = exact_scores + mx.take(exact_head.bias, top_idx, axis=0)
            best_i = mx.argmax(exact_scores, axis=-1)
            tok = top_idx[best_i].astype(mx.int32)
            if return_prob:
                mx_s = mx.max(exact_scores)
                prob = (1.0 / mx.sum(mx.exp(exact_scores.astype(mx.float32) - mx_s.astype(mx.float32)))).astype(mx.float32)
                return tok, next_streams, prob
            return tok, next_streams
        logits = coarse_head(x_last) if coarse_head is not None else self.project_logits(x_last)
        row = logits[0, -1, :]
        tok = mx.argmax(row, axis=-1).astype(mx.int32)
        if return_prob:
            mx_s = mx.max(row)
            prob = (1.0 / mx.sum(mx.exp(row.astype(mx.float32) - mx_s.astype(mx.float32)))).astype(mx.float32)
            return tok, next_streams, prob
        return tok, next_streams

    def mtp_advance(
        self,
        hidden_states: mx.array,
        next_tokens: mx.array,
        mtp_cache: Qwen4QSACache | None = None,
    ) -> mx.array:
        """Advance MTP KV cache during intermediate chunked prefill without projecting lm_head."""
        if self.mtp is None:
            raise RuntimeError("MTP layer is not enabled/loaded on this Qwen4MoeModel")
        next_embeds = self.model.language_model.embed_tokens(next_tokens).astype(mx.float16)
        next_streams, _collapsed = self.mtp(hidden_states, next_embeds, cache=mtp_cache)
        return next_streams

    def __call__(
        self,
        inputs: mx.array,
        cache: list[Any] | None = None,
    ) -> mx.array:
        hidden = self.model.language_model(inputs, cache=cache)
        return self.project_logits(hidden)

    def optimize_dense_projections(self) -> int:
        """Fuse & repack small high-bpw dense EXL3 projections into Apple MLX QuantizedLinear.

        Keeps all 256-expert MoE SwitchLinear weights in native 2/3-bpw EXL3 and `lm_head`
        in high-bandwidth EXL3, while converting small 6/8-bpw dense projections (GatedResidual,
        GDN qkv+z/out, QSA q+k+v/o/indexer, shared_expert gate+up/down, PLE key/value) into
        fused single-dispatch MLX 6-bit/8-bit `QuantizedLinear` modules (~0.07 GB RAM delta,
        ~60% fewer Metal dispatches and ~2x faster dense layers).
        """
        repacked = 0

        def _qbits(mod: EXL3Linear) -> int:
            # Match checkpoint per-layer bitrates: 8bpw HC -> 8-bit g64, 6bpw dense -> 6-bit g64
            # (measured KL=0.00010, 5/5 top-5 exact match, saves ~450 MB/token vs all-8-bit).
            return 8 if mod.bitrate.bits >= 7 else 6

        def _repack_hc(hc: Qwen4GatedResidual) -> None:
            nonlocal repacked
            if (
                hc.use_combine
                and isinstance(hc.input_mix_weight_down, EXL3Linear)
                and isinstance(hc.block_inject_weight, nn.Linear)
            ):
                wd, _ = _reconstruct_linear_weight(hc.input_mix_weight_down)
                wi, _ = _reconstruct_linear_weight(hc.block_inject_weight)
                qmod = _make_qlinear(
                    mx.concatenate([wd, wi], axis=0), bits=_qbits(hc.input_mix_weight_down)
                )
                mx.eval(qmod.parameters())
                hc.down_inj_proj = qmod
                setattr(hc, "input_mix_weight_down", None)
                setattr(hc, "block_inject_weight", None)
                repacked += 2
            elif isinstance(hc.input_mix_weight_down, (EXL3Linear, nn.Linear)):
                w, b = _reconstruct_linear_weight(hc.input_mix_weight_down)
                qmod = _make_qlinear(w, bits=_qbits(hc.input_mix_weight_down) if isinstance(hc.input_mix_weight_down, EXL3Linear) else 8, bias=b)
                mx.eval(qmod.parameters())
                setattr(hc, "input_mix_weight_down", qmod)
                repacked += 1
            if isinstance(hc.input_mix_weight_up, (EXL3Linear, nn.Linear)):
                w, b = _reconstruct_linear_weight(hc.input_mix_weight_up)
                qmod = _make_qlinear(w, bits=_qbits(hc.input_mix_weight_up) if isinstance(hc.input_mix_weight_up, EXL3Linear) else 8, bias=b)
                mx.eval(qmod.parameters())
                setattr(hc, "input_mix_weight_up", qmod)
                repacked += 1

        def _repack_layer(layer: Qwen4DecoderLayer) -> None:
            nonlocal repacked
            _repack_hc(layer.attn_hyper_connection)
            _repack_hc(layer.mlp_hyper_connection)

            if layer.layer_type == "linear_attention":
                la = layer.linear_attn
                if (
                    isinstance(la.in_proj_qkv, EXL3Linear)
                    and isinstance(la.in_proj_z, EXL3Linear)
                    and isinstance(la.in_proj_a, nn.Linear)
                    and isinstance(la.in_proj_b, nn.Linear)
                ):
                    wqkv, _ = _reconstruct_linear_weight(la.in_proj_qkv)
                    wz, _ = _reconstruct_linear_weight(la.in_proj_z)
                    wa, _ = _reconstruct_linear_weight(la.in_proj_a)
                    wb, _ = _reconstruct_linear_weight(la.in_proj_b)
                    w_cat = mx.concatenate([wqkv, wz, wa, wb], axis=0)
                    qmod = _make_qlinear(w_cat, bits=_qbits(la.in_proj_qkv))
                    mx.eval(qmod.parameters())
                    la.in_proj_qkvzab = qmod
                    setattr(la, "in_proj_qkv", None)
                    setattr(la, "in_proj_z", None)
                    setattr(la, "in_proj_a", None)
                    setattr(la, "in_proj_b", None)
                    repacked += 4
                elif isinstance(la.in_proj_qkv, EXL3Linear) and isinstance(la.in_proj_z, EXL3Linear):
                    wqkv, _ = _reconstruct_linear_weight(la.in_proj_qkv)
                    wz, _ = _reconstruct_linear_weight(la.in_proj_z)
                    w_cat = mx.concatenate([wqkv, wz], axis=0)
                    qmod = _make_qlinear(w_cat, bits=_qbits(la.in_proj_qkv))
                    mx.eval(qmod.parameters())
                    la.in_proj_qkvz = qmod
                    setattr(la, "in_proj_qkv", None)
                    setattr(la, "in_proj_z", None)
                    repacked += 2
                if isinstance(la.in_proj_a, nn.Linear) and isinstance(la.in_proj_b, nn.Linear):
                    wa, _ = _reconstruct_linear_weight(la.in_proj_a)
                    wb, _ = _reconstruct_linear_weight(la.in_proj_b)
                    w_ab = mx.concatenate([wa, wb], axis=0)
                    ab_lin = nn.Linear(la.hidden_size, 2 * la.num_v_heads, bias=False)
                    ab_lin.weight = w_ab
                    mx.eval(ab_lin.weight)
                    la.in_proj_ab = ab_lin
                    setattr(la, "in_proj_a", None)
                    setattr(la, "in_proj_b", None)
                    repacked += 2
                if isinstance(la.out_proj, EXL3Linear):
                    wo, bo = _reconstruct_linear_weight(la.out_proj)
                    qmod = _make_qlinear(wo, bits=_qbits(la.out_proj), bias=bo)
                    mx.eval(qmod.parameters())
                    setattr(la, "out_proj", qmod)
                    repacked += 1
            else:
                sa = layer.self_attn
                if (
                    isinstance(sa.q_proj, EXL3Linear)
                    and isinstance(sa.k_proj, EXL3Linear)
                    and isinstance(sa.v_proj, EXL3Linear)
                ):
                    wq, _ = _reconstruct_linear_weight(sa.q_proj)
                    wk, _ = _reconstruct_linear_weight(sa.k_proj)
                    wv, _ = _reconstruct_linear_weight(sa.v_proj)
                    parts = [wq, wk, wv]
                    fuse_idx = isinstance(sa.indexer.index_qk_proj, EXL3Linear)
                    if fuse_idx:
                        wi, _ = _reconstruct_linear_weight(sa.indexer.index_qk_proj)
                        parts.append(wi)
                    w_qkv = mx.concatenate(parts, axis=0)
                    qmod = _make_qlinear(w_qkv, bits=_qbits(sa.q_proj))
                    mx.eval(qmod.parameters())
                    sa.qkv_proj = qmod
                    sa._qkv_has_indexer = fuse_idx
                    setattr(sa, "q_proj", None)
                    setattr(sa, "k_proj", None)
                    setattr(sa, "v_proj", None)
                    if fuse_idx:
                        setattr(sa.indexer, "index_qk_proj", None)
                        repacked += 4
                    else:
                        repacked += 3
                if isinstance(sa.o_proj, EXL3Linear):
                    wo, bo = _reconstruct_linear_weight(sa.o_proj)
                    qmod = _make_qlinear(wo, bits=_qbits(sa.o_proj), bias=bo)
                    mx.eval(qmod.parameters())
                    setattr(sa, "o_proj", qmod)
                    repacked += 1
                if isinstance(sa.indexer.index_qk_proj, EXL3Linear):
                    wi, bi = _reconstruct_linear_weight(sa.indexer.index_qk_proj)
                    qmod = _make_qlinear(wi, bits=_qbits(sa.indexer.index_qk_proj), bias=bi)
                    mx.eval(qmod.parameters())
                    setattr(sa.indexer, "index_qk_proj", qmod)
                    repacked += 1

            if layer.ple is not None:
                for attr in ("key_proj", "value_proj"):
                    p = getattr(layer.ple, attr)
                    if isinstance(p, EXL3Linear):
                        wp, bp = _reconstruct_linear_weight(p)
                        qmod = _make_qlinear(wp, bits=_qbits(p), bias=bp)
                        mx.eval(qmod.parameters())
                        setattr(layer.ple, attr, qmod)
                        repacked += 1

            sh = layer.mlp.shared_expert
            if isinstance(sh.gate_proj, EXL3Linear) and isinstance(sh.up_proj, EXL3Linear):
                wg, _ = _reconstruct_linear_weight(sh.gate_proj)
                wu, _ = _reconstruct_linear_weight(sh.up_proj)
                if isinstance(layer.mlp.shared_expert_gate, nn.Linear):
                    wsg, _ = _reconstruct_linear_weight(layer.mlp.shared_expert_gate)
                    qmod = _make_qlinear(
                        mx.concatenate([wg, wu, wsg], axis=0), bits=_qbits(sh.gate_proj)
                    )
                    mx.eval(qmod.parameters())
                    layer.mlp._sh_gu_sgate = qmod
                    setattr(sh, "gate_proj", None)
                    setattr(sh, "up_proj", None)
                    setattr(layer.mlp, "shared_expert_gate", None)
                    repacked += 3
                else:
                    qmod = _make_qlinear(mx.concatenate([wg, wu], axis=0), bits=_qbits(sh.gate_proj))
                    mx.eval(qmod.parameters())
                    sh.gate_up_proj = qmod
                    setattr(sh, "gate_proj", None)
                    setattr(sh, "up_proj", None)
                    repacked += 2
            if isinstance(sh.down_proj, EXL3Linear):
                wd, bd = _reconstruct_linear_weight(sh.down_proj)
                qmod = _make_qlinear(wd, bits=_qbits(sh.down_proj), bias=bd)
                mx.eval(qmod.parameters())
                setattr(sh, "down_proj", qmod)
                repacked += 1

        for layer in self.model.language_model.layers:
            _repack_layer(layer)
        # Repack backbone hyper_connection_mixer (use_combine=False) too!
        _repack_hc(self.model.language_model.hyper_connection_mixer)
        if self.mtp is not None:
            for layer in self.mtp.layers:
                _repack_layer(layer)
            _repack_hc(self.mtp.hyper_connection_mixer)
            for attr in ("fc_embedding", "fc_hidden"):
                fc = getattr(self.mtp, attr)
                if isinstance(fc, (EXL3Linear, nn.Linear)):
                    wf, bf = _reconstruct_linear_weight(fc)
                    qmod = _make_qlinear(wf, bits=8, group_size=64, bias=bf)
                    mx.eval(qmod.parameters())
                    setattr(self.mtp, attr, qmod)
                    repacked += 1
            # Coarse-to-fine MTP draft head: 2-bit g128 (~150 MB, ~0.35ms) + top-64 exact 6-bit rescore!
            # Faster than 3-bit g64 AND produces exact 6-bit argmax for higher MTP acceptance.
            if isinstance(self.lm_head, EXL3Linear):
                w_lm, b_lm = _reconstruct_linear_weight(self.lm_head)
                if self.mtp_lm_head is None:
                    self.mtp_lm_head = _make_qlinear(w_lm, bits=2, group_size=128, bias=b_lm)
                    mx.eval(self.mtp_lm_head.parameters())
                # Repack 6bpw EXL3 lm_head -> 6-bit g64 MLX QuantizedLinear (KL=0.000000,
                # 5/5 exact top-5 parity, flat 1.0ms latency for M=1..8 vs 3.43ms EXL3 cliff at M=6!).
                q_lm = _make_qlinear(w_lm, bits=6, group_size=64, bias=b_lm)
                mx.eval(q_lm.parameters())
                self.lm_head = q_lm
                repacked += 1

        # Populate zero-overhead plain-__dict__ fast-path caches (bypasses nn.Module.__getattr__,
        # parse_bitrate, and .view(mx.uint32) on every decode step!).
        mixers = [self.model.language_model.hyper_connection_mixer]
        if self.mtp is not None:
            mixers.append(self.mtp.hyper_connection_mixer)
        for mxr in mixers:
            dn = mxr.input_mix_weight_down
            up = mxr.input_mix_weight_up
            if (
                not mxr.use_combine
                and mxr.hc_count == 4
                and mxr.hc_lowrank == 256
                and mxr.hidden_size == 2048
                and isinstance(dn, nn.QuantizedLinear)
                and dn.bits == 8
                and dn.group_size == 64
                and dn.biases is not None
                and isinstance(up, nn.QuantizedLinear)
                and up.bits == 8
                and up.group_size == 64
                and up.biases is not None
            ):
                object.__setattr__(
                    mxr, "_fast_q8_mix", (dn.weight, dn.scales, dn.biases, up.weight, up.scales, up.biases)
                )

        all_layers = list(self.model.language_model.layers) + (
            list(self.mtp.layers) if self.mtp is not None else []
        )
        for layer in all_layers:
            for hc in (layer.attn_hyper_connection, layer.mlp_hyper_connection):
                di = hc.down_inj_proj
                up = hc.input_mix_weight_up
                if (
                    hc.use_combine
                    and hc.hc_count == 4
                    and hc.hc_lowrank == 256
                    and hc.hidden_size == 2048
                    and isinstance(di, nn.QuantizedLinear)
                    and di.bits == 8
                    and di.group_size == 64
                    and di.biases is not None
                    and isinstance(up, nn.QuantizedLinear)
                    and up.bits == 8
                    and up.group_size == 64
                    and up.biases is not None
                ):
                    object.__setattr__(
                        hc, "_fast_q8", (di.weight, di.scales, di.biases, up.weight, up.scales, up.biases)
                    )
            mlp = layer.mlp
            gp = mlp.switch_mlp.gate_proj
            up_p = mlp.switch_mlp.up_proj
            dp = mlp.switch_mlp.down_proj
            sh_gu = getattr(mlp, "_sh_gu_sgate", None)
            if (
                sh_gu is not None
                and mlp.num_experts == 256
                and isinstance(gp, EXL3SwitchLinear)
                and isinstance(up_p, EXL3SwitchLinear)
                and isinstance(dp, EXL3SwitchLinear)
                and gp.block_major
                and up_p.block_major
                and dp.block_major
                and gp.bitrate == up_p.bitrate
                and gp.codebook == up_p.codebook
                and gp["trellis"].shape[2] == 128
            ):
                tg = gp["trellis"]
                tu = up_p["trellis"]
                td = dp["trellis"]
                tg_u32 = mx.contiguous(tg).view(mx.uint32)
                tu_u32 = mx.contiguous(tu).view(mx.uint32)
                td_u32 = mx.contiguous(td).view(mx.uint32)
                mx.eval(tg_u32, tu_u32, td_u32)
                sh_dn = mlp.shared_expert.down_proj
                if (
                    isinstance(sh_gu, nn.QuantizedLinear)
                    and sh_gu.bits == 6
                    and sh_gu.group_size == 64
                    and sh_gu.biases is not None
                    and "bias" not in sh_gu
                    and sh_gu.weight.shape == (1025, 384)
                    and isinstance(sh_dn, nn.QuantizedLinear)
                    and sh_dn.bits == 6
                    and sh_dn.group_size == 64
                    and sh_dn.biases is not None
                    and "bias" not in sh_dn
                    and sh_dn.weight.shape == (2048, 96)
                ):
                    rw = (
                        mlp.gate.weight
                        if (
                            isinstance(mlp.gate, nn.Linear)
                            and "bias" not in mlp.gate
                            and mlp.gate.weight.shape == (256, 2048)
                            and mlp.gate.weight.dtype == mx.float16
                        )
                        else None
                    )
                    object.__setattr__(
                        mlp,
                        "_fast_sh_q6",
                        (sh_gu.weight, sh_gu.scales, sh_gu.biases, sh_dn.weight, sh_dn.scales, sh_dn.biases, rw),
                    )
                object.__setattr__(
                    mlp,
                    "_fast_moe",
                    (
                        mlp.gate,
                        mlp.top_k,
                        mlp.norm_topk_prob,
                        sh_gu,
                        mlp.shared_expert.down_proj,
                        gp["suh"],
                        up_p["suh"],
                        tg_u32,
                        gp["svh"],
                        tu_u32,
                        up_p["svh"],
                        dp["suh"],
                        td_u32,
                        dp["svh"],
                        dp["bias"] if "bias" in dp else None,
                        gp.bitrate,
                        gp.codebook,
                        tg.shape[1],
                        tg.shape[2],
                        dp.bitrate,
                        dp.codebook,
                        td.shape[1],
                        td.shape[2],
                        dp.output_dims,
                    ),
                )

        lm = self.model.language_model
        if lm.args.hc_count == 4 and lm.args.hidden_size == 2048:
            fast_layers = []
            layers_list = lm.layers
            n_l = len(layers_list)
            for i, lyr in enumerate(layers_list):
                is_lin = lyr.layer_type == "linear_attention"
                attn_fn = lyr.linear_attn if is_lin else lyr.self_attn
                nxt = layers_list[i + 1] if i + 1 < n_l else None
                fast_layers.append((
                    is_lin,
                    lyr.attn_hyper_connection.from_normed,
                    attn_fn,
                    lyr.mlp_hyper_connection.hc_norm.weight,
                    lyr.mlp_hyper_connection.from_normed,
                    lyr.mlp,
                    lyr.ple,
                    lyr.attn_hyper_connection.hc_norm.weight,
                    nxt.ple if nxt is not None else None,
                    nxt.attn_hyper_connection.hc_norm.weight if nxt is not None else None,
                ))
            object.__setattr__(lm, "_fast_layers", fast_layers)

        mx.clear_cache()
        return repacked

    def attach_ple_mmap(self, model_path: Path) -> int:
        """Attach zero-copy EXL3 trellis, BF16, or GGUF IQ4_NL `np.memmap` tables for all PLE layers."""
        attached = 0
        # 1. Native ExLlamaV3 quantized ngram tables (`exl3_ngram_trellis`, ~9.8 GB at K=4)
        exl3_ngram_candidates: list[Path] = []
        env_ngram = os.environ.get("MLX_EXL3_PLE_NGRAM")
        if env_ngram:
            exl3_ngram_candidates.append(Path(env_ngram).expanduser())
        for sf in sorted(model_path.glob("*.safetensors")):
            if sf not in exl3_ngram_candidates:
                exl3_ngram_candidates.append(sf)

        # 2. Optional external/bundled GGUF IQ4_NL PLE fallback (~11 GB vs 41 GB BF16)
        gguf_candidates: list[Path] = []
        env_gguf = os.environ.get("MLX_EXL3_PLE_GGUF")
        if env_gguf:
            gguf_candidates.append(Path(env_gguf).expanduser())
        for pat in ("*engram*.gguf_file", "*.gguf_file", "*engram*.gguf"):
            gguf_candidates.extend(sorted(model_path.glob(pat)))

        for layer in self.model.language_model.layers:
            if layer.ple is None:
                continue
            emb = layer.ple.ple_embedding
            table: Any = None
            prefixes = (
                f"model.language_model.layers.{layer.layer_idx}.ple.ple_embedding.ngram_embedding",
                f"model.layers.{layer.layer_idx}.ple.ple_embedding.ngram_embedding",
                None,
            )
            for sf in exl3_ngram_candidates:
                for pfx in prefixes:
                    table = EXL3TrellisMMapNGramEmbedding.from_safetensors(
                        sf,
                        key_prefix=pfx,
                        row_width=emb.head_dim,
                    )
                    if table is not None:
                        break
                if table is not None:
                    break
            if table is None:
                for base in (
                    f"model.language_model.layers.{layer.layer_idx}{_PLE_SHARD_MARKER}",
                    f"model.layers.{layer.layer_idx}{_PLE_SHARD_MARKER}",
                ):
                    table = BF16MMapNGramEmbedding.from_safetensors(
                        model_path,
                        key_prefix=base,
                        num_shards=emb.split_ngram_parts,
                        row_width=emb.head_dim,
                    )
                    if table is not None:
                        break
            if table is None:
                for gp in gguf_candidates:
                    table = GGUFIQ4NLMMapNGramEmbedding.from_gguf(gp, row_width=emb.head_dim)
                    if table is not None:
                        break
            if table is not None:
                emb.attach_mmap(table)
                attached += 1
        self.optimize_dense_projections()
        return attached

    def normalize_weight_key(self, key: str) -> str | None:
        """Map checkpoint keys onto `Qwen4MoeModel` attribute paths; skip mmap'd PLE tables."""
        if key.startswith("model.visual.") or key.startswith("visual."):
            return None
        if _PLE_SHARD_MARKER in key or ".ple.ple_embedding.ngram_embedding." in key:
            # Handled via zero-copy mmap in attach_ple_mmap()
            return None
        if key.startswith("mtp."):
            return key if self.mtp is not None else None
        if key.startswith("model.layers.") or key.startswith("model.embed_tokens.") or key.startswith("model.hyper_connection_mixer."):
            key = "model.language_model." + key[len("model.") :]
        # Rename conv1d.weight -> conv1d_weight and linear_attn.norm.weight -> linear_attn.norm_weight
        if key.endswith(".linear_attn.conv1d.weight"):
            key = key[: -len(".conv1d.weight")] + ".conv1d_weight"
        elif key.endswith(".ple.conv1d.weight"):
            key = key[: -len(".conv1d.weight")] + ".conv1d_weight"
        elif key.endswith(".linear_attn.norm.weight"):
            key = key[: -len(".norm.weight")] + ".norm_weight"
        return key

    def sanitize(self, weights: dict[str, mx.array]) -> dict[str, mx.array]:
        out: dict[str, mx.array] = {}
        for k, v in weights.items():
            if k.endswith(".conv1d_weight"):
                # PyTorch Conv1d weight is (C, 1, K) -> squeeze to contiguous (C, K) fp16
                if v.ndim == 3 and v.shape[1] == 1:
                    v = v[:, 0, :]
                out[k] = mx.contiguous(v.astype(mx.float16))
            elif k.endswith((".A_log", ".dt_bias", ".norm_weight")):
                out[k] = mx.contiguous(v.astype(mx.float32))
            elif v.dtype == mx.bfloat16:
                out[k] = v.astype(mx.float16)
            else:
                out[k] = v
        return out
