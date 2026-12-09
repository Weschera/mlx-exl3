"""Drop-in MLX neural network modules for EXL3 quantized layers."""

from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn

from .kernels import (
    exl3_linear_forward,
    exl3_moe_gemv_post_had,
    hadamard_128_indexed,
    pack_trellis_block_major,
)
from .spec import Codebook, bitrate_from_trellis_width


class EXL3Linear(nn.Module):
    """Drop-in replacement for mlx.nn.Linear backed by compressed EXL3 trellis weights."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        trellis: mx.array,
        suh: mx.array,
        svh: mx.array,
        codebook: Codebook = Codebook.MUL1,
        bias: mx.array | None = None,
        gemv_threshold: int = 8,
        prefill_chunk_n: int = 4096,
        block_major: bool = True,
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.codebook = Codebook(codebook)
        self.bitrate = bitrate_from_trellis_width(trellis.shape[-1])
        self.gemv_threshold = gemv_threshold
        self.prefill_chunk_n = prefill_chunk_n

        self.block_major = bool(block_major and trellis.ndim == 3 and trellis.shape[1] % 8 == 0)
        self.trellis = pack_trellis_block_major(trellis) if self.block_major else trellis
        self.suh = suh
        self.svh = svh
        if bias is not None:
            self.bias = bias
        self.freeze()

    def __call__(self, x: mx.array) -> mx.array:
        bias = self["bias"] if "bias" in self else None
        return exl3_linear_forward(
            x,
            self["trellis"],
            self["suh"],
            self["svh"],
            codebook=self.codebook,
            bias=bias,
            gemv_threshold=self.gemv_threshold,
            prefill_chunk_n=self.prefill_chunk_n,
            block_major=self.block_major,
        )

    def __repr__(self) -> str:
        return (
            f"EXL3Linear(in_features={self.in_features}, out_features={self.out_features}, "
            f"bpw={self.bitrate.label}, codebook={self.codebook.name}, bias={'bias' in self})"
        )


class EXL3SwitchLinear(nn.Module):
    """Drop-in replacement for mlx_lm SwitchLinear backed by stacked EXL3 expert weights.

    Stores:
      - trellis: block-major (E, N_blocks, K_tiles, 8, packed_u16) or (E, K_tiles, N_tiles, packed_u16)
      - suh:     (num_experts, in_features) float16
      - svh:     (num_experts, out_features) float16
      - bias:    optional (num_experts, out_features) float16
    """

    def __init__(
        self,
        input_dims: int,
        output_dims: int,
        num_experts: int,
        trellis: mx.array,
        suh: mx.array,
        svh: mx.array,
        codebook: Codebook = Codebook.MUL1,
        bias: mx.array | None = None,
        block_major: bool = True,
    ):
        super().__init__()
        self._input_dims = input_dims
        self._output_dims = output_dims
        self._num_experts = num_experts
        self.codebook = Codebook(codebook)
        self.bitrate = bitrate_from_trellis_width(trellis.shape[-1])

        self.block_major = bool(block_major and trellis.ndim == 4 and trellis.shape[2] % 8 == 0)
        self.trellis = pack_trellis_block_major(trellis) if self.block_major else trellis
        self.suh = suh
        self.svh = svh
        if bias is not None:
            self.bias = bias
        self.freeze()

    @property
    def input_dims(self) -> int:
        return self._input_dims

    @property
    def output_dims(self) -> int:
        return self._output_dims

    @property
    def num_experts(self) -> int:
        return self._num_experts

    def __call__(
        self,
        x: mx.array,
        indices: mx.array,
        sorted_indices: bool = False,
    ) -> mx.array:
        del sorted_indices
        batch_x = x.shape[:-2]
        m_dim = x.shape[-2]
        batch_idx = indices.shape

        target_batch = mx.broadcast_shapes(batch_x, batch_idx)
        x_b = mx.broadcast_to(x, (*target_batch, m_dim, self._input_dims))
        idx_b = mx.broadcast_to(indices, target_batch)
        if m_dim != 1:
            idx_b = mx.broadcast_to(mx.expand_dims(idx_b, -1), (*target_batch, m_dim))

        x_flat = x_b.reshape(-1, self._input_dims)
        idx_flat = idx_b.reshape(-1)

        xh = hadamard_128_indexed(x_flat, self["suh"], idx_flat, is_pre=True)
        bias = self["bias"] if "bias" in self else None
        y = exl3_moe_gemv_post_had(
            xh,
            self["trellis"],
            self["svh"],
            idx_flat,
            codebook=self.codebook,
            bias=bias,
            out_dtype=x.dtype,
            block_major=self.block_major,
        )
        return y.reshape(*target_batch, m_dim, self._output_dims)

    def __repr__(self) -> str:
        return (
            f"EXL3SwitchLinear(input_dims={self._input_dims}, output_dims={self._output_dims}, "
            f"num_experts={self._num_experts}, bpw={self.bitrate.label}, codebook={self.codebook.name})"
        )
