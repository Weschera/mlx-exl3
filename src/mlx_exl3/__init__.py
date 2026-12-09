"""mlx-exl3: Native Apple Silicon (MLX + custom Metal kernels) runtime for EXL3 models."""

from .kernels import (
    exl3_gemv,
    exl3_gemv_post_had,
    exl3_linear_forward,
    exl3_moe_gemv_post_had,
    exl3_reconstruct_rotated,
    hadamard_128,
    hadamard_128_indexed,
)
from .loader import (
    CheckpointInfo,
    configure_metal_memory,
    inspect_checkpoint,
    load_exl3_model,
    patch_model_with_exl3,
)
from .nn import EXL3Linear, EXL3SwitchLinear
from .spec import BitrateSpec, Codebook, bitrate_from_trellis_width, parse_bitrate
from .speculative import (
    DraftModelDrafter,
    MtpDrafter,
    NgramDrafter,
    SpeculativeResponse,
    resolve_speculative_mode,
    stream_generate_speculative,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "BitrateSpec",
    "CheckpointInfo",
    "Codebook",
    "DraftModelDrafter",
    "EXL3Linear",
    "EXL3SwitchLinear",
    "MtpDrafter",
    "NgramDrafter",
    "SpeculativeResponse",
    "bitrate_from_trellis_width",
    "configure_metal_memory",
    "exl3_gemv",
    "exl3_gemv_post_had",
    "exl3_linear_forward",
    "exl3_moe_gemv_post_had",
    "exl3_reconstruct_rotated",
    "hadamard_128",
    "hadamard_128_indexed",
    "inspect_checkpoint",
    "load_exl3_model",
    "parse_bitrate",
    "patch_model_with_exl3",
    "resolve_speculative_mode",
    "stream_generate_speculative",
]
