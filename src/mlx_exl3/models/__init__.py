"""Custom MLX model architectures not yet in upstream mlx-lm."""

from __future__ import annotations

from typing import Any

from .glm5_next import Glm5NextModel, Glm5NextModelArgs
from .qwen4_moe import Qwen4MoeModel, Qwen4MoeModelArgs

CUSTOM_MODELS: dict[str, tuple[type, type]] = {
    "glm5_next": (Glm5NextModel, Glm5NextModelArgs),
    "glm5_next_text": (Glm5NextModel, Glm5NextModelArgs),
    "qwen4_moe": (Qwen4MoeModel, Qwen4MoeModelArgs),
    "qwen4_moe_text": (Qwen4MoeModel, Qwen4MoeModelArgs),
    "qwen4_exp": (Qwen4MoeModel, Qwen4MoeModelArgs),
    "qwen4_exp_text": (Qwen4MoeModel, Qwen4MoeModelArgs),
}


def get_custom_model_classes(config: dict[str, Any]) -> tuple[type, type] | None:
    """Look up a custom mlx-exl3 architecture by config['model_type']."""
    model_type = str(config.get("model_type", ""))
    return CUSTOM_MODELS.get(model_type)


__all__ = [
    "CUSTOM_MODELS",
    "Glm5NextModel",
    "Glm5NextModelArgs",
    "Qwen4MoeModel",
    "Qwen4MoeModelArgs",
    "get_custom_model_classes",
]
