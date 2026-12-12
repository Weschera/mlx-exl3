"""EXL3 safetensors checkpoint inspector, loader, and mlx-lm model patcher."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import gc
import glob
import json
import os
from pathlib import Path
import re
import struct
import sys
from typing import Any

try:
    import fcntl
except ImportError:  # pragma: no cover - non-POSIX
    fcntl = None  # type: ignore[assignment]

from huggingface_hub import snapshot_download
import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten, tree_unflatten
from mlx_lm import tokenizer_utils
from mlx_lm.models.switch_layers import SwitchLinear
from mlx_lm.utils import _get_classes
import numpy as np
from safetensors import safe_open

from .models import get_custom_model_classes
from .nn import EXL3Linear, EXL3SwitchLinear
from .reference import unpack_sign_bitfield
from .spec import Codebook, bitrate_from_trellis_width, codebook_from_markers

_EXL3_SUFFIXES = (".trellis", ".suh", ".svh", ".su", ".sv", ".mcg", ".mul1")
_EXPERT_KEY_RE = re.compile(r"^(.*\.mlp)\.experts\.(\d+)\.(gate_proj|up_proj|down_proj|w1|w2|w3)$")
_EXPERT_PROJ_MAP = {"w1": "gate_proj", "w2": "down_proj", "w3": "up_proj"}


@dataclass
class CheckpointInfo:
    """Summary metadata for an EXL3 safetensors checkpoint."""

    model_path: Path
    model_type: str
    num_exl3_layers: int = 0
    num_non_exl3_tensors: int = 0
    exl3_bytes: int = 0
    non_exl3_bytes: int = 0
    bitrate_counts: dict[str, int] = field(default_factory=dict)
    codebook_counts: dict[str, int] = field(default_factory=dict)
    mlx_lm_supported: bool = True
    has_mtp: bool = False
    dense_q6_path: Path | None = None

    @property
    def total_bytes(self) -> int:
        return self.exl3_bytes + self.non_exl3_bytes

    @property
    def total_gb(self) -> float:
        return self.total_bytes / (1024**3)


def configure_metal_memory(memory_limit_gb: float | None = None) -> dict[str, int]:
    """Configure MLX Metal wired/cache limits to prevent macOS OOM kills on large models."""
    info = mx.device_info()
    rec_bytes = int(info.get("max_recommended_working_set_size", 0))

    env_limit = os.environ.get("MLX_EXL3_MEM_LIMIT_GB")
    if memory_limit_gb is None and env_limit:
        memory_limit_gb = float(env_limit)

    if memory_limit_gb is not None:
        wired_bytes = int(memory_limit_gb * (1024**3))
    elif rec_bytes > 0:
        wired_bytes = int(rec_bytes * 0.98)
    else:
        wired_bytes = 0

    if wired_bytes > 0 and hasattr(mx, "set_memory_limit"):
        mx.set_memory_limit(wired_bytes)
    if hasattr(mx, "set_cache_limit") and wired_bytes > 0:
        # Keep MLX's reusable buffer cache compact so 95GB+ models have maximum prefill headroom
        mx.set_cache_limit(min(512 * (1024**2), max(256 * (1024**2), wired_bytes // 64)))

    return {
        "memory_size": int(info.get("memory_size", 0)),
        "max_recommended_working_set_size": rec_bytes,
        "configured_wired_limit": wired_bytes,
    }


def resolve_model_path(path_or_repo: str | Path, revision: str | None = None) -> Path:
    """Resolve a local directory or download an EXL3 repo from Hugging Face Hub."""
    p = Path(path_or_repo).expanduser()
    if p.exists():
        return p
    local_dir = snapshot_download(
        repo_id=str(path_or_repo),
        revision=revision,
        allow_patterns=[
            "*.json",
            "exl3/*",
            "mlx/dense-q6.safetensors",
            "*.safetensors",
            "*.model",
            "*.tiktoken",
            "*.txt",
            "*.jinja",
            "*.py",
        ],
    )
    return Path(local_dir)


def _is_exl3_ngram_safetensors(sf_path: Path) -> bool:
    """Return True if *sf_path* is an ExLlamaV3 `exl3_ngram_trellis` table file."""
    try:
        with open(sf_path, "rb") as f:
            raw_len = f.read(8)
            if len(raw_len) < 8:
                return False
            hlen = struct.unpack("<Q", raw_len)[0]
            if hlen <= 0 or hlen > 64 * 1024 * 1024:
                return False
            header = json.loads(f.read(hlen))
        meta = header.get("__metadata__")
        return isinstance(meta, dict) and meta.get("format") == "exl3_ngram_trellis"
    except Exception:
        return False


def _safetensors_files(model_path: Path) -> list[Path]:
    files = [
        p
        for p in sorted(Path(f) for f in glob.glob(str(model_path / "*.safetensors")))
        if not _is_exl3_ngram_safetensors(p)
    ]
    if not files:
        raise FileNotFoundError(f"No .safetensors files found in {model_path}")
    return files


def _split_exl3_key(key: str) -> tuple[str, str] | None:
    for suffix in _EXL3_SUFFIXES:
        if key.endswith(suffix):
            return key[: -len(suffix)], suffix[1:]
    return None


def _resolve_model_classes(config: dict[str, Any]) -> tuple[type, type]:
    custom = get_custom_model_classes(config)
    if custom is not None:
        return custom
    return _get_classes(config)


def inspect_checkpoint(path_or_repo: str | Path, revision: str | None = None) -> CheckpointInfo:
    """Inspect an EXL3 checkpoint without loading full tensor data into GPU memory."""
    root = resolve_model_path(path_or_repo, revision=revision)
    model_path = root
    dense_q6_path = None
    if (root / "mlx-exl3-v2.json").is_file():
        from .dense_q6 import bundled_q6

        dense_q6_path = bundled_q6(root)
        model_path = root / "exl3"
    config_path = model_path / "config.json"
    if not config_path.exists():
        raise FileNotFoundError(f"Missing config.json in {model_path}")
    config = json.loads(config_path.read_text())
    model_type = str(config.get("model_type", "unknown"))

    try:
        _resolve_model_classes(config)
        supported = True
    except Exception:
        supported = False

    exl3_groups: dict[str, dict[str, tuple[tuple[int, ...], str]]] = {}
    non_exl3_count = 0
    exl3_bytes = 0
    non_exl3_bytes = 0
    text_cfg = config.get("text_config", config)
    num_hidden_layers = int(text_cfg.get("num_hidden_layers", 0) or 0)
    mtp_marker = f".layers.{num_hidden_layers}." if num_hidden_layers > 0 else ""
    has_mtp = False

    dtype_sizes = {
        "F64": 8, "I64": 8, "U64": 8,
        "F32": 4, "I32": 4, "U32": 4,
        "F16": 2, "BF16": 2, "I16": 2, "U16": 2,
        "F8_E4M3": 1, "F8_E5M2": 1, "I8": 1, "U8": 1, "BOOL": 1,
    }

    for sf_path in _safetensors_files(model_path):
        with safe_open(str(sf_path), framework="numpy") as f:
            for key in f.keys():
                if not has_mtp and ((mtp_marker and mtp_marker in key) or key.startswith("mtp.")):
                    has_mtp = True
                sl = f.get_slice(key)
                shape = tuple(sl.get_shape())
                dt = sl.get_dtype()
                nbytes = int(np.prod(shape)) * dtype_sizes.get(dt, 2) if shape else dtype_sizes.get(dt, 2)
                split = _split_exl3_key(key)
                if split is not None:
                    prefix, sub = split
                    exl3_groups.setdefault(prefix, {})[sub] = (shape, dt)
                    exl3_bytes += nbytes
                else:
                    non_exl3_count += 1
                    non_exl3_bytes += nbytes

    bitrate_counter: Counter[str] = Counter()
    codebook_counter: Counter[str] = Counter()
    for _prefix, meta in exl3_groups.items():
        if "trellis" not in meta:
            continue
        t_shape, _ = meta["trellis"]
        spec = bitrate_from_trellis_width(t_shape[-1])
        bitrate_counter[spec.label] += 1
        cb = codebook_from_markers("mcg" in meta, "mul1" in meta)
        codebook_counter[cb.name] += 1

    return CheckpointInfo(
        model_path=root,
        dense_q6_path=dense_q6_path,
        model_type=model_type,
        num_exl3_layers=sum(1 for m in exl3_groups.values() if "trellis" in m),
        num_non_exl3_tensors=non_exl3_count,
        exl3_bytes=exl3_bytes,
        non_exl3_bytes=non_exl3_bytes,
        bitrate_counts=dict(sorted(bitrate_counter.items())),
        codebook_counts=dict(sorted(codebook_counter.items())),
        mlx_lm_supported=supported,
        has_mtp=has_mtp,
    )


def _load_scale_vec(entry: dict[str, mx.array], unpacked_key: str, packed_key: str) -> mx.array:
    if unpacked_key in entry:
        return entry[unpacked_key].astype(mx.float16)
    if packed_key in entry:
        np_packed = np.array(entry[packed_key])
        return mx.array(unpack_sign_bitfield(np_packed), dtype=mx.float16)
    raise KeyError(f"EXL3 layer missing both '{unpacked_key}' and '{packed_key}'")


def _resolve_mtp_files(mtp_path: str | Path | None) -> list[Path]:
    if mtp_path is None:
        return []
    p = Path(mtp_path).expanduser()
    if p.is_file():
        return [p]
    if p.is_dir():
        return _safetensors_files(p)
    raise FileNotFoundError(f"MTP weights path not found: {p}")


def _collect_weights(
    model_path: Path,
    skip_prefixes: tuple[str, ...] = (),
    key_normalizer: Any = None,
    extra_mtp_files: list[Path] | tuple[Path, ...] = (),
    mtp_key_filter: Any = None,
) -> tuple[dict[str, dict[str, mx.array]], dict[str, mx.array]]:
    """Read all safetensors shards, separating EXL3 layer bundles from standard weights."""
    exl3_bundles: dict[str, dict[str, mx.array]] = {}
    regular_weights: dict[str, mx.array] = {}

    def _ingest_shard(sf_path: Path, key_filter: Any = None) -> None:
        shard = mx.load(str(sf_path))
        for key, tensor in shard.items():
            if key_filter is not None and not key_filter(key):
                continue
            if skip_prefixes and key.startswith(skip_prefixes):
                continue
            mapped_key = key_normalizer(key) if key_normalizer is not None else key
            if mapped_key is None:
                continue
            split = _split_exl3_key(mapped_key)
            if split is not None:
                prefix, sub = split
                exl3_bundles.setdefault(prefix, {})[sub] = tensor
            else:
                regular_weights[mapped_key] = tensor

    for sf_path in _safetensors_files(model_path):
        _ingest_shard(sf_path)
    for sf_path in extra_mtp_files:
        _ingest_shard(sf_path, key_filter=mtp_key_filter)

    # Move bias tensors belonging to EXL3 layers into their bundle
    for prefix in list(exl3_bundles.keys()):
        bias_key = f"{prefix}.bias"
        if bias_key in regular_weights:
            exl3_bundles[prefix]["bias"] = regular_weights.pop(bias_key)

    return exl3_bundles, regular_weights


def _group_moe_expert_bundles(
    exl3_bundles: dict[str, dict[str, mx.array]],
    leaf_map: dict[str, nn.Module],
) -> dict[str, list[tuple[int, dict[str, mx.array]]]]:
    """Detect per-expert EXL3 weights that map onto mlx-lm SwitchLinear modules."""
    grouped: dict[str, list[tuple[int, dict[str, mx.array]]]] = {}
    matched_prefixes: list[str] = []

    for prefix, bundle in exl3_bundles.items():
        if "trellis" not in bundle:
            continue
        m = _EXPERT_KEY_RE.match(prefix)
        if not m:
            continue
        mlp_prefix, expert_idx_str, proj = m.group(1), m.group(2), m.group(3)
        proj_norm = _EXPERT_PROJ_MAP.get(proj, proj)
        switch_name = f"{mlp_prefix}.switch_mlp.{proj_norm}"
        if switch_name in leaf_map and isinstance(leaf_map[switch_name], SwitchLinear):
            grouped.setdefault(switch_name, []).append((int(expert_idx_str), bundle))
            matched_prefixes.append(prefix)

    for prefix in matched_prefixes:
        exl3_bundles.pop(prefix, None)

    return grouped


def patch_model_with_exl3(
    model: nn.Module,
    exl3_bundles: dict[str, dict[str, mx.array]],
    *,
    gemv_threshold: int = 8,
    prefill_chunk_n: int = 4096,
) -> int:
    """Replace nn.Linear and SwitchLinear modules in `model` with EXL3 equivalents.

    Returns the number of replaced modules.
    """
    leaf_items = tree_flatten(model.leaf_modules(), is_leaf=nn.Module.is_module)
    leaf_map: dict[str, nn.Module] = dict(leaf_items)
    replacements: list[tuple[str, nn.Module]] = []

    # 1. Patch MoE SwitchLinear modules from per-expert EXL3 bundles
    moe_groups = _group_moe_expert_bundles(exl3_bundles, leaf_map)
    total_moe = len(moe_groups)
    for moe_i, (switch_name, expert_entries) in enumerate(moe_groups.items(), start=1):
        mod = leaf_map[switch_name]
        assert isinstance(mod, SwitchLinear)
        expert_entries.sort(key=lambda item: item[0])
        if len(expert_entries) != mod.num_experts:
            raise ValueError(
                f"{switch_name}: expected {mod.num_experts} EXL3 experts, found {len(expert_entries)}"
            )

        widths = {b["trellis"].shape[-1] for _, b in expert_entries}
        cbs = {codebook_from_markers("mcg" in b, "mul1" in b) for _, b in expert_entries}
        if len(widths) != 1 or len(cbs) != 1:
            raise ValueError(
                f"{switch_name}: mixed bitrates ({widths}) or codebooks ({cbs}) across MoE experts "
                "is not yet supported in stacked EXL3SwitchLinear"
            )

        cb = next(iter(cbs))
        has_bias = all("bias" in b for _, b in expert_entries)
        # Stack & block-major-transpose on CPU stream (zero-copy unified memory on Apple Silicon,
        # completely avoids Metal command buffer OOM on 288-expert 100GB+ MoEs!)
        first_shape = expert_entries[0][1]["trellis"].shape
        can_bm = len(first_shape) == 3 and first_shape[1] % 8 == 0
        with mx.stream(mx.cpu):
            suh_stack = mx.stack([_load_scale_vec(b, "suh", "su") for _, b in expert_entries], axis=0)
            svh_stack = mx.stack([_load_scale_vec(b, "svh", "sv") for _, b in expert_entries], axis=0)
            bias_stack = (
                mx.stack([b["bias"].astype(mx.float16) for _, b in expert_entries], axis=0)
                if has_bias
                else None
            )
            if can_bm:
                k_t, n_t, w_t = first_shape
                nb = n_t // 8
                trellis_stack = mx.stack(
                    [b["trellis"].reshape(k_t, nb, 8, w_t).transpose(1, 0, 2, 3) for _, b in expert_entries],
                    axis=0,
                )
            else:
                trellis_stack = mx.stack([b["trellis"] for _, b in expert_entries], axis=0)
            mx.eval(trellis_stack, suh_stack, svh_stack)
            if bias_stack is not None:
                mx.eval(bias_stack)

        new_switch = EXL3SwitchLinear(
            input_dims=mod.input_dims,
            output_dims=mod.output_dims,
            num_experts=mod.num_experts,
            trellis=trellis_stack,
            suh=suh_stack,
            svh=svh_stack,
            codebook=cb,
            bias=bias_stack,
            block_major=False,
        )
        new_switch.block_major = can_bm
        expert_entries.clear()
        del trellis_stack, suh_stack, svh_stack, bias_stack
        if hasattr(mx, "clear_cache"):
            mx.clear_cache()
        if total_moe >= 16 and (moe_i % 15 == 0 or moe_i == total_moe):
            import sys
            gc.collect()
            print(f"[mlx-exl3] Packed MoE switch groups: {moe_i}/{total_moe}", file=sys.stderr, flush=True)
        replacements.append((switch_name, new_switch))

    if moe_groups:
        gc.collect()

    # 2. Patch standard nn.Linear (and already-stacked SwitchLinear) modules
    for prefix in list(exl3_bundles.keys()):
        bundle = exl3_bundles.pop(prefix)
        if "trellis" not in bundle:
            continue
        if prefix not in leaf_map:
            continue
        mod = leaf_map[prefix]
        trellis = bundle["trellis"]
        suh = _load_scale_vec(bundle, "suh", "su")
        svh = _load_scale_vec(bundle, "svh", "sv")
        cb = codebook_from_markers("mcg" in bundle, "mul1" in bundle)
        bias = bundle.get("bias")

        if isinstance(mod, nn.Linear):
            in_features = trellis.shape[0] * 16
            out_features = trellis.shape[1] * 16
            can_bm = trellis.ndim == 3 and trellis.shape[1] % 8 == 0
            with mx.stream(mx.cpu):
                if can_bm:
                    k_t, n_t, w_t = trellis.shape
                    trellis_bm = mx.contiguous(
                        trellis.reshape(k_t, n_t // 8, 8, w_t).transpose(1, 0, 2, 3)
                    )
                else:
                    trellis_bm = mx.contiguous(trellis)
                mx.eval(trellis_bm, suh, svh)
                if bias is not None:
                    mx.eval(bias)
            layer = EXL3Linear(
                in_features=in_features,
                out_features=out_features,
                trellis=trellis_bm,
                suh=suh,
                svh=svh,
                codebook=cb,
                bias=bias,
                gemv_threshold=gemv_threshold,
                prefill_chunk_n=prefill_chunk_n,
                block_major=False,
            )
            layer.block_major = can_bm
            replacements.append((prefix, layer))
        elif isinstance(mod, SwitchLinear) and trellis.ndim == 4:
            replacements.append(
                (
                    prefix,
                    EXL3SwitchLinear(
                        input_dims=trellis.shape[1] * 16,
                        output_dims=trellis.shape[2] * 16,
                        num_experts=trellis.shape[0],
                        trellis=trellis,
                        suh=suh,
                        svh=svh,
                        codebook=cb,
                        bias=bias,
                    ),
                )
            )
        bundle.clear()

    if replacements:
        model.update_modules(tree_unflatten(replacements))
    return len(replacements)


_ST_NP_DTYPES: dict[str, np.dtype] = {
    "F64": np.dtype("<f8"),
    "F32": np.dtype("<f4"),
    "F16": np.dtype("<f2"),
    "BF16": np.dtype("<u2"),
    "I64": np.dtype("<i8"),
    "U64": np.dtype("<u8"),
    "I32": np.dtype("<i4"),
    "U32": np.dtype("<u4"),
    "I16": np.dtype("<i2"),
    "U16": np.dtype("<u2"),
    "I8": np.dtype("i1"),
    "U8": np.dtype("u1"),
    "BOOL": np.dtype("?"),
}


class _NoCacheSafetensorsReader:
    """Zero-page-cache safetensors reader using macOS F_NOCACHE + os.pread.

    Prevents 90GB+ checkpoints from polluting macOS's unified-memory file cache
    with a second copy of the weights (which otherwise triggers heavy RAM
    compression/swapping and 3-minute stalls on first GPU forward pass).
    """

    def __init__(
        self,
        paths: list[Path],
        extra_filtered: list[tuple[Path, Any]] | tuple[tuple[Path, Any], ...] = (),
    ):
        self._fds: list[int] = []
        # key -> (fd_idx, dtype_str, shape, abs_offset, nbytes)
        self.index: dict[str, tuple[int, str, tuple[int, ...], int, int]] = {}
        f_nocache = getattr(fcntl, "F_NOCACHE", 48) if (fcntl is not None and sys.platform == "darwin") else None
        all_entries: list[tuple[Path, Any]] = [(p, None) for p in paths] + list(extra_filtered)
        for fd_idx, (path, key_filter) in enumerate(all_entries):
            fd = os.open(str(path), os.O_RDONLY)
            if f_nocache is not None:
                try:
                    fcntl.fcntl(fd, f_nocache, 1)
                except OSError:
                    pass
            self._fds.append(fd)
            hdr_len = struct.unpack("<Q", os.pread(fd, 8, 0))[0]
            hdr = json.loads(os.pread(fd, hdr_len, 8))
            data_start = 8 + hdr_len
            for key, meta in hdr.items():
                if key == "__metadata__":
                    continue
                if key_filter is not None and not key_filter(key):
                    continue
                s_off, e_off = meta["data_offsets"]
                self.index[key] = (
                    fd_idx,
                    meta["dtype"],
                    tuple(meta["shape"]),
                    data_start + int(s_off),
                    int(e_off) - int(s_off),
                )

    def close(self) -> None:
        for fd in self._fds:
            try:
                os.close(fd)
            except OSError:
                pass
        self._fds.clear()

    def __enter__(self) -> "_NoCacheSafetensorsReader":
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def read_numpy(self, key: str) -> tuple[np.ndarray, str]:
        fd_idx, dt_str, shape, offset, nbytes = self.index[key]
        np_dt = _ST_NP_DTYPES[dt_str]
        if nbytes == 0:
            return np.empty(shape, dtype=np_dt), dt_str
        buf = os.pread(self._fds[fd_idx], nbytes, offset)
        arr = np.frombuffer(buf, dtype=np_dt).reshape(shape)
        return arr, dt_str

    def read_mlx(self, key: str) -> mx.array:
        arr, dt_str = self.read_numpy(key)
        if dt_str == "BF16":
            return mx.array(arr).view(mx.bfloat16)
        if dt_str == "F64":
            return mx.array(arr.astype(np.float32))
        return mx.array(arr)

    def read_scale_f16(self, bundle_keys: dict[str, str], unpacked: str, packed: str) -> np.ndarray:
        if unpacked in bundle_keys:
            arr, dt_str = self.read_numpy(bundle_keys[unpacked])
            if dt_str == "BF16":
                return np.array(mx.array(arr).view(mx.bfloat16).astype(mx.float16))
            return arr.astype(np.float16, copy=False)
        if packed in bundle_keys:
            arr, _ = self.read_numpy(bundle_keys[packed])
            return unpack_sign_bitfield(arr)
        raise KeyError(f"EXL3 layer missing both '{unpacked}' and '{packed}'")


def _load_streaming_nocache(
    model: nn.Module,
    model_path: Path,
    *,
    skip_prefixes: tuple[str, ...] = (),
    gemv_threshold: int = 8,
    prefill_chunk_n: int = 4096,
    extra_mtp_files: list[Path] | tuple[Path, ...] = (),
    mtp_key_filter: Any = None,
) -> tuple[int, dict[str, mx.array]]:
    """Stream-load & pack EXL3 weights directly via F_NOCACHE pread with 1.0x RAM footprint."""
    leaf_map: dict[str, nn.Module] = dict(tree_flatten(model.leaf_modules(), is_leaf=nn.Module.is_module))
    key_normalizer = getattr(model, "normalize_weight_key", None)
    replacements: list[tuple[str, nn.Module]] = []
    regular_weights: dict[str, mx.array] = {}

    extra_filtered = [(p, mtp_key_filter) for p in extra_mtp_files]
    with _NoCacheSafetensorsReader(_safetensors_files(model_path), extra_filtered=extra_filtered) as reader:
        exl3_key_bundles: dict[str, dict[str, str]] = {}
        regular_keys: dict[str, str] = {}
        for orig_key in reader.index:
            if skip_prefixes and orig_key.startswith(skip_prefixes):
                continue
            mapped_key = key_normalizer(orig_key) if key_normalizer is not None else orig_key
            if mapped_key is None:
                continue
            split = _split_exl3_key(mapped_key)
            if split is not None:
                prefix, sub = split
                exl3_key_bundles.setdefault(prefix, {})[sub] = orig_key
            else:
                regular_keys[mapped_key] = orig_key

        for prefix in list(exl3_key_bundles.keys()):
            bias_key = f"{prefix}.bias"
            if bias_key in regular_keys:
                exl3_key_bundles[prefix]["bias"] = regular_keys.pop(bias_key)

        # 1. Detect & stream-pack MoE SwitchLinear groups directly into contiguous block-major arrays
        moe_groups: dict[str, list[tuple[int, dict[str, str]]]] = {}
        matched_prefixes: list[str] = []
        for prefix, bkeys in exl3_key_bundles.items():
            if "trellis" not in bkeys:
                continue
            m = _EXPERT_KEY_RE.match(prefix)
            if not m:
                continue
            mlp_prefix, expert_idx_str, proj = m.group(1), m.group(2), m.group(3)
            proj_norm = _EXPERT_PROJ_MAP.get(proj, proj)
            switch_name = f"{mlp_prefix}.switch_mlp.{proj_norm}"
            if switch_name in leaf_map and isinstance(leaf_map[switch_name], SwitchLinear):
                moe_groups.setdefault(switch_name, []).append((int(expert_idx_str), bkeys))
                matched_prefixes.append(prefix)
        for prefix in matched_prefixes:
            exl3_key_bundles.pop(prefix, None)

        total_moe = len(moe_groups)
        for moe_i, (switch_name, expert_entries) in enumerate(moe_groups.items(), start=1):
            mod = leaf_map[switch_name]
            assert isinstance(mod, SwitchLinear)
            expert_entries.sort(key=lambda item: item[0])
            if len(expert_entries) != mod.num_experts:
                raise ValueError(
                    f"{switch_name}: expected {mod.num_experts} EXL3 experts, found {len(expert_entries)}"
                )

            widths = {reader.index[bk["trellis"]][2][-1] for _, bk in expert_entries}
            cbs = {codebook_from_markers("mcg" in bk, "mul1" in bk) for _, bk in expert_entries}
            if len(widths) != 1 or len(cbs) != 1:
                raise ValueError(
                    f"{switch_name}: mixed bitrates ({widths}) or codebooks ({cbs}) across MoE experts"
                )
            cb = next(iter(cbs))
            has_bias = all("bias" in bk for _, bk in expert_entries)
            first_shape = reader.index[expert_entries[0][1]["trellis"]][2]
            can_bm = len(first_shape) == 3 and first_shape[1] % 8 == 0
            k_t, n_t, w_t = first_shape
            num_e = mod.num_experts

            if can_bm:
                nb = n_t // 8
                trellis_np = np.empty((num_e, nb, k_t, 8, w_t), dtype=np.int16)
            else:
                trellis_np = np.empty((num_e, k_t, n_t, w_t), dtype=np.int16)
            suh_np = np.empty((num_e, mod.input_dims), dtype=np.float16)
            svh_np = np.empty((num_e, mod.output_dims), dtype=np.float16)
            bias_np = np.empty((num_e, mod.output_dims), dtype=np.float16) if has_bias else None

            for e_i, (_, bk) in enumerate(expert_entries):
                t_arr, _ = reader.read_numpy(bk["trellis"])
                if can_bm:
                    trellis_np[e_i] = t_arr.reshape(k_t, nb, 8, w_t).transpose(1, 0, 2, 3)
                else:
                    trellis_np[e_i] = t_arr
                suh_np[e_i] = reader.read_scale_f16(bk, "suh", "su")
                svh_np[e_i] = reader.read_scale_f16(bk, "svh", "sv")
                if bias_np is not None:
                    b_arr, b_dt = reader.read_numpy(bk["bias"])
                    bias_np[e_i] = (
                        np.array(mx.array(b_arr).view(mx.bfloat16).astype(mx.float16))
                        if b_dt == "BF16"
                        else b_arr.astype(np.float16, copy=False)
                    )

            with mx.stream(mx.cpu):
                trellis_mx = mx.array(trellis_np)
                suh_mx = mx.array(suh_np)
                svh_mx = mx.array(svh_np)
                bias_mx = mx.array(bias_np) if bias_np is not None else None
                mx.eval(trellis_mx, suh_mx, svh_mx)
                if bias_mx is not None:
                    mx.eval(bias_mx)
            del trellis_np, suh_np, svh_np, bias_np

            new_switch = EXL3SwitchLinear(
                input_dims=mod.input_dims,
                output_dims=mod.output_dims,
                num_experts=num_e,
                trellis=trellis_mx,
                suh=suh_mx,
                svh=svh_mx,
                codebook=cb,
                bias=bias_mx,
                block_major=False,
            )
            new_switch.block_major = can_bm
            replacements.append((switch_name, new_switch))
            del trellis_mx, suh_mx, svh_mx, bias_mx
            if total_moe >= 16 and (moe_i % 15 == 0 or moe_i == total_moe):
                gc.collect()
                print(f"[mlx-exl3] Packed MoE switch groups: {moe_i}/{total_moe}", file=sys.stderr, flush=True)

        # 2. Stream-pack standard nn.Linear & pre-stacked SwitchLinear EXL3 layers
        for prefix, bk in exl3_key_bundles.items():
            if "trellis" not in bk or prefix not in leaf_map:
                continue
            mod = leaf_map[prefix]
            t_arr, _ = reader.read_numpy(bk["trellis"])
            suh_mx = mx.array(reader.read_scale_f16(bk, "suh", "su"))
            svh_mx = mx.array(reader.read_scale_f16(bk, "svh", "sv"))
            cb = codebook_from_markers("mcg" in bk, "mul1" in bk)
            bias_mx = reader.read_mlx(bk["bias"]) if "bias" in bk else None

            if isinstance(mod, nn.Linear):
                in_features = t_arr.shape[0] * 16
                out_features = t_arr.shape[1] * 16
                can_bm = t_arr.ndim == 3 and t_arr.shape[1] % 8 == 0
                if can_bm:
                    k_t, n_t, w_t = t_arr.shape
                    t_bm = np.ascontiguousarray(t_arr.reshape(k_t, n_t // 8, 8, w_t).transpose(1, 0, 2, 3))
                else:
                    t_bm = np.ascontiguousarray(t_arr)
                with mx.stream(mx.cpu):
                    trellis_mx = mx.array(t_bm)
                    mx.eval(trellis_mx, suh_mx, svh_mx)
                    if bias_mx is not None:
                        mx.eval(bias_mx)
                del t_bm
                layer = EXL3Linear(
                    in_features=in_features,
                    out_features=out_features,
                    trellis=trellis_mx,
                    suh=suh_mx,
                    svh=svh_mx,
                    codebook=cb,
                    bias=bias_mx,
                    gemv_threshold=gemv_threshold,
                    prefill_chunk_n=prefill_chunk_n,
                    block_major=False,
                )
                layer.block_major = can_bm
                replacements.append((prefix, layer))
            elif isinstance(mod, SwitchLinear) and t_arr.ndim == 4:
                replacements.append(
                    (
                        prefix,
                        EXL3SwitchLinear(
                            input_dims=t_arr.shape[1] * 16,
                            output_dims=t_arr.shape[2] * 16,
                            num_experts=t_arr.shape[0],
                            trellis=mx.array(t_arr),
                            suh=suh_mx,
                            svh=svh_mx,
                            codebook=cb,
                            bias=bias_mx,
                        ),
                    )
                )

        # 3. Stream-load non-EXL3 weights
        for mapped_key, orig_key in regular_keys.items():
            regular_weights[mapped_key] = reader.read_mlx(orig_key)

    if replacements:
        model.update_modules(tree_unflatten(replacements))
    return len(replacements), regular_weights


def load_exl3_model(
    path_or_repo: str | Path,
    *,
    revision: str | None = None,
    lazy: bool = False,
    memory_limit_gb: float | None = None,
    gemv_threshold: int = 8,
    prefill_chunk_n: int = 4096,
    use_nocache: bool | None = None,
    mtp_path: str | Path | None = None,
    dense_q6: str | Path | None = None,
    dense_groups: str = "ABC",
) -> tuple[nn.Module, Any, CheckpointInfo]:
    """Load an EXL3 checkpoint into an MLX model ready for generation or serving."""
    configure_metal_memory(memory_limit_gb=memory_limit_gb)
    info = inspect_checkpoint(path_or_repo, revision=revision)
    model_path = info.model_path
    if info.dense_q6_path is not None:
        if dense_q6 is not None or dense_groups != "ABC":
            raise ValueError("The V2 bundle already supplies the full dense Q6 backbone")
        dense_q6 = info.dense_q6_path
        model_path = model_path / "exl3"
    if dense_q6 is None and dense_groups != "ABC":
        raise ValueError("--dense-groups requires --dense-q6")
    if dense_q6 is not None and info.model_type != "qwen4_moe":
        raise ValueError("--dense-q6 is for Qwen4 MoE only")

    config = json.loads((model_path / "config.json").read_text())
    # Strip exl3 quantization_config before passing to ModelArgs
    clean_config = {k: v for k, v in config.items() if k != "quantization_config"}
    model_class, model_args_class = _resolve_model_classes(clean_config)
    model_args = model_args_class.from_dict(clean_config)
    model = model_class(model_args)

    extra_mtp_files = _resolve_mtp_files(mtp_path)
    mtp_key_filter = None
    if (info.has_mtp or extra_mtp_files) and hasattr(model, "enable_mtp"):
        model.enable_mtp()
        if extra_mtp_files:
            info.has_mtp = True
            num_layers = int(getattr(model_args, "num_hidden_layers", 0) or 0)
            marker = f".layers.{num_layers}."
            mtp_key_filter = lambda k, m=marker: (m in k or k.startswith("mtp."))

    # Skip vision tower weights when loading a text-only backbone (saves RAM on multimodal EXL3 repos)
    skip_prefixes = ("model.visual.",) if not hasattr(model, "visual") and not hasattr(getattr(model, "model", None), "visual") else ()
    stream_nocache = (
        use_nocache
        if use_nocache is not None
        else (sys.platform == "darwin" and info.total_bytes >= 16 * (1024**3))
    )

    if stream_nocache:
        num_patched, regular_weights = _load_streaming_nocache(
            model,
            model_path,
            skip_prefixes=skip_prefixes,
            gemv_threshold=gemv_threshold,
            prefill_chunk_n=prefill_chunk_n,
            extra_mtp_files=extra_mtp_files,
            mtp_key_filter=mtp_key_filter,
        )
    else:
        exl3_bundles, regular_weights = _collect_weights(
            model_path,
            skip_prefixes=skip_prefixes,
            key_normalizer=getattr(model, "normalize_weight_key", None),
            extra_mtp_files=extra_mtp_files,
            mtp_key_filter=mtp_key_filter,
        )
        num_patched = patch_model_with_exl3(
            model,
            exl3_bundles,
            gemv_threshold=gemv_threshold,
            prefill_chunk_n=prefill_chunk_n,
        )
        exl3_bundles.clear()
        del exl3_bundles

    if num_patched == 0:
        raise ValueError(f"No EXL3 linear layers matched model architecture '{info.model_type}'")

    # Sanitize and load non-EXL3 tensors (embeddings, norms, routers, etc.)
    if hasattr(model, "sanitize") and regular_weights:
        regular_weights = model.sanitize(regular_weights)
    if regular_weights:
        model.load_weights(list(regular_weights.items()), strict=False)
        regular_weights.clear()
    del regular_weights
    if dense_q6 is not None:
        from .dense_q6 import install

        install(model, model_path, dense_q6, groups=dense_groups)
        print(f"[mlx-exl3] Direct MLX Q6/g64: {model.dense_q6_count} projections", file=sys.stderr)
    if hasattr(model, "attach_ple_mmap"):
        model.attach_ple_mmap(model_path)
    gc.collect()

    if not lazy:
        mx.eval(model.parameters())
        if hasattr(mx, "clear_cache"):
            mx.clear_cache()

    model.eval()
    tokenizer = tokenizer_utils.load(model_path)
    _sync_eos_token_ids(tokenizer, model_path, config)
    return model, tokenizer, info


def _sync_eos_token_ids(tokenizer: Any, model_path: Path, config: dict[str, Any]) -> None:
    """Register all stop/EOS token IDs from generation_config.json and config.json.

    Models like GLM-5.3-Flash use multiple stop tokens (e.g. `<|endoftext|>`,
    `<|user|>`, `<|observation|>`) that mlx_lm's tokenizer loader may omit when
    they are declared only in `generation_config.json` or `text_config.eos_token_id`.
    """
    extra_ids: set[int] = set()
    for src in (config, config.get("text_config") or {}):
        val = src.get("eos_token_id")
        if isinstance(val, int):
            extra_ids.add(val)
        elif isinstance(val, list):
            extra_ids.update(int(x) for x in val if isinstance(x, int))

    gen_cfg_path = model_path / "generation_config.json"
    if gen_cfg_path.exists():
        try:
            gen_cfg = json.loads(gen_cfg_path.read_text())
            val = gen_cfg.get("eos_token_id")
            if isinstance(val, int):
                extra_ids.add(val)
            elif isinstance(val, list):
                extra_ids.update(int(x) for x in val if isinstance(x, int))
        except Exception:
            pass

    if not extra_ids:
        return
    if hasattr(tokenizer, "add_eos_token"):
        for tid in sorted(extra_ids):
            try:
                tokenizer.add_eos_token(tid)
            except Exception:
                pass
    if hasattr(tokenizer, "eos_token_ids") and isinstance(tokenizer.eos_token_ids, set):
        tokenizer.eos_token_ids.update(extra_ids)


def warmup_model(model: nn.Module) -> None:
    """Run a tiny 2-token prefill + 1-token decode to compile Metal shaders and wire residency sets."""
    from mlx_lm.models.cache import make_prompt_cache

    cache = make_prompt_cache(model)
    y_pre = model(mx.array([[1, 2]], dtype=mx.int32), cache=cache)
    mx.eval(y_pre)
    y_dec = model(mx.array([[3]], dtype=mx.int32), cache=cache)
    mx.eval(y_dec)
    del cache, y_pre, y_dec
    gc.collect()
    if hasattr(mx, "clear_cache"):
        mx.clear_cache()
