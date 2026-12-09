"""Lossless speculative decoding engine for mlx-exl3.

Supports three drafting backends on top of the Multi-Row EXL3 Metal GEMV (`M=2..4`)
and O(1) KDA/MLA cache rollback:
  1. `mtp`   — Native GLM-5.3-Flash `layers.45` Multi-Token Prediction head (when
               present in the checkpoint).
  2. `ngram` — Zero-RAM O(1) prompt + generated-suffix n-gram lookup drafter
               (works on every EXL3 checkpoint immediately, including checkpoints
               where `layers.45` was stripped to fit in 128 GB).
  3. `draft` — External smaller draft model (`--draft-model`).
  4. `auto`  — Uses `draft` if a draft model is supplied, else `mtp` if the model
               has loaded native MTP weights, else `ngram`.

All modes verify drafts with exact greedy equivalence (`temp == 0`) or exact
rejection sampling (`temp > 0`), guaranteeing mathematically identical output
distributions to standard M=1 autoregressive decoding.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import time
from typing import Any, Iterator

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models.cache import make_prompt_cache
import numpy as np


@dataclass
class PrefixCacheState:
    """Reusable exact-prefix KV/KDA + MTP cache state across multi-turn requests."""

    tokens: list[int] = field(default_factory=list)
    caches: list[Any] | None = None
    mtp_cache: Any | None = None
    mtp_last_next_tok: int | None = None

    def clear(self) -> None:
        self.tokens = []
        self.caches = None
        self.mtp_cache = None
        self.mtp_last_next_tok = None


@dataclass
class SpeculativeResponse:
    """Streaming token response compatible with `mlx_lm.generate.GenerationResponse`."""

    text: str
    token: int
    prompt_tokens: int
    prompt_tps: float
    generation_tokens: int
    generation_tps: float
    peak_memory: float
    finish_reason: str | None = None
    accepted_draft_tokens: int = 0
    total_draft_tokens: int = 0


def begin_verify(caches: list[Any]) -> None:
    """Prepare per-layer caches for a multi-token speculative verification pass."""
    for c in caches:
        if hasattr(c, "begin_speculative_verify"):
            c.begin_speculative_verify()


def commit_verify(caches: list[Any], keep_steps: int, total_steps: int) -> None:
    """Commit the first `keep_steps` of `total_steps` verified tokens, rolling back the rest."""
    trim_n = total_steps - keep_steps
    for c in caches:
        if hasattr(c, "commit_speculative_step"):
            c.commit_speculative_step(keep_steps, total_steps)
        elif trim_n > 0 and hasattr(c, "trim"):
            c.trim(trim_n)


def _can_rollback_caches(caches: list[Any]) -> bool:
    for c in caches:
        if hasattr(c, "commit_speculative_step"):
            continue
        if hasattr(c, "is_trimmable") and c.is_trimmable():
            continue
        if hasattr(c, "trim"):
            continue
        return False
    return True


def _logits_to_probs_np(logits_1d: mx.array, temp: float, top_p: float) -> np.ndarray:
    """Convert 1D logits `(V,)` to a float32 probability vector with fast temperature + top-p."""
    scaled = logits_1d.astype(mx.float32) / float(temp)
    probs = mx.softmax(scaled, axis=-1)
    mx.eval(probs)
    p = np.array(probs, dtype=np.float32)
    if 0.0 < top_p < 1.0:
        # Fast O(V) top-256 partition handles >99.9% of cases without an expensive O(V log V) full sort
        k_fast = min(256, len(p) - 1)
        if k_fast > 0:
            part_idx = np.argpartition(-p, k_fast)[: k_fast + 1]
            part_vals = p[part_idx]
            if float(part_vals.sum()) >= top_p:
                sub_order = np.argsort(-part_vals)
                sorted_idx = part_idx[sub_order]
                sorted_p = part_vals[sub_order]
                csum = np.cumsum(sorted_p)
                keep = csum - sorted_p < top_p
                keep[0] = True
                filtered = np.zeros_like(p)
                filtered[sorted_idx[keep]] = sorted_p[keep]
                total = float(filtered.sum())
                return (filtered / total) if total > 0.0 else p
        order = np.argsort(-p)
        sorted_p = p[order]
        csum = np.cumsum(sorted_p)
        keep = csum - sorted_p < top_p
        keep[0] = True
        filtered = np.zeros_like(p)
        filtered[order[keep]] = sorted_p[keep]
        total = float(filtered.sum())
        if total > 0.0:
            p = filtered / total
    return p


def _sample_from_probs(
    probs: np.ndarray,
    rng: np.random.Generator,
    fallback: np.ndarray | None = None,
) -> int:
    total = float(probs.sum())
    if total <= 0.0 or not np.isfinite(total):
        if fallback is not None:
            fb_total = float(fallback.sum())
            if fb_total > 0.0 and np.isfinite(fb_total):
                return int(rng.choice(len(fallback), p=fallback / fb_total))
            return int(np.argmax(fallback))
        return int(np.argmax(probs))
    p = probs / total
    return int(rng.choice(len(p), p=p))


def _sample_single(logits_1d: mx.array, temp: float, top_p: float, rng: np.random.Generator) -> int:
    if temp <= 0.0:
        tok = mx.argmax(logits_1d, axis=-1)
        mx.eval(tok)
        return int(tok.item())
    probs = _logits_to_probs_np(logits_1d, temp, top_p)
    return _sample_from_probs(probs, rng)


class NgramDrafter:
    """Zero-RAM O(1) prompt + generated-suffix n-gram lookup drafter.

    Indexes the most recent occurrence of every 2-, 3-, and 4-gram in the token
    history and drafts up to `num_draft_tokens` continuation tokens on a match.
    On a miss, returns `[]` so the caller runs standard M=1 decode with zero overhead.
    """

    def __init__(self, max_n: int = 4, min_n: int = 3):
        self.max_n = max_n
        self.min_n = min_n
        self.history: list[int] = []
        self._pos_map: dict[tuple[int, ...], int] = {}

    def _index_at(self, follow_idx: int) -> None:
        """Index all n-grams ending immediately before `follow_idx`."""
        for n in range(self.min_n, self.max_n + 1):
            if follow_idx >= n:
                key = tuple(self.history[follow_idx - n : follow_idx])
                self._pos_map[key] = follow_idx

    def seed(self, tokens: list[int]) -> None:
        self.history = list(tokens)
        self._pos_map.clear()
        for idx in range(self.min_n, len(self.history)):
            self._index_at(idx)

    def append(self, tokens: list[int]) -> None:
        for tok in tokens:
            follow_idx = len(self.history)
            self.history.append(int(tok))
            if follow_idx >= self.min_n:
                self._index_at(follow_idx)

    def draft(self, num_draft_tokens: int) -> list[int]:
        h_len = len(self.history)
        if num_draft_tokens <= 0 or h_len < self.min_n:
            return []
        for n in range(min(self.max_n, h_len), self.min_n - 1, -1):
            suffix = tuple(self.history[h_len - n : h_len])
            start = self._pos_map.get(suffix)
            if start is not None and start < h_len:
                end = min(start + num_draft_tokens, h_len)
                if end > start:
                    return self.history[start:end]
        return []


class MtpDrafter:
    """Native GLM-5.3-Flash `layers.45` Multi-Token Prediction drafter."""

    def __init__(self, model: nn.Module):
        self.model = model
        self.mtp_cache = model.make_mtp_cache()
        self._pending_d0_logits: mx.array | None = None
        self._pending_d0_greedy: int | None = None
        self._pending_h: mx.array | None = None

    def init_from_prefill(
        self,
        prompt_tokens: list[int],
        prefill_hidden: mx.array,
        first_token: int,
        *,
        greedy: bool = False,
    ) -> None:
        next_ids = prompt_tokens[1:] + [int(first_token)]
        next_arr = mx.array([next_ids], dtype=mx.int32)
        logits, mtp_h = self.model.mtp_step(
            prefill_hidden, next_arr, mtp_cache=self.mtp_cache, last_only=True
        )
        self._pending_h = mtp_h[:, -1:, :]
        if greedy:
            d0_arr = mx.argmax(logits[0, -1, :], axis=-1)
            mx.eval(d0_arr, self._pending_h)
            self._pending_d0_greedy = int(d0_arr.item())
            self._pending_d0_logits = None
        else:
            self._pending_d0_logits = logits[0, -1, :]
            self._pending_d0_greedy = None
            mx.eval(self._pending_d0_logits, self._pending_h)

    def draft(
        self,
        num_draft_tokens: int,
        temp: float,
        top_p: float,
        rng: np.random.Generator,
    ) -> tuple[list[int], list[np.ndarray] | None]:
        if num_draft_tokens <= 0 or self._pending_h is None:
            return [], None

        draft_tokens: list[int] = []
        draft_probs: list[np.ndarray] | None = [] if temp > 0.0 else None

        if temp <= 0.0:
            if self._pending_d0_greedy is not None:
                d0 = self._pending_d0_greedy
            elif self._pending_d0_logits is not None:
                d0 = int(mx.argmax(self._pending_d0_logits, axis=-1).item())
            else:
                return [], None
        else:
            if self._pending_d0_logits is None:
                return [], None
            p0 = _logits_to_probs_np(self._pending_d0_logits, temp, top_p)
            d0 = _sample_from_probs(p0, rng)
            assert draft_probs is not None
            draft_probs.append(p0)
        draft_tokens.append(d0)

        if num_draft_tokens == 1:
            return draft_tokens, draft_probs

        # Snapshot MLA cache pointers (zero-copy) before speculative MTP chaining
        saved_offset = self.mtp_cache.offset
        saved_state = (self.mtp_cache[0], self.mtp_cache[1], self.mtp_cache[2])

        h = self._pending_h
        prev_tok = d0
        for _ in range(1, num_draft_tokens):
            logits_k, h = self.model.mtp_step(
                h, mx.array([[prev_tok]], dtype=mx.int32), mtp_cache=self.mtp_cache, last_only=True
            )
            l1d = logits_k[0, -1, :]
            if temp <= 0.0:
                tok_arr = mx.argmax(l1d, axis=-1)
                mx.eval(tok_arr, h)
                prev_tok = int(tok_arr.item())
            else:
                pk = _logits_to_probs_np(l1d, temp, top_p)
                prev_tok = _sample_from_probs(pk, rng)
                assert draft_probs is not None
                draft_probs.append(pk)
            draft_tokens.append(prev_tok)

        # Restore MTP cache to exact pre-chain offset (before committing verified main-model states)
        self.mtp_cache.offset = saved_offset
        self.mtp_cache[0] = saved_state[0]
        self.mtp_cache[1] = saved_state[1]
        self.mtp_cache[2] = saved_state[2]
        return draft_tokens, draft_probs

    def on_verified(
        self,
        verify_hidden: mx.array,
        accepted_tokens: list[int],
        next_token: int,
        *,
        greedy: bool = False,
    ) -> None:
        keep_n = len(accepted_tokens) + 1
        h_keep = verify_hidden[:, :keep_n, :]
        next_ids = [int(t) for t in accepted_tokens] + [int(next_token)]
        logits, mtp_h = self.model.mtp_step(
            h_keep, mx.array([next_ids], dtype=mx.int32), mtp_cache=self.mtp_cache, last_only=True
        )
        self._pending_h = mtp_h[:, -1:, :]
        if greedy:
            d0_arr = mx.argmax(logits[0, -1, :], axis=-1)
            mx.eval(d0_arr, self._pending_h)
            self._pending_d0_greedy = int(d0_arr.item())
            self._pending_d0_logits = None
        else:
            self._pending_d0_logits = logits[0, -1, :]
            self._pending_d0_greedy = None
            mx.eval(self._pending_d0_logits, self._pending_h)


class DraftModelDrafter:
    """External smaller draft model drafter (`--draft-model`)."""

    def __init__(self, draft_model: nn.Module):
        self.model = draft_model
        self.cache = make_prompt_cache(draft_model)
        if not _can_rollback_caches(self.cache):
            raise ValueError("Draft model cache does not support speculative rollback")
        self._last_token: int = 0
        self._synced_offset: int = 0

    def init_from_prefill(self, prompt_tokens: list[int], first_token: int) -> None:
        logits = self.model(mx.array([prompt_tokens], dtype=mx.int32), cache=self.cache)
        mx.eval(logits)
        self._last_token = int(first_token)
        self._synced_offset = len(prompt_tokens)

    def draft(
        self,
        num_draft_tokens: int,
        temp: float,
        top_p: float,
        rng: np.random.Generator,
    ) -> tuple[list[int], list[np.ndarray] | None]:
        if num_draft_tokens <= 0:
            return [], None

        draft_tokens: list[int] = []
        draft_probs: list[np.ndarray] | None = [] if temp > 0.0 else None
        tok = self._last_token
        for _ in range(num_draft_tokens):
            logits = self.model(mx.array([[tok]], dtype=mx.int32), cache=self.cache)
            l1d = logits[0, -1, :]
            if temp <= 0.0:
                mx.eval(l1d)
                tok = int(mx.argmax(l1d, axis=-1).item())
            else:
                pk = _logits_to_probs_np(l1d, temp, top_p)
                tok = _sample_from_probs(pk, rng)
                assert draft_probs is not None
                draft_probs.append(pk)
            draft_tokens.append(tok)
        return draft_tokens, draft_probs

    def on_verified(
        self,
        num_drafted: int,
        accepted_tokens: list[int],
        next_token: int,
    ) -> None:
        if num_drafted == 0:
            logits = self.model(mx.array([[self._last_token]], dtype=mx.int32), cache=self.cache)
            mx.eval(logits)
            self._last_token = int(next_token)
            return
        # Draft cache advanced by `num_drafted` tokens: [prev_last_token, d_0, ..., d_{K-2}].
        # We want it synced to [prev_last_token, d_0, ..., d_{a-1}] (length `a + 1`).
        keep_n = len(accepted_tokens) + 1
        if keep_n < num_drafted:
            commit_verify(self.cache, keep_steps=keep_n, total_steps=num_drafted)
        elif keep_n > num_drafted:
            # All K draft tokens accepted: advance draft cache by d_{K-1}
            extra = accepted_tokens[-1]
            logits = self.model(mx.array([[extra]], dtype=mx.int32), cache=self.cache)
            mx.eval(logits)
        self._last_token = int(next_token)


def _verify_draft(
    verify_logits: mx.array,
    draft_tokens: list[int],
    draft_probs: list[np.ndarray] | None,
    *,
    temp: float,
    top_p: float,
    rng: np.random.Generator,
) -> tuple[list[int], int]:
    """Exact greedy or Leviathan/Chen rejection-sampling verification.

    `verify_logits` has shape `(K + 1, V)` for inputs `[last_tok, d_0, ..., d_{K-1}]`.
    Returns `(accepted_draft_tokens, next_token)`.
    """
    k = len(draft_tokens)
    if temp <= 0.0:
        argmaxes = mx.argmax(verify_logits, axis=-1)
        mx.eval(argmaxes)
        t_ids = argmaxes.tolist()
        accepted: list[int] = []
        for i in range(k):
            if int(t_ids[i]) == draft_tokens[i]:
                accepted.append(draft_tokens[i])
            else:
                return accepted, int(t_ids[i])
        return accepted, int(t_ids[k])

    # Stochastic lossless rejection sampling
    accepted = []
    for i in range(k):
        p_t = _logits_to_probs_np(verify_logits[i], temp, top_p)
        d_i = draft_tokens[i]
        if draft_probs is None:
            # Point-mass deterministic draft (N-gram): q(d_i) = 1
            if float(rng.random()) < float(p_t[d_i]):
                accepted.append(d_i)
            else:
                residual = p_t.copy()
                residual[d_i] = 0.0
                return accepted, _sample_from_probs(residual, rng, fallback=p_t)
        else:
            q_i = draft_probs[i]
            denom = max(float(q_i[d_i]), 1e-12)
            accept_prob = min(1.0, float(p_t[d_i]) / denom)
            if float(rng.random()) < accept_prob:
                accepted.append(d_i)
            else:
                residual = np.maximum(p_t - q_i, 0.0)
                return accepted, _sample_from_probs(residual, rng, fallback=p_t)

    # All K draft tokens accepted -> sample bonus token from verify_logits[k]
    p_bonus = _logits_to_probs_np(verify_logits[k], temp, top_p)
    return accepted, _sample_from_probs(p_bonus, rng)


def resolve_speculative_mode(
    model: nn.Module,
    mode: str = "auto",
    draft_model: nn.Module | None = None,
) -> str:
    """Resolve `auto` into concrete speculative mode (`draft`, `mtp`, `ngram`, or `none`)."""
    m = mode.lower().strip()
    if m == "none":
        return "none"
    if m == "auto":
        if draft_model is not None:
            return "draft"
        if getattr(model, "has_mtp", False):
            return "mtp"
        return "ngram"
    if m == "mtp" and not getattr(model, "has_mtp", False):
        raise ValueError(
            "Requested `--speculative mtp`, but this checkpoint does not contain native "
            "MTP (`layers.<N>`) weights. Use `--speculative auto` or `--speculative ngram`."
        )
    if m == "draft" and draft_model is None:
        raise ValueError("Requested `--speculative draft`, but no `--draft-model` was provided.")
    if m not in ("mtp", "ngram", "draft"):
        raise ValueError(f"Unsupported speculative mode: {mode!r} (expected none, auto, ngram, mtp, draft)")
    return m


def stream_generate_speculative(
    model: nn.Module,
    tokenizer: Any,
    prompt: str | list[int],
    *,
    max_tokens: int = 256,
    temp: float = 0.0,
    top_p: float = 0.95,
    mode: str = "auto",
    num_draft_tokens: int = 3,
    draft_model: nn.Module | None = None,
    seed: int | None = None,
    prefix_cache: PrefixCacheState | None = None,
) -> Iterator[SpeculativeResponse]:
    """Stream tokens using lossless speculative decoding with Multi-Row EXL3 Metal GEMV."""
    resolved_mode = resolve_speculative_mode(model, mode=mode, draft_model=draft_model)
    if resolved_mode == "none":
        raise ValueError("stream_generate_speculative called with mode='none'")
    if max_tokens <= 0:
        return

    if isinstance(prompt, str):
        bos = getattr(tokenizer, "bos_token", None)
        add_special = bos is None or not prompt.startswith(bos)
        try:
            prompt_tokens = tokenizer.encode(prompt, add_special_tokens=add_special)
        except TypeError:
            prompt_tokens = tokenizer.encode(prompt)
    else:
        prompt_tokens = [int(t) for t in prompt]
    if not prompt_tokens:
        raise ValueError("Prompt must contain at least one token")

    use_mtp = resolved_mode == "mtp"
    prompt_len = len(prompt_tokens)
    reused_prefix = 0
    mtp_drafter: MtpDrafter | None = None

    if prefix_cache is not None and prefix_cache.caches is not None:
        n_cached = len(prefix_cache.tokens)
        can_reuse = (
            n_cached > 0
            and prompt_len > n_cached
            and prompt_tokens[:n_cached] == prefix_cache.tokens
            and (
                not use_mtp
                or (
                    prefix_cache.mtp_cache is not None
                    and prefix_cache.mtp_last_next_tok == prompt_tokens[n_cached]
                )
            )
        )
        if can_reuse:
            caches = prefix_cache.caches
            if use_mtp:
                mtp_drafter = MtpDrafter(model)
                mtp_drafter.mtp_cache = prefix_cache.mtp_cache
            reused_prefix = n_cached
            prefix_cache.clear()
        else:
            prefix_cache.clear()
            if hasattr(mx, "clear_cache"):
                mx.clear_cache()
            caches = make_prompt_cache(model)
    else:
        caches = make_prompt_cache(model)

    if use_mtp and mtp_drafter is None:
        mtp_drafter = MtpDrafter(model)

    if not _can_rollback_caches(caches):
        raise ValueError(
            f"Model '{type(model).__name__}' cache does not support speculative rollback"
        )

    eos_ids: set[int] = set()
    if hasattr(tokenizer, "eos_token_ids") and tokenizer.eos_token_ids:
        eos_ids = {int(t) for t in tokenizer.eos_token_ids}
    elif getattr(tokenizer, "eos_token_id", None) is not None:
        eos_ids = {int(tokenizer.eos_token_id)}

    detokenizer = tokenizer.detokenizer
    detokenizer.reset()
    rng = np.random.default_rng(seed)

    if hasattr(mx, "reset_peak_memory"):
        mx.reset_peak_memory()

    # 1. Chunked Prefill (reuses exact prefix cache when available; keeps memory bounded on long context)
    t_pre_start = time.perf_counter()
    is_greedy = temp <= 0.0
    prefill_step_size = 1024

    pos = reused_prefix
    while pos < prompt_len:
        end = min(pos + prefill_step_size, prompt_len)
        chunk_ids = prompt_tokens[pos:end]
        chunk_arr = mx.array([chunk_ids], dtype=mx.int32)
        is_final_chunk = end == prompt_len
        if use_mtp:
            assert mtp_drafter is not None
            if is_final_chunk:
                logits, chunk_hidden = model.forward_with_hidden(chunk_arr, cache=caches)
                last_logits = logits[0, -1, :]
                if is_greedy:
                    first_arr = mx.argmax(last_logits, axis=-1)
                    mx.eval(first_arr, chunk_hidden)
                    first_token = int(first_arr.item())
                else:
                    mx.eval(last_logits, chunk_hidden)
                    first_token = _sample_single(last_logits, temp, top_p, rng)
                mtp_next_ids = prompt_tokens[pos + 1 : end] + [first_token]
                # Feed final chunk hidden + next tokens into MTP cache
                next_arr = mx.array([mtp_next_ids], dtype=mx.int32)
                m_logits, mtp_h = model.mtp_step(
                    chunk_hidden, next_arr, mtp_cache=mtp_drafter.mtp_cache, last_only=True
                )
                mtp_drafter._pending_h = mtp_h[:, -1:, :]
                if is_greedy:
                    d0_arr = mx.argmax(m_logits[0, -1, :], axis=-1)
                    mx.eval(d0_arr, mtp_drafter._pending_h)
                    mtp_drafter._pending_d0_greedy = int(d0_arr.item())
                    mtp_drafter._pending_d0_logits = None
                else:
                    mtp_drafter._pending_d0_logits = m_logits[0, -1, :]
                    mtp_drafter._pending_d0_greedy = None
                    mx.eval(mtp_drafter._pending_d0_logits, mtp_drafter._pending_h)
            else:
                # Intermediate chunk: advance both main cache and MTP cache without lm_head!
                chunk_hidden = model.model.language_model(chunk_arr, cache=caches)
                mtp_next_ids = prompt_tokens[pos + 1 : end + 1]
                next_embeds = model.model.language_model.embed_tokens(
                    mx.array([mtp_next_ids], dtype=mx.int32)
                ).astype(chunk_hidden.dtype)
                _mh, _mn = model.mtp(chunk_hidden, next_embeds, cache=mtp_drafter.mtp_cache)
                mx.eval(chunk_hidden, _mn)
        else:
            if is_final_chunk:
                logits = model(chunk_arr, cache=caches)
                last_logits = logits[0, -1, :]
                if is_greedy:
                    first_arr = mx.argmax(last_logits, axis=-1)
                    mx.eval(first_arr)
                    first_token = int(first_arr.item())
                else:
                    mx.eval(last_logits)
                    first_token = _sample_single(last_logits, temp, top_p, rng)
            else:
                _h = model.model.language_model(chunk_arr, cache=caches) if hasattr(model, "model") and hasattr(model.model, "language_model") else model(chunk_arr, cache=caches)
                mx.eval(_h)
        pos = end

    t_pre_end = time.perf_counter()
    prompt_tps = prompt_len / max(t_pre_end - t_pre_start, 1e-6)

    # 2. Initialize non-MTP drafters (MTP drafter was already synced during chunked prefill)
    ngram_drafter: NgramDrafter | None = None
    ext_drafter: DraftModelDrafter | None = None

    if resolved_mode == "ngram":
        ngram_drafter = NgramDrafter()
        ngram_drafter.seed(prompt_tokens)
        ngram_drafter.append([first_token])
    elif resolved_mode == "draft":
        assert draft_model is not None
        ext_drafter = DraftModelDrafter(draft_model)
        ext_drafter.init_from_prefill(prompt_tokens, first_token)

    def _peak_gb() -> float:
        return (mx.get_peak_memory() / 1e9) if hasattr(mx, "get_peak_memory") else 0.0

    def _save_prefix_state(next_tok_for_mtp: int) -> None:
        if prefix_cache is None:
            return
        prefix_cache.tokens = list(cached_tokens_so_far)
        prefix_cache.caches = caches
        prefix_cache.mtp_cache = mtp_drafter.mtp_cache if mtp_drafter is not None else None
        prefix_cache.mtp_last_next_tok = int(next_tok_for_mtp)

    cached_tokens_so_far: list[int] = list(prompt_tokens)

    # Emit first token (sampled from prefill)
    gen_start = time.perf_counter()
    gen_count = 1
    accepted_total = 0
    drafted_total = 0

    if first_token in eos_ids:
        detokenizer.finalize()
        _save_prefix_state(first_token)
        yield SpeculativeResponse(
            text=detokenizer.last_segment,
            token=first_token,
            prompt_tokens=prompt_len,
            prompt_tps=prompt_tps,
            generation_tokens=gen_count,
            generation_tps=gen_count / max(time.perf_counter() - gen_start, 1e-6),
            peak_memory=_peak_gb(),
            finish_reason="stop",
            accepted_draft_tokens=0,
            total_draft_tokens=0,
        )
        return

    detokenizer.add_token(first_token)
    is_last = gen_count >= max_tokens
    if is_last:
        detokenizer.finalize()
        _save_prefix_state(first_token)
    yield SpeculativeResponse(
        text=detokenizer.last_segment,
        token=first_token,
        prompt_tokens=prompt_len,
        prompt_tps=prompt_tps,
        generation_tokens=gen_count,
        generation_tps=gen_count / max(time.perf_counter() - gen_start, 1e-6),
        peak_memory=_peak_gb(),
        finish_reason="length" if is_last else None,
        accepted_draft_tokens=0,
        total_draft_tokens=0,
    )
    if is_last:
        return

    # 3. Speculative decode loop
    last_token = first_token
    while gen_count < max_tokens:
        remaining = max_tokens - gen_count
        # Cap draft length so verify batch never exceeds remaining budget (and stays in M=2..4 sweet spot)
        k_req = min(num_draft_tokens, max(0, remaining - 1))

        draft_tokens: list[int] = []
        draft_probs: list[np.ndarray] | None = None
        if k_req > 0:
            if ngram_drafter is not None:
                draft_tokens = ngram_drafter.draft(k_req)
            elif mtp_drafter is not None:
                draft_tokens, draft_probs = mtp_drafter.draft(k_req, temp, top_p, rng)
            elif ext_drafter is not None:
                draft_tokens, draft_probs = ext_drafter.draft(k_req, temp, top_p, rng)

        if not draft_tokens:
            # Zero-overhead standard M=1 fallback on drafter miss
            inp = mx.array([[last_token]], dtype=mx.int32)
            if use_mtp:
                logits, h_step = model.forward_with_hidden(inp, cache=caches)
                l1d = logits[0, -1, :]
                mx.eval(l1d, h_step)
            else:
                logits = model(inp, cache=caches)
                l1d = logits[0, -1, :]
                mx.eval(l1d)
                h_step = None

            next_token = _sample_single(l1d, temp, top_p, rng)
            emitted = [next_token]
            cached_tokens_so_far.append(last_token)
            if ngram_drafter is not None:
                ngram_drafter.append(emitted)
            elif mtp_drafter is not None and h_step is not None:
                mtp_drafter.on_verified(h_step, [], next_token, greedy=is_greedy)
            elif ext_drafter is not None:
                ext_drafter.on_verified(0, [], next_token)
        else:
            # Multi-token speculative verification pass (M = len(draft_tokens) + 1)
            k = len(draft_tokens)
            drafted_total += k
            verify_ids = [last_token] + draft_tokens
            verify_arr = mx.array([verify_ids], dtype=mx.int32)

            begin_verify(caches)
            if use_mtp:
                v_logits, v_hidden = model.forward_with_hidden(verify_arr, cache=caches)
            else:
                v_logits = model(verify_arr, cache=caches)
                v_hidden = None

            if is_greedy:
                v_argmax = mx.argmax(v_logits[0], axis=-1)
                if v_hidden is not None:
                    mx.eval(v_argmax, v_hidden)
                else:
                    mx.eval(v_argmax)
                t_ids = v_argmax.tolist()
                accepted = []
                next_token = int(t_ids[k])
                for i in range(k):
                    if int(t_ids[i]) == draft_tokens[i]:
                        accepted.append(draft_tokens[i])
                    else:
                        next_token = int(t_ids[i])
                        break
            else:
                if v_hidden is not None:
                    mx.eval(v_logits, v_hidden)
                else:
                    mx.eval(v_logits)
                accepted, next_token = _verify_draft(
                    v_logits[0],
                    draft_tokens,
                    draft_probs,
                    temp=temp,
                    top_p=top_p,
                    rng=rng,
                )
            # If an accepted draft token is already EOS, truncate before commit so we never
            # commit post-EOS bonus tokens and always preserve an exact multi-turn prefix cache!
            for eos_i, acc_tok in enumerate(accepted):
                if acc_tok in eos_ids:
                    accepted = accepted[:eos_i]
                    next_token = acc_tok
                    break

            accepted_total += len(accepted)
            keep_steps = len(accepted) + 1
            commit_verify(caches, keep_steps=keep_steps, total_steps=k + 1)

            emitted = accepted + [next_token]
            cached_tokens_so_far.append(last_token)
            cached_tokens_so_far.extend(accepted)
            if ngram_drafter is not None:
                ngram_drafter.append(emitted)
            elif mtp_drafter is not None and v_hidden is not None:
                mtp_drafter.on_verified(v_hidden, accepted, next_token, greedy=is_greedy)
            elif ext_drafter is not None:
                ext_drafter.on_verified(k, accepted, next_token)

        # Stream emitted tokens, stopping cleanly on EOS or max_tokens
        for e_idx, tok in enumerate(emitted):
            gen_count += 1
            elapsed = max(time.perf_counter() - gen_start, 1e-6)
            at_step_end = e_idx == len(emitted) - 1
            if tok in eos_ids:
                detokenizer.finalize()
                if at_step_end:
                    _save_prefix_state(tok)
                yield SpeculativeResponse(
                    text=detokenizer.last_segment,
                    token=tok,
                    prompt_tokens=prompt_len,
                    prompt_tps=prompt_tps,
                    generation_tokens=gen_count,
                    generation_tps=gen_count / elapsed,
                    peak_memory=_peak_gb(),
                    finish_reason="stop",
                    accepted_draft_tokens=accepted_total,
                    total_draft_tokens=drafted_total,
                )
                return

            detokenizer.add_token(tok)
            done = gen_count >= max_tokens
            if done:
                detokenizer.finalize()
                if at_step_end:
                    _save_prefix_state(tok)
            yield SpeculativeResponse(
                text=detokenizer.last_segment,
                token=tok,
                prompt_tokens=prompt_len,
                prompt_tps=prompt_tps,
                generation_tokens=gen_count,
                generation_tps=gen_count / elapsed,
                peak_memory=_peak_gb(),
                finish_reason="length" if done else None,
                accepted_draft_tokens=accepted_total,
                total_draft_tokens=drafted_total,
            )
            if done:
                return

        last_token = emitted[-1]
