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


class _SparseProbs:
    """Compact exact sparse probability distribution (`len <= 257` vs `248,320` dense vocab).

    Eliminates 1 MB GPU->CPU transfers, CPU `np.argpartition` over 248K floats, and
    248K-element `rng.choice` cumsums on every `temp > 0` speculative step while preserving
    100% mathematically identical lossless rejection sampling.
    """

    __slots__ = ("ids", "probs", "_map")

    def __init__(self, ids: np.ndarray, probs: np.ndarray):
        self.ids = ids.astype(np.int64, copy=False)
        self.probs = probs.astype(np.float32, copy=False)
        self._map: dict[int, float] | None = None

    def prob_of(self, token_id: int) -> float:
        m = self._map
        if m is None:
            m = {int(t): float(p) for t, p in zip(self.ids.tolist(), self.probs.tolist())}
            self._map = m
        return m.get(int(token_id), 0.0)

    def sample(self, rng: np.random.Generator) -> int:
        p = self.probs
        s = float(p.sum())
        if s <= 0.0 or not np.isfinite(s):
            return int(self.ids[int(np.argmax(p))])
        if len(p) == 1:
            return int(self.ids[0])
        u = float(rng.random()) * s
        acc = 0.0
        for i in range(len(p) - 1):
            acc += float(p[i])
            if u < acc:
                return int(self.ids[i])
        return int(self.ids[-1])


def _gpu_topk_prepare(
    logits: mx.array,
    temp: float,
    top_p: float,
    top_k: int | None = None,
) -> tuple[str, mx.array, mx.array] | None:
    """Build lazy GPU-side top-K extraction ops for `(V,)` or `(M, V)` logits.

    Returns `(mode, top_idx, top_vals)` where `mode` is:
      - `'topk'`: `top_vals` are raw fp32 logits for exact `top_k` (no full-vocab softmax needed!).
      - `'topp'`: `top_vals` are exact log-probs (`scaled - logsumexp`) for top-257 candidates.
      - `None`: full vocab needed (`top_k` unset and `top_p >= 1.0`).
    """
    v = int(logits.shape[-1])
    tk = int(top_k) if (top_k is not None and top_k > 0) else 0
    if 0 < tk < v:
        f32 = logits.astype(mx.float32)
        idx = mx.argpartition(-f32, kth=tk, axis=-1)[..., :tk].astype(mx.int32)
        vals = mx.take_along_axis(f32, idx, axis=-1)
        return ("topk", idx, vals)
    if 0.0 < top_p < 1.0 and v > 257:
        k_fast = 256
        scaled = logits.astype(mx.float32) / float(temp)
        lse = mx.logsumexp(scaled, axis=-1, keepdims=True)
        idx = mx.argpartition(-scaled, kth=k_fast, axis=-1)[..., : k_fast + 1].astype(mx.int32)
        logp = mx.take_along_axis(scaled, idx, axis=-1) - lse
        return ("topp", idx, logp)
    return None


def _finish_sparse_probs_row(
    mode: str,
    idx_row: np.ndarray,
    vals_row: np.ndarray,
    temp: float,
    top_p: float,
) -> _SparseProbs | None:
    """Convert one evaluated GPU top-K row (<=257 entries) into an exact `_SparseProbs` on CPU."""
    if mode == "topk":
        scaled = vals_row.astype(np.float32) / float(temp)
        scaled = scaled - float(np.max(scaled))
        ex = np.exp(scaled)
        total = float(ex.sum())
        probs = (ex / total) if (total > 0.0 and np.isfinite(total)) else np.full_like(ex, 1.0 / len(ex))
        if 0.0 < top_p < 1.0:
            order = np.argsort(-probs)
            idx_row = idx_row[order]
            probs = probs[order]
            csum = np.cumsum(probs)
            keep = csum - probs < top_p
            keep[0] = True
            idx_row = idx_row[keep]
            probs = probs[keep]
            s = float(probs.sum())
            if s > 0.0:
                probs = probs / s
        return _SparseProbs(idx_row, probs)

    # mode == "topp": vals_row are exact log-probabilities
    probs = np.exp(vals_row.astype(np.float32))
    if float(probs.sum()) < top_p:
        return None  # ultra-flat distribution -> caller falls back to full vocab
    order = np.argsort(-probs)
    idx_row = idx_row[order]
    probs = probs[order]
    csum = np.cumsum(probs)
    keep = csum - probs < top_p
    keep[0] = True
    idx_row = idx_row[keep]
    probs = probs[keep]
    s = float(probs.sum())
    if s > 0.0:
        probs = probs / s
    return _SparseProbs(idx_row, probs)


def _sparse_from_cand64(
    ids64: np.ndarray,
    scores64: np.ndarray,
    temp: float,
    top_p: float,
    top_k: int | None = None,
) -> _SparseProbs:
    """Convert 64 exact-6bit rescored `(ids, logits)` into an exact `_SparseProbs` in ~3us."""
    order = np.argsort(-scores64)
    tk = int(top_k) if (top_k is not None and top_k > 0) else 0
    if 0 < tk < len(order):
        order = order[:tk]
    ids = ids64[order]
    vals = scores64[order].astype(np.float32)
    scaled = vals / float(temp)
    scaled = scaled - float(np.max(scaled))
    ex = np.exp(scaled)
    total = float(ex.sum())
    probs = (ex / total) if (total > 0.0 and np.isfinite(total)) else np.full_like(ex, 1.0 / len(ex))
    if 0.0 < top_p < 1.0:
        csum = np.cumsum(probs)
        keep = csum - probs < top_p
        keep[0] = True
        ids = ids[keep]
        probs = probs[keep]
        s = float(probs.sum())
        if s > 0.0:
            probs = probs / s
    return _SparseProbs(ids, probs)


def _logits_to_dist(
    logits_1d: mx.array, temp: float, top_p: float, top_k: int | None = None
) -> _SparseProbs | np.ndarray:
    """Fast GPU-extracted `_SparseProbs` (160B transfer) with exact dense fallback."""
    prep = _gpu_topk_prepare(logits_1d, temp, top_p, top_k=top_k)
    if prep is not None:
        mode, idx_mx, vals_mx = prep
        mx.eval(idx_mx, vals_mx)
        sp = _finish_sparse_probs_row(
            mode,
            np.asarray(idx_mx, dtype=np.int64),
            np.asarray(vals_mx, dtype=np.float32),
            temp,
            top_p,
        )
        if sp is not None:
            return sp
    return _logits_to_probs_np(logits_1d, temp, top_p, top_k=top_k)


def _logits_to_probs_np(
    logits_1d: mx.array, temp: float, top_p: float, top_k: int | None = None
) -> np.ndarray:
    """Convert 1D logits `(V,)` to a float32 probability vector with fast temperature + top-k + top-p."""
    scaled = logits_1d.astype(mx.float32) / float(temp)
    probs = mx.softmax(scaled, axis=-1)
    mx.eval(probs)
    p = np.array(probs, dtype=np.float32)
    tk = int(top_k) if (top_k is not None and top_k > 0) else 0
    if 0 < tk < len(p):
        idx = np.argpartition(-p, tk)[:tk]
        vals = p[idx]
        if 0.0 < top_p < 1.0:
            sub_order = np.argsort(-vals)
            idx = idx[sub_order]
            vals = vals[sub_order]
            total_k = float(vals.sum())
            if total_k > 0.0:
                vals_norm = vals / total_k
                csum = np.cumsum(vals_norm)
                keep = csum - vals_norm < top_p
                keep[0] = True
                idx = idx[keep]
                vals = vals[keep]
        filtered = np.zeros_like(p)
        filtered[idx] = vals
        total = float(filtered.sum())
        return (filtered / total) if total > 0.0 else p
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
    probs: np.ndarray | _SparseProbs,
    rng: np.random.Generator,
    fallback: np.ndarray | _SparseProbs | None = None,
) -> int:
    if isinstance(probs, _SparseProbs):
        return probs.sample(rng)
    total = float(probs.sum())
    if total <= 0.0 or not np.isfinite(total):
        if fallback is not None:
            if isinstance(fallback, _SparseProbs):
                return fallback.sample(rng)
            fb_total = float(fallback.sum())
            if fb_total > 0.0 and np.isfinite(fb_total):
                return int(rng.choice(len(fallback), p=fallback / fb_total))
            return int(np.argmax(fallback))
        return int(np.argmax(probs))
    p = probs / total
    return int(rng.choice(len(p), p=p))


def _sample_single(
    logits_1d: mx.array, temp: float, top_p: float, rng: np.random.Generator, top_k: int | None = None
) -> int:
    if temp <= 0.0:
        tok = mx.argmax(logits_1d, axis=-1)
        mx.eval(tok)
        return int(tok.item())
    dist = _logits_to_dist(logits_1d, temp, top_p, top_k=top_k)
    return _sample_from_probs(dist, rng)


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


class ContextCopyIndex:
    """O(1) 3-gram suffix lookup over prompt + generated tokens for zero-cost speculative bursts."""

    def __init__(self, max_positions_per_key: int = 8):
        self._max_pos = max_positions_per_key
        self._pos: dict[tuple[int, int, int], list[int]] = {}
        self._indexed_len = 0

    def update(self, history: list[int]) -> None:
        n = len(history)
        start = max(3, self._indexed_len)
        for i in range(start, n):
            key = (history[i - 3], history[i - 2], history[i - 1])
            lst = self._pos.get(key)
            if lst is None:
                self._pos[key] = [i]
            else:
                lst.append(i)
                if len(lst) > self._max_pos:
                    del lst[0]
        self._indexed_len = n

    def propose(
        self,
        history: list[int],
        *,
        max_draft: int = 7,
        d0_hint: int | None = None,
        min_agree: int = 5,
        min_verbatim: int = 6,
    ) -> list[int]:
        n = len(history)
        if n < 4 or max_draft < 2:
            return []
        key = (history[n - 3], history[n - 2], history[n - 1])
        positions = self._pos.get(key)
        if not positions:
            return []

        # Trigger ONLY on high-precision matches so we never waste M=6..8 verify rows on false positives:
        # (a) >=min_agree-gram match where MTP d0 agrees with cand0, OR (b) >=min_verbatim-gram verbatim match!
        best_cand: list[int] = []
        best_score = 0
        for pos in reversed(positions):
            if pos >= n - 1:
                continue
            end = min(pos + max_draft, n - 1)
            cand_len = end - pos
            if cand_len < 2:
                continue
            cand0 = history[pos]
            mlen = 3
            p_back = pos - 4
            h_back = n - 4
            while p_back >= 0 and h_back >= 0 and mlen < 12 and history[p_back] == history[h_back]:
                mlen += 1
                p_back -= 1
                h_back -= 1
            agrees = d0_hint is not None and cand0 == d0_hint
            if (agrees and mlen >= min_agree) or mlen >= min_verbatim:
                score = mlen * 16 + cand_len + (64 if agrees else 0)
                if score > best_score:
                    best_score = score
                    best_cand = history[pos:end]
        return best_cand


class MtpDrafter:
    """Native Qwen4 / GLM Multi-Token Prediction drafter."""

    def __init__(self, model: nn.Module):
        self.model = model
        self.mtp_cache = model.make_mtp_cache()
        self._pending_d0_logits: mx.array | None = None
        self._pending_d0_dist: _SparseProbs | None = None
        self._pending_d0_greedy: int | None = None
        self._pending_h: mx.array | None = None
        self._pre_drafted: list[int] | None = None
        # Drafter-only auto-expanding coarse vocab cap (target verify is always 100% full-vocab!).
        # Starts at 98,304 (covers English/code/JSON/math) and auto-expands to full vocab on the
        # first non-special token >= 98,304 (e.g. CJK/Cyrillic/Arabic).
        coarse = getattr(model, "mtp_lm_head", None)
        v_size = int(coarse.weight.shape[0]) if (coarse is not None and hasattr(coarse, "weight")) else 0
        self._vocab_cap: int | None = 98304 if (v_size > 98304 and hasattr(model, "mtp_step_greedy")) else None

    def _check_vocab_cap(self, tokens: list[int]) -> None:
        cap = self._vocab_cap
        if cap is None:
            return
        for t in tokens:
            if cap <= t < 248000:
                self._vocab_cap = None
                return

    def init_from_prefill(
        self,
        prompt_tokens: list[int],
        prefill_hidden: mx.array,
        first_token: int,
        *,
        greedy: bool = False,
    ) -> None:
        self._check_vocab_cap(prompt_tokens)
        self._check_vocab_cap([int(first_token)])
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
        *,
        top_k: int | None = None,
    ) -> tuple[list[int], list[np.ndarray | _SparseProbs] | None]:
        if num_draft_tokens <= 0 or self._pending_h is None:
            return [], None

        draft_tokens: list[int] = []
        draft_probs: list[np.ndarray | _SparseProbs] | None = [] if temp > 0.0 else None

        if temp <= 0.0:
            if self._pending_d0_greedy is not None:
                d0 = self._pending_d0_greedy
            elif self._pending_d0_logits is not None:
                d0 = int(mx.argmax(self._pending_d0_logits, axis=-1).item())
            else:
                return [], None
        else:
            if self._pending_d0_dist is not None:
                p0: _SparseProbs | np.ndarray = self._pending_d0_dist
            elif self._pending_d0_logits is not None:
                p0 = _logits_to_dist(self._pending_d0_logits, temp, top_p, top_k=top_k)
            else:
                return [], None
            d0 = _sample_from_probs(p0, rng)
            assert draft_probs is not None
            draft_probs.append(p0)
        draft_tokens.append(d0)

        if num_draft_tokens == 1:
            return draft_tokens, draft_probs

        # Confidence-gated K for stochastic MTP: when d0's own draft prob is low (< 0.40),
        # accepting both d0 and d1 is rare, so stop at K=1 to skip the 2nd MTP step & M=3 verify!
        if (
            temp > 0.0
            and num_draft_tokens >= 2
            and draft_probs
            and _dist_prob_of(draft_probs[0], d0) < 0.40
        ):
            return draft_tokens, draft_probs

        # Snapshot MTP cache pointers (zero-copy) before speculative MTP chaining
        if hasattr(self.mtp_cache, "snapshot"):
            saved_snap = self.mtp_cache.snapshot()
        else:
            saved_snap = (self.mtp_cache.offset, self.mtp_cache[0], self.mtp_cache[1], self.mtp_cache[2])

        if temp <= 0.0:
            # Zero-sync greedy batch chaining: run all K-1 MTP steps inside ONE GPU graph!
            tok_arrs: list[mx.array] = []
            h = self._pending_h
            prev_arr = mx.array([[d0]], dtype=mx.int32)
            for _ in range(1, num_draft_tokens):
                logits_k, h = self.model.mtp_step(
                    h, prev_arr, mtp_cache=self.mtp_cache, last_only=True
                )
                tok_k = mx.argmax(logits_k[0, -1, :], axis=-1).astype(mx.int32)
                tok_arrs.append(tok_k)
                prev_arr = tok_k.reshape(1, 1)
            stacked = mx.stack(tok_arrs)
            mx.eval(stacked)
            draft_tokens.extend(int(t) for t in np.asarray(stacked, dtype=np.int64).ravel().tolist())
        else:
            h = self._pending_h
            prev_tok = d0
            has_topk64 = hasattr(self.model, "mtp_step_topk64")
            for _ in range(1, num_draft_tokens):
                next_arr = mx.array([[prev_tok]], dtype=mx.int32)
                res64 = (
                    self.model.mtp_step_topk64(h, next_arr, mtp_cache=self.mtp_cache)
                    if has_topk64
                    else None
                )
                if res64 is not None:
                    top_ids, q6_scores, h = res64
                    mx.eval(top_ids, q6_scores, h)
                    pk: _SparseProbs | np.ndarray = _sparse_from_cand64(
                        np.asarray(top_ids, dtype=np.int64),
                        np.asarray(q6_scores, dtype=np.float32),
                        temp,
                        top_p,
                        top_k=top_k,
                    )
                else:
                    logits_k, h = self.model.mtp_step(
                        h, next_arr, mtp_cache=self.mtp_cache, last_only=True
                    )
                    l1d = logits_k[0, -1, :]
                    pk = _logits_to_dist(l1d, temp, top_p, top_k=top_k)
                prev_tok = _sample_from_probs(pk, rng)
                assert draft_probs is not None
                draft_probs.append(pk)
                draft_tokens.append(prev_tok)

        # Restore MTP cache to exact pre-chain offset (before committing verified main-model states)
        if hasattr(self.mtp_cache, "restore"):
            self.mtp_cache.restore(saved_snap)
        else:
            self.mtp_cache.offset = saved_snap[0]
            self.mtp_cache[0] = saved_snap[1]
            self.mtp_cache[1] = saved_snap[2]
            self.mtp_cache[2] = saved_snap[3]
        return draft_tokens, draft_probs

    def on_verified_advance_only(
        self,
        verify_hidden: mx.array,
        accepted_tokens: list[int],
        next_token: int,
        pre_drafted: list[int],
    ) -> None:
        """Advance MTP KV cache without running lm_head/step-2 (used on verbatim >=6-gram CC hits)."""
        keep_n = len(accepted_tokens) + 1
        h_keep = verify_hidden[:, :keep_n, :]
        next_ids = [int(t) for t in accepted_tokens] + [int(next_token)]
        self._check_vocab_cap(next_ids)
        next_arr = mx.array([next_ids], dtype=mx.int32)
        if hasattr(self.model, "mtp_advance_only"):
            mtp_h = self.model.mtp_advance_only(h_keep, next_arr, mtp_cache=self.mtp_cache)
        else:
            _, mtp_h = self.model.mtp_step(h_keep, next_arr, mtp_cache=self.mtp_cache, last_only=True)
        h_last = mtp_h[:, -1:, :]
        mx.async_eval(h_last)
        self._pending_h = h_last
        self._pending_d0_greedy = None
        self._pending_d0_logits = None
        self._pre_drafted = pre_drafted

    def on_verified_and_draft_greedy(
        self,
        verify_hidden: mx.array,
        accepted_tokens: list[int],
        next_token: int,
        k_next: int,
        *,
        cc_index: "ContextCopyIndex | None" = None,
        history_with_next: list[int] | None = None,
        max_cc_draft: int = 7,
        adaptive: bool = True,
    ) -> None:
        keep_n = len(accepted_tokens) + 1
        h_keep = verify_hidden[:, :keep_n, :]
        next_ids = [int(t) for t in accepted_tokens] + [int(next_token)]
        self._check_vocab_cap(next_ids)
        has_greedy = hasattr(self.model, "mtp_step_greedy")
        if has_greedy and not adaptive:
            d0_arr, mtp_h = self.model.mtp_step_greedy(
                h_keep,
                mx.array([next_ids], dtype=mx.int32),
                mtp_cache=self.mtp_cache,
                vocab_cap=self._vocab_cap,
            )
            h_last = mtp_h[:, -1:, :]
            l0 = None
        else:
            logits, mtp_h = self.model.mtp_step(
                h_keep, mx.array([next_ids], dtype=mx.int32), mtp_cache=self.mtp_cache, last_only=True
            )
            h_last = mtp_h[:, -1:, :]
            l0 = logits[0, -1, :]
            d0_arr = mx.argmax(l0, axis=-1).astype(mx.int32)

        if adaptive and k_next >= 1 and l0 is not None:
            # Compute top-1 probability p0 on GPU (1 vector op) to gate depth + verify ContextCopy
            l0_f32 = l0.astype(mx.float32)
            p0_arr = mx.exp(mx.max(l0_f32) - mx.logsumexp(l0_f32))
            mx.eval(d0_arr, p0_arr, h_last)
            d0 = int(np.asarray(d0_arr).item())
            p0 = float(np.asarray(p0_arr).item())
            self._pending_h = h_last
            self._pending_d0_greedy = d0
            self._pending_d0_logits = None

            # 1. Zero-cost ContextCopy n-gram suffix proposal (verified by MTP d0 agreement or >=6-gram match!)
            if cc_index is not None and history_with_next is not None and max_cc_draft >= 2:
                cc_draft = cc_index.propose(history_with_next, max_draft=max_cc_draft, d0_hint=d0)
                if cc_draft:
                    self._pre_drafted = cc_draft
                    return

            # 2. Adaptive confidence-gated MTP depth:
            #    p0 < 0.48 -> K=1 (skip wasted M=3/M=4 verify & extra MTP steps on uncertain tokens)
            #    0.48 <= p0 < 0.82 -> K=2 (run 1 extra MTP step)
            #    p0 >= 0.82 -> K=min(k_next, 3) (run 2 extra MTP steps in one fused GPU graph!)
            if k_next <= 1 or p0 < 0.48:
                self._pre_drafted = [d0]
                return
            eff_k = 2 if (k_next == 2 or p0 < 0.82) else min(k_next, 3)

            if hasattr(self.mtp_cache, "snapshot"):
                saved_snap = self.mtp_cache.snapshot()
            else:
                saved_snap = (self.mtp_cache.offset, self.mtp_cache[0], self.mtp_cache[1], self.mtp_cache[2])

            tok_arrs: list[mx.array] = []
            h = h_last
            prev_arr = mx.array([[d0]], dtype=mx.int32)
            for _ in range(1, eff_k):
                logits_k, h = self.model.mtp_step(
                    h, prev_arr, mtp_cache=self.mtp_cache, last_only=True
                )
                tok_k = mx.argmax(logits_k[0, -1, :], axis=-1).astype(mx.int32)
                tok_arrs.append(tok_k)
                prev_arr = tok_k.reshape(1, 1)

            if hasattr(self.mtp_cache, "restore"):
                self.mtp_cache.restore(saved_snap)
            else:
                self.mtp_cache.offset = saved_snap[0]
                self.mtp_cache[0] = saved_snap[1]
                self.mtp_cache[1] = saved_snap[2]
                self.mtp_cache[2] = saved_snap[3]

            stacked = mx.stack(tok_arrs)
            mx.eval(stacked)
            extra = [int(t) for t in np.asarray(stacked, dtype=np.int64).ravel().tolist()]
            self._pre_drafted = [d0] + extra
            return

        if k_next <= 1:
            mx.eval(d0_arr, h_last)
            d0 = int(np.asarray(d0_arr).item())
            self._pending_h = h_last
            self._pending_d0_greedy = d0
            self._pending_d0_logits = None
            self._pre_drafted = [d0] if k_next == 1 else []
            return

        # Snapshot MTP cache (zero-copy) and chain steps 1..k_next-1 in the SAME GPU graph!
        if hasattr(self.mtp_cache, "snapshot"):
            saved_snap = self.mtp_cache.snapshot()
        else:
            saved_snap = (self.mtp_cache.offset, self.mtp_cache[0], self.mtp_cache[1], self.mtp_cache[2])

        tok_arrs = [d0_arr]
        h = h_last
        prev_arr = d0_arr.reshape(1, 1)
        for _ in range(1, k_next):
            if has_greedy and not adaptive:
                tok_k, h = self.model.mtp_step_greedy(
                    h, prev_arr, mtp_cache=self.mtp_cache, vocab_cap=self._vocab_cap
                )
            else:
                logits_k, h = self.model.mtp_step(
                    h, prev_arr, mtp_cache=self.mtp_cache, last_only=True
                )
                tok_k = mx.argmax(logits_k[0, -1, :], axis=-1).astype(mx.int32)
            tok_arrs.append(tok_k)
            prev_arr = tok_k.reshape(1, 1)

        if hasattr(self.mtp_cache, "restore"):
            self.mtp_cache.restore(saved_snap)
        else:
            self.mtp_cache.offset = saved_snap[0]
            self.mtp_cache[0] = saved_snap[1]
            self.mtp_cache[1] = saved_snap[2]
            self.mtp_cache[2] = saved_snap[3]

        stacked = mx.stack(tok_arrs)
        mx.eval(stacked, h_last)
        drafts = [int(t) for t in np.asarray(stacked, dtype=np.int64).ravel().tolist()]
        self._pending_h = h_last
        self._pending_d0_greedy = drafts[0]
        self._pending_d0_logits = None
        self._pre_drafted = drafts

    def on_verified(
        self,
        verify_hidden: mx.array,
        accepted_tokens: list[int],
        next_token: int,
        *,
        greedy: bool = False,
        temp: float = 0.0,
        top_p: float = 0.95,
        top_k: int | None = None,
    ) -> None:
        self._pre_drafted = None
        keep_n = len(accepted_tokens) + 1
        h_keep = verify_hidden[:, :keep_n, :]
        next_ids = [int(t) for t in accepted_tokens] + [int(next_token)]
        next_arr = mx.array([next_ids], dtype=mx.int32)
        if not greedy and temp > 0.0 and hasattr(self.model, "mtp_step_topk64"):
            res64 = self.model.mtp_step_topk64(h_keep, next_arr, mtp_cache=self.mtp_cache)
            if res64 is not None:
                top_ids, q6_scores, mtp_h = res64
                self._pending_h = mtp_h[:, -1:, :]
                mx.eval(top_ids, q6_scores, self._pending_h)
                self._pending_d0_dist = _sparse_from_cand64(
                    np.asarray(top_ids, dtype=np.int64),
                    np.asarray(q6_scores, dtype=np.float32),
                    temp,
                    top_p,
                    top_k=top_k,
                )
                self._pending_d0_logits = None
                self._pending_d0_greedy = None
                return
        logits, mtp_h = self.model.mtp_step(
            h_keep, next_arr, mtp_cache=self.mtp_cache, last_only=True
        )
        self._pending_h = mtp_h[:, -1:, :]
        if greedy:
            d0_arr = mx.argmax(logits[0, -1, :], axis=-1)
            mx.eval(d0_arr, self._pending_h)
            self._pending_d0_greedy = int(d0_arr.item())
            self._pending_d0_logits = None
            self._pending_d0_dist = None
        else:
            l1d = logits[0, -1, :]
            prep = _gpu_topk_prepare(l1d, temp, top_p, top_k=top_k) if temp > 0.0 else None
            if prep is not None:
                mode, idx_mx, vals_mx = prep
                mx.eval(idx_mx, vals_mx, self._pending_h)
                sp = _finish_sparse_probs_row(
                    mode,
                    np.asarray(idx_mx, dtype=np.int64),
                    np.asarray(vals_mx, dtype=np.float32),
                    temp,
                    top_p,
                )
                if sp is not None:
                    self._pending_d0_dist = sp
                    self._pending_d0_logits = None
                    self._pending_d0_greedy = None
                    return
            self._pending_d0_dist = None
            self._pending_d0_logits = l1d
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
        *,
        top_k: int | None = None,
    ) -> tuple[list[int], list[np.ndarray | _SparseProbs] | None]:
        if num_draft_tokens <= 0:
            return [], None

        draft_tokens: list[int] = []
        draft_probs: list[np.ndarray | _SparseProbs] | None = [] if temp > 0.0 else None
        tok = self._last_token
        for _ in range(num_draft_tokens):
            logits = self.model(mx.array([[tok]], dtype=mx.int32), cache=self.cache)
            l1d = logits[0, -1, :]
            if temp <= 0.0:
                mx.eval(l1d)
                tok = int(mx.argmax(l1d, axis=-1).item())
            else:
                pk = _logits_to_dist(l1d, temp, top_p, top_k=top_k)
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


def _dist_prob_of(dist: np.ndarray | _SparseProbs, token_id: int) -> float:
    if isinstance(dist, _SparseProbs):
        return dist.prob_of(token_id)
    return float(dist[token_id])


def _sample_residual(
    p_t: np.ndarray | _SparseProbs,
    q_i: np.ndarray | _SparseProbs | None,
    d_i: int,
    rng: np.random.Generator,
) -> int:
    if isinstance(p_t, _SparseProbs):
        if q_i is None:
            res_vals = np.array(
                [0.0 if int(tid) == d_i else float(pv) for tid, pv in zip(p_t.ids.tolist(), p_t.probs.tolist())],
                dtype=np.float32,
            )
        else:
            res_vals = np.array(
                [max(float(pv) - _dist_prob_of(q_i, int(tid)), 0.0) for tid, pv in zip(p_t.ids.tolist(), p_t.probs.tolist())],
                dtype=np.float32,
            )
        res_sum = float(res_vals.sum())
        if res_sum > 0.0 and np.isfinite(res_sum):
            return _SparseProbs(p_t.ids, res_vals / res_sum).sample(rng)
        return p_t.sample(rng)

    if q_i is None:
        residual = p_t.copy()
        residual[d_i] = 0.0
        return _sample_from_probs(residual, rng, fallback=p_t)

    if isinstance(q_i, _SparseProbs):
        residual = p_t.copy()
        for tid, qv in zip(q_i.ids.tolist(), q_i.probs.tolist()):
            residual[tid] = max(float(residual[tid]) - float(qv), 0.0)
        return _sample_from_probs(residual, rng, fallback=p_t)

    residual = np.maximum(p_t - q_i, 0.0)
    return _sample_from_probs(residual, rng, fallback=p_t)


def _verify_draft(
    verify_logits: mx.array | None,
    draft_tokens: list[int],
    draft_probs: list[np.ndarray | _SparseProbs] | None,
    *,
    temp: float,
    top_p: float,
    rng: np.random.Generator,
    top_k: int | None = None,
    target_dists: list[np.ndarray | _SparseProbs] | None = None,
) -> tuple[list[int], int]:
    """Lossless speculative verification (greedy exact match or Leviathan et al. rejection sampling).

    `verify_logits` has shape `(K + 1, V)` for inputs `[last_tok, d_0, ..., d_{K-1}]`.
    Returns `(accepted_draft_tokens, next_token)`.
    """
    k = len(draft_tokens)
    if temp <= 0.0:
        assert verify_logits is not None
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
        if target_dists is not None:
            p_t: np.ndarray | _SparseProbs = target_dists[i]
        else:
            assert verify_logits is not None
            p_t = _logits_to_dist(verify_logits[i], temp, top_p, top_k=top_k)
        d_i = draft_tokens[i]
        p_d = _dist_prob_of(p_t, d_i)
        if draft_probs is None:
            # Point-mass deterministic draft (N-gram): q(d_i) = 1
            if float(rng.random()) < p_d:
                accepted.append(d_i)
            else:
                return accepted, _sample_residual(p_t, None, d_i, rng)
        else:
            q_i = draft_probs[i]
            denom = max(_dist_prob_of(q_i, d_i), 1e-12)
            accept_prob = min(1.0, p_d / denom)
            if float(rng.random()) < accept_prob:
                accepted.append(d_i)
            else:
                return accepted, _sample_residual(p_t, q_i, d_i, rng)

    # All K draft tokens accepted -> sample bonus token from verify_logits[k]
    if target_dists is not None:
        p_bonus: np.ndarray | _SparseProbs = target_dists[k]
    else:
        assert verify_logits is not None
        p_bonus = _logits_to_dist(verify_logits[k], temp, top_p, top_k=top_k)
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
    top_k: int | None = None,
    mode: str = "auto",
    num_draft_tokens: int = 3,
    draft_model: nn.Module | None = None,
    seed: int | None = None,
    prefix_cache: PrefixCacheState | None = None,
    prefill_step_size: int = 1024,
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

    if type(prefill_step_size) is not int or prefill_step_size <= 0:
        raise ValueError("prefill_step_size must be a positive integer")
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

    pos = reused_prefix
    if use_mtp and mtp_drafter is not None:
        mtp_drafter._check_vocab_cap(prompt_tokens)
    while pos < prompt_len:
        end = min(pos + prefill_step_size, prompt_len)
        chunk_ids = prompt_tokens[pos:end]
        chunk_arr = mx.array([chunk_ids], dtype=mx.int32)
        chunk_np = np.asarray([chunk_ids], dtype=np.int64) if hasattr(model, "attach_ple_mmap") else None
        is_final_chunk = end == prompt_len
        if use_mtp:
            assert mtp_drafter is not None
            if is_final_chunk:
                if chunk_np is not None:
                    logits, chunk_hidden = model.forward_with_hidden(
                        chunk_arr, cache=caches, input_ids_np=chunk_np, last_only=True
                    )
                else:
                    logits, chunk_hidden = model.forward_with_hidden(chunk_arr, cache=caches)
                last_logits = logits[0, -1, :]
                if is_greedy:
                    first_arr = mx.argmax(last_logits, axis=-1)
                    mx.eval(first_arr, chunk_hidden)
                    first_token = int(first_arr.item())
                else:
                    mx.eval(last_logits, chunk_hidden)
                    first_token = _sample_single(last_logits, temp, top_p, rng, top_k=top_k)
                mtp_drafter._check_vocab_cap([first_token])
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
                    mtp_drafter._pending_d0_dist = None
                    mtp_drafter._pending_d0_greedy = None
                    mx.eval(mtp_drafter._pending_d0_logits, mtp_drafter._pending_h)
            else:
                # Intermediate chunk: advance both main cache and MTP cache without lm_head!
                if hasattr(model, "forward_hidden"):
                    chunk_hidden = (
                        model.forward_hidden(chunk_arr, cache=caches, input_ids_np=chunk_np)
                        if chunk_np is not None
                        else model.forward_hidden(chunk_arr, cache=caches)
                    )
                else:
                    chunk_hidden = model.model.language_model(chunk_arr, cache=caches)
                mtp_next_ids = prompt_tokens[pos + 1 : end + 1]
                next_arr = mx.array([mtp_next_ids], dtype=mx.int32)
                if hasattr(model, "mtp_advance_only"):
                    _mn = model.mtp_advance_only(
                        chunk_hidden, next_arr, mtp_cache=mtp_drafter.mtp_cache
                    )
                elif hasattr(model, "mtp_advance"):
                    _mn = model.mtp_advance(chunk_hidden, next_arr, mtp_cache=mtp_drafter.mtp_cache)
                else:
                    next_embeds = model.model.language_model.embed_tokens(next_arr).astype(
                        chunk_hidden.dtype
                    )
                    _mh, _mn = model.mtp(chunk_hidden, next_embeds, cache=mtp_drafter.mtp_cache)
                mx.eval(chunk_hidden, _mn)
        else:
            if is_final_chunk:
                if chunk_np is not None and hasattr(model, "forward_with_hidden"):
                    logits, _ = model.forward_with_hidden(
                        chunk_arr, cache=caches, input_ids_np=chunk_np, last_only=True
                    )
                else:
                    logits = model(chunk_arr, cache=caches)
                last_logits = logits[0, -1, :]
                if is_greedy:
                    first_arr = mx.argmax(last_logits, axis=-1)
                    mx.eval(first_arr)
                    first_token = int(first_arr.item())
                else:
                    mx.eval(last_logits)
                    first_token = _sample_single(last_logits, temp, top_p, rng, top_k=top_k)
            else:
                if chunk_np is not None and hasattr(model, "forward_hidden"):
                    _h = model.forward_hidden(chunk_arr, cache=caches, input_ids_np=chunk_np)
                elif hasattr(model, "model") and hasattr(model.model, "language_model"):
                    _h = model.model.language_model(chunk_arr, cache=caches)
                else:
                    _h = model(chunk_arr, cache=caches)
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
    cc_index: ContextCopyIndex | None = None
    if use_mtp and is_greedy:
        cc_index = ContextCopyIndex()
        cc_index.update(cached_tokens_so_far)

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
        draft_probs: list[np.ndarray | _SparseProbs] | None = None
        if k_req > 0:
            if ngram_drafter is not None:
                draft_tokens = ngram_drafter.draft(k_req)
            elif mtp_drafter is not None:
                pre = getattr(mtp_drafter, "_pre_drafted", None)
                if is_greedy and pre is not None:
                    cap = max(0, remaining - 1)
                    draft_tokens = pre[:cap]
                    mtp_drafter._pre_drafted = None
                else:
                    draft_tokens, draft_probs = mtp_drafter.draft(
                        k_req, temp, top_p, rng, top_k=top_k
                    )
            elif ext_drafter is not None:
                draft_tokens, draft_probs = ext_drafter.draft(k_req, temp, top_p, rng, top_k=top_k)

        if not draft_tokens:
            # Zero-overhead standard M=1 fallback on drafter miss
            inp = mx.array([[last_token]], dtype=mx.int32)
            if use_mtp and is_greedy and hasattr(model, "forward_with_hidden_greedy"):
                if hasattr(model, "attach_ple_mmap"):
                    t_arr, h_step = model.forward_with_hidden_greedy(
                        inp, cache=caches, input_ids_np=np.asarray([[last_token]], dtype=np.int64)
                    )
                else:
                    t_arr, h_step = model.forward_with_hidden_greedy(inp, cache=caches)
                mx.eval(t_arr, h_step)
                next_token = int(t_arr[0].item())
            else:
                if use_mtp:
                    if hasattr(model, "attach_ple_mmap"):
                        logits, h_step = model.forward_with_hidden(
                            inp,
                            cache=caches,
                            input_ids_np=np.asarray([[last_token]], dtype=np.int64),
                        )
                    else:
                        logits, h_step = model.forward_with_hidden(inp, cache=caches)
                    l1d = logits[0, -1, :]
                    mx.eval(l1d, h_step)
                else:
                    logits = model(inp, cache=caches)
                    l1d = logits[0, -1, :]
                    mx.eval(l1d)
                    h_step = None
                next_token = _sample_single(l1d, temp, top_p, rng, top_k=top_k)
            emitted = [next_token]
            cached_tokens_so_far.append(last_token)
            if ngram_drafter is not None:
                ngram_drafter.append(emitted)
            elif mtp_drafter is not None and h_step is not None:
                mtp_drafter.on_verified(
                    h_step,
                    [],
                    next_token,
                    greedy=is_greedy,
                    temp=temp,
                    top_p=top_p,
                    top_k=top_k,
                )
            elif ext_drafter is not None:
                ext_drafter.on_verified(0, [], next_token)
        else:
            # Multi-token speculative verification pass (M = len(draft_tokens) + 1)
            k = len(draft_tokens)
            drafted_total += k
            verify_ids = [last_token] + draft_tokens
            verify_arr = mx.array([verify_ids], dtype=mx.int32)

            begin_verify(caches)
            v_argmax_fast = None
            if use_mtp:
                if is_greedy and hasattr(model, "forward_with_hidden_greedy"):
                    if hasattr(model, "attach_ple_mmap"):
                        v_argmax_fast, v_hidden = model.forward_with_hidden_greedy(
                            verify_arr,
                            cache=caches,
                            input_ids_np=np.asarray([verify_ids], dtype=np.int64),
                        )
                    else:
                        v_argmax_fast, v_hidden = model.forward_with_hidden_greedy(
                            verify_arr, cache=caches
                        )
                    v_logits = None
                elif hasattr(model, "attach_ple_mmap"):
                    v_logits, v_hidden = model.forward_with_hidden(
                        verify_arr,
                        cache=caches,
                        input_ids_np=np.asarray([verify_ids], dtype=np.int64),
                    )
                else:
                    v_logits, v_hidden = model.forward_with_hidden(verify_arr, cache=caches)
            else:
                v_logits = model(verify_arr, cache=caches)
                v_hidden = None

            if is_greedy:
                v_argmax = (
                    v_argmax_fast
                    if v_argmax_fast is not None
                    else mx.argmax(v_logits[0], axis=-1).astype(mx.int32)
                )
                if v_hidden is not None:
                    mx.eval(v_argmax, v_hidden)
                else:
                    mx.eval(v_argmax)
                t_ids = np.asarray(v_argmax, dtype=np.int64).ravel().tolist()
                accepted = []
                next_token = int(t_ids[k])
                for i in range(k):
                    if int(t_ids[i]) == draft_tokens[i]:
                        accepted.append(draft_tokens[i])
                    else:
                        next_token = int(t_ids[i])
                        break
            else:
                assert v_logits is not None
                v_l2d = v_logits[0]
                prep = _gpu_topk_prepare(v_l2d, temp, top_p, top_k=top_k)
                target_dists: list[np.ndarray | _SparseProbs] | None = None
                if prep is not None:
                    p_mode, p_idx_mx, p_vals_mx = prep
                    if v_hidden is not None:
                        mx.eval(p_idx_mx, p_vals_mx, v_hidden)
                    else:
                        mx.eval(p_idx_mx, p_vals_mx)
                    idx_np = np.asarray(p_idx_mx, dtype=np.int64)
                    vals_np = np.asarray(p_vals_mx, dtype=np.float32)
                    dists_list: list[np.ndarray | _SparseProbs] = []
                    all_sparse = True
                    for row_i in range(k + 1):
                        sp = _finish_sparse_probs_row(
                            p_mode, idx_np[row_i], vals_np[row_i], temp, top_p
                        )
                        if sp is None:
                            all_sparse = False
                            break
                        dists_list.append(sp)
                    if all_sparse:
                        target_dists = dists_list
                if target_dists is None:
                    if v_hidden is not None:
                        mx.eval(v_logits, v_hidden)
                    else:
                        mx.eval(v_logits)
                accepted, next_token = _verify_draft(
                    v_l2d,
                    draft_tokens,
                    draft_probs,
                    temp=temp,
                    top_p=top_p,
                    rng=rng,
                    top_k=top_k,
                    target_dists=target_dists,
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
                next_rem = max_tokens - (gen_count + len(emitted))
                next_k = min(num_draft_tokens, max(0, next_rem - 1))
                if is_greedy and next_k > 0 and next_token not in eos_ids:
                    cc_fast_hit = False
                    hist_next: list[int] | None = None
                    max_cc = 0
                    if cc_index is not None:
                        hist_next = cached_tokens_so_far + [next_token]
                        cc_index.update(hist_next)
                        max_cc = min(6, max(0, next_rem - 1))
                        if max_cc >= 3:
                            cc_verb = cc_index.propose(
                                hist_next, max_draft=max_cc, d0_hint=None, min_verbatim=7
                            )
                            if cc_verb and len(cc_verb) >= 3:
                                mtp_drafter.on_verified_advance_only(
                                    v_hidden, accepted, next_token, cc_verb
                                )
                                cc_fast_hit = True
                    if not cc_fast_hit:
                        mtp_drafter.on_verified_and_draft_greedy(
                            v_hidden,
                            accepted,
                            next_token,
                            next_k,
                            adaptive=False,
                        )
                        if (
                            cc_index is not None
                            and hist_next is not None
                            and max_cc >= 3
                            and mtp_drafter._pending_d0_greedy is not None
                        ):
                            cc_d = cc_index.propose(
                                hist_next,
                                max_draft=max_cc,
                                d0_hint=mtp_drafter._pending_d0_greedy,
                                min_agree=5,
                                min_verbatim=7,
                            )
                            if cc_d and len(cc_d) > len(mtp_drafter._pre_drafted or []):
                                mtp_drafter._pre_drafted = cc_d
                else:
                    mtp_drafter.on_verified(
                        v_hidden,
                        accepted,
                        next_token,
                        greedy=is_greedy,
                        temp=temp,
                        top_p=top_p,
                        top_k=top_k,
                    )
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
