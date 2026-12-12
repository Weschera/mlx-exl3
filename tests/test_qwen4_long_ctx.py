"""Tests for Qwen4 long-context KV / QSA Metal kernels and sparse stochastic speculative sampling."""

import mlx.core as mx
import numpy as np

from mlx_exl3.models.qwen4_moe import Qwen4QSACache
from mlx_exl3.qwen4_kernels import (
    qsa_indexer_score_metal,
    qsa_sparse_attention_metal,
)
from mlx_exl3.speculative import (
    _SparseProbs,
    _finish_sparse_probs_row,
    _gpu_topk_prepare,
    _logits_to_probs_np,
    _sample_residual,
    _verify_draft,
)


def test_qsa_sparse_attention_zero_copy_kv_stride_exact():
    cap, kv_len = 4096, 3077
    q = mx.random.normal((1, 16, 3, 256), dtype=mx.float16)
    k_buf = mx.random.normal((1, 2, cap, 256), dtype=mx.float16)
    v_buf = mx.random.normal((1, 2, cap, 256), dtype=mx.float16)
    sel = mx.random.randint(0, kv_len // 4, (1, 3, 512), dtype=mx.int32)
    q_ends = mx.array([[kv_len - 2, kv_len - 1, kv_len]], dtype=mx.int32)

    ref = qsa_sparse_attention_metal(
        q, k_buf[..., :kv_len, :], v_buf[..., :kv_len, :], sel, q_ends, scale=256**-0.5, block_size=4
    )
    fast = qsa_sparse_attention_metal(
        q, k_buf, v_buf, sel, q_ends, scale=256**-0.5, block_size=4, kv_len=kv_len
    )
    mx.eval(ref, fast)
    assert float(mx.max(mx.abs(ref - fast)).item()) == 0.0


def test_qsa_indexer_score_metal_matches_fp32_reference():
    n_blk, blk_cap = 2048, 2560
    qi = mx.random.normal((1, 4, 3, 128), dtype=mx.float16)
    bk_buf = mx.random.normal((1, 1, blk_cap, 128), dtype=mx.float16)
    comp = mx.array([n_blk - 2, n_blk - 1, n_blk], dtype=mx.int32)
    scale = 128**-0.5

    bk_slice = bk_buf[:, :, :n_blk, :]
    ref = qi.astype(mx.float32) @ bk_slice.astype(mx.float32).transpose(0, 1, 3, 2)
    ref = mx.sum(mx.maximum(ref, 0.0), axis=1) * scale
    blk_ids = mx.arange(n_blk, dtype=mx.int32)[None, None, :]
    ref = mx.where(blk_ids < comp[None, :, None], ref, mx.array(-float("inf"), dtype=mx.float32))

    fast = qsa_indexer_score_metal(qi, bk_buf, comp, num_blocks=n_blk, scale=scale)
    mx.eval(ref, fast)

    assert bool(mx.all(mx.isinf(ref) == mx.isinf(fast)).item())
    finite = mx.isfinite(ref)
    max_diff = float(mx.max(mx.where(finite, mx.abs(ref - fast), 0.0)).item())
    assert max_diff < 1e-4


def test_qsa_cache_geometric_growth_and_blk_rollback():
    c = Qwen4QSACache(compress_ratio=4)
    # Grow across multiple geometric chunks
    for _ in range(30):
        k = mx.ones((1, 2, 100, 16), dtype=mx.float16)
        v = mx.ones((1, 2, 100, 16), dtype=mx.float16)
        ks, vs = c.update_kv(k, v)
        assert ks.shape[2] == c.offset
        assert c[0].shape[2] >= c.offset
    assert c.offset == 3000
    # Geometric growth means capacity > offset with large chunks (not 256-step churn)
    assert c[0].shape[2] >= 3072

    # Pre-allocated blk_keys append + rollback + snapshot/restore
    p1 = mx.ones((1, 1, 100, 16), dtype=mx.float16)
    buf, n = c.update_blk_keys(p1, 0, 100)
    assert buf is not None and n == 100 and buf.shape[2] >= 128
    snap = c.snapshot()

    p2 = mx.ones((1, 1, 10, 16), dtype=mx.float16) * 2.0
    buf2, n2 = c.update_blk_keys(p2, 100, 110)
    assert n2 == 110 and buf2.shape[2] == buf.shape[2]  # zero reallocation!

    c.commit_speculative_step(keep_steps=1, total_steps=5)
    assert c.offset == 2996
    c.restore(snap)
    assert c.offset == 3000 and c.blk_offset == 100
    c.trim(16)
    assert c.offset == 2984 and c.blk_offset == 100


def test_sparse_probs_matches_dense_topk_and_topp():
    rng = np.random.default_rng(123)
    logits = mx.array(rng.standard_normal(4096).astype(np.float32) * 3.0)

    for top_k, top_p in [(20, 1.0), (20, 0.95), (None, 0.90)]:
        dense = _logits_to_probs_np(logits, temp=0.6, top_p=top_p, top_k=top_k)
        prep = _gpu_topk_prepare(logits, temp=0.6, top_p=top_p, top_k=top_k)
        assert prep is not None
        mode, idx_mx, vals_mx = prep
        mx.eval(idx_mx, vals_mx)
        sp = _finish_sparse_probs_row(
            mode, np.asarray(idx_mx, dtype=np.int64), np.asarray(vals_mx, dtype=np.float32), 0.6, top_p
        )
        assert sp is not None
        reconstructed = np.zeros_like(dense)
        reconstructed[sp.ids] = sp.probs
        assert float(np.max(np.abs(reconstructed - dense))) < 1e-5


def test_sparse_verify_draft_lossless_residual():
    # Exact support check: p has mass on {10, 20}, q has mass on {10} -> rejecting 10 MUST sample 20!
    p = _SparseProbs(np.array([10, 20]), np.array([0.3, 0.7], dtype=np.float32))
    q = _SparseProbs(np.array([10]), np.array([1.0], dtype=np.float32))
    rng = np.random.default_rng(7)
    for _ in range(20):
        assert _sample_residual(p, q, 10, rng) == 20

    # Full _verify_draft call with pre-extracted sparse target_dists
    acc, nxt = _verify_draft(
        None,
        [10],
        [q],
        temp=0.6,
        top_p=0.95,
        rng=np.random.default_rng(0),
        top_k=20,
        target_dists=[p, p],
    )
    assert nxt in (10, 20)
    assert len(acc) in (0, 1)
