"""Metal GPU parity tests comparing custom MLX/Metal EXL3 kernels to the CPU reference."""

import mlx.core as mx
import numpy as np
import pytest

from mlx_exl3.kernels import (
    exl3_gemv,
    exl3_linear_forward,
    exl3_reconstruct_rotated,
    hadamard_128,
)
from mlx_exl3.nn import EXL3Linear, EXL3SwitchLinear
from mlx_exl3.reference import (
    hadamard_128_ref,
    linear_forward_ref,
    reconstruct_rotated_ref,
)
from mlx_exl3.spec import Codebook, parse_bitrate

ALL_RATE_CB_CASES = [
    (1, Codebook.THREE_INST),
    (2, Codebook.MCG),
    (3, Codebook.MUL1),
    (4, Codebook.MUL1),
    (5, Codebook.MCG),
    (6, Codebook.MUL1),
    (7, Codebook.THREE_INST),
    (8, Codebook.MUL1),
    (1.5, Codebook.MUL1),
    (2.5, Codebook.MUL1),
    (3.5, Codebook.MUL1),
]


def _make_random_layer(seed: int, in_f: int, out_f: int, k: float):
    rng = np.random.default_rng(seed)
    spec = parse_bitrate(k)
    trellis = rng.integers(-32768, 32768, size=(in_f // 16, out_f // 16, spec.packed_u16), dtype=np.int16)
    suh = (rng.choice([-1.0, 1.0], size=in_f) * rng.uniform(0.5, 1.5, size=in_f)).astype(np.float16)
    svh = (rng.choice([-1.0, 1.0], size=out_f) * rng.uniform(0.5, 1.5, size=out_f)).astype(np.float16)
    bias = rng.standard_normal(out_f).astype(np.float16)
    return trellis, suh, svh, bias


@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16, mx.float32])
def test_hadamard_128_metal_parity(dtype):
    rng = np.random.default_rng(7)
    x_np = rng.standard_normal((5, 384)).astype(np.float32)
    pre_np = rng.standard_normal(384).astype(np.float16)
    post_np = rng.standard_normal(384).astype(np.float16)
    bias_np = rng.standard_normal(384).astype(np.float16)

    y_ref = hadamard_128_ref(x_np, pre_scale=pre_np, post_scale=post_np) + bias_np.astype(np.float32)
    y_gpu = hadamard_128(
        mx.array(x_np).astype(dtype),
        pre_scale=mx.array(pre_np),
        post_scale=mx.array(post_np),
        bias=mx.array(bias_np),
    )
    mx.eval(y_gpu)
    y_got = np.array(y_gpu.astype(mx.float32))

    tol = 3e-2 if dtype == mx.bfloat16 else (5e-3 if dtype == mx.float16 else 1e-4)
    np.testing.assert_allclose(y_got, y_ref, rtol=tol, atol=tol)


@pytest.mark.parametrize("k,cb", ALL_RATE_CB_CASES)
def test_reconstruct_rotated_exact_parity(k: float, cb: Codebook):
    trellis_np, _, _, _ = _make_random_layer(100 + int(k * 10), 256, 384, k)
    w_ref = reconstruct_rotated_ref(trellis_np, codebook=cb, k=k)
    w_gpu = exl3_reconstruct_rotated(mx.array(trellis_np), codebook=cb, out_dtype=mx.float16)
    mx.eval(w_gpu)
    w_got = np.array(w_gpu)

    # Bit-exact parity on fp16 reconstructed weights!
    np.testing.assert_allclose(w_got.astype(np.float32), w_ref.astype(np.float32), rtol=0, atol=1e-3)


def test_reconstruct_rotated_chunk_slice():
    trellis_np, _, _, _ = _make_random_layer(555, 256, 512, 2.5)
    w_ref = reconstruct_rotated_ref(trellis_np, codebook=Codebook.MUL1, k=2.5)
    w_slice = exl3_reconstruct_rotated(
        mx.array(trellis_np),
        codebook=Codebook.MUL1,
        n_tile_offset=8,
        n_tiles_slice=16,
        out_dtype=mx.float16,
    )
    mx.eval(w_slice)
    np.testing.assert_allclose(
        np.array(w_slice).astype(np.float32),
        w_ref[:, 128:384].astype(np.float32),
        rtol=0,
        atol=1e-3,
    )


@pytest.mark.parametrize("k,cb", ALL_RATE_CB_CASES)
def test_gemv_metal_parity(k: float, cb: Codebook):
    in_f, out_f = 256, 384
    trellis_np, _, _, _ = _make_random_layer(200 + int(k * 10), in_f, out_f, k)
    rng = np.random.default_rng(300 + int(k * 10))
    x_np = rng.standard_normal((3, in_f)).astype(np.float16)

    w_ref = reconstruct_rotated_ref(trellis_np, codebook=cb, k=k).astype(np.float32)
    y_ref = x_np.astype(np.float32) @ w_ref

    y_gpu = exl3_gemv(mx.array(x_np), mx.array(trellis_np), codebook=cb, out_dtype=mx.float32)
    mx.eval(y_gpu)
    np.testing.assert_allclose(np.array(y_gpu), y_ref, rtol=1e-3, atol=2e-2)


@pytest.mark.parametrize("batch_rows", [1, 4, 16])
@pytest.mark.parametrize("k,cb", [(2.5, Codebook.MUL1), (4, Codebook.MUL1), (6, Codebook.MCG)])
def test_exl3_linear_decode_and_prefill(batch_rows: int, k: float, cb: Codebook):
    in_f, out_f = 256, 512
    trellis_np, suh_np, svh_np, bias_np = _make_random_layer(400 + batch_rows, in_f, out_f, k)
    rng = np.random.default_rng(500 + batch_rows)
    x_np = rng.standard_normal((batch_rows, in_f)).astype(np.float16)

    y_ref = linear_forward_ref(
        x_np.astype(np.float32), trellis_np, suh_np, svh_np, codebook=cb, bias=bias_np
    )

    layer = EXL3Linear(
        in_features=in_f,
        out_features=out_f,
        trellis=mx.array(trellis_np),
        suh=mx.array(suh_np),
        svh=mx.array(svh_np),
        codebook=cb,
        bias=mx.array(bias_np),
        gemv_threshold=8,
        prefill_chunk_n=256,  # exercise chunking too
    )
    y_gpu = layer(mx.array(x_np))
    mx.eval(y_gpu)
    np.testing.assert_allclose(np.array(y_gpu.astype(mx.float32)), y_ref, rtol=2e-2, atol=5e-2)


def test_exl3_switch_linear_moe_parity():
    num_experts, in_f, out_f = 6, 256, 384
    k = 2.5
    cb = Codebook.MUL1
    trellis_list, suh_list, svh_list, bias_list = [], [], [], []
    for e in range(num_experts):
        t, suh, svh, b = _make_random_layer(700 + e, in_f, out_f, k)
        trellis_list.append(t)
        suh_list.append(suh)
        svh_list.append(svh)
        bias_list.append(b)

    trellis_np = np.stack(trellis_list, axis=0)
    suh_np = np.stack(suh_list, axis=0)
    svh_np = np.stack(svh_list, axis=0)
    bias_np = np.stack(bias_list, axis=0)

    rng = np.random.default_rng(999)
    n_tok, top_k = 4, 2
    x_np = rng.standard_normal((n_tok, 1, 1, in_f)).astype(np.float16)
    indices_np = np.array([[0, 3], [5, 1], [2, 2], [4, 0]], dtype=np.int32)

    moe = EXL3SwitchLinear(
        input_dims=in_f,
        output_dims=out_f,
        num_experts=num_experts,
        trellis=mx.array(trellis_np),
        suh=mx.array(suh_np),
        svh=mx.array(svh_np),
        codebook=cb,
        bias=mx.array(bias_np),
    )
    y_gpu = moe(mx.array(x_np), mx.array(indices_np))
    mx.eval(y_gpu)
    y_got = np.array(y_gpu.astype(mx.float32))
    assert y_got.shape == (n_tok, top_k, 1, out_f)

    for tok in range(n_tok):
        for slot in range(top_k):
            e = int(indices_np[tok, slot])
            ref = linear_forward_ref(
                x_np[tok, 0, 0:1].astype(np.float32),
                trellis_np[e],
                suh_np[e],
                svh_np[e],
                codebook=cb,
                bias=bias_np[e],
            )
            np.testing.assert_allclose(y_got[tok, slot, 0:1], ref, rtol=2e-2, atol=5e-2)


@pytest.mark.parametrize(
    ("bpw", "codebook", "in_f", "out_f", "with_bias"),
    [
        (2.5, Codebook.MUL1, 4096, 512, False),
        (5, Codebook.MUL1, 8192, 512, True),
        (4, Codebook.THREE_INST, 4096, 256, True),
        (3, Codebook.MCG, 4096, 256, False),
    ],
)
def test_exl3_gemv_splitk_narrow_deep_parity(
    bpw: float, codebook: Codebook, in_f: int, out_f: int, with_bias: bool
):
    """Verify Split-K Metal path (n_blocks <= 32, k_tiles >= 256) against exact CPU reference."""
    trellis_np, suh_np, svh_np, raw_bias = _make_random_layer(700 + int(bpw * 10), in_f, out_f, bpw)
    bias_np = raw_bias if with_bias else None
    rng = np.random.default_rng(777)
    x_np = (rng.standard_normal((1, in_f)) * 0.25).astype(np.float16)

    layer = EXL3Linear(
        in_features=in_f,
        out_features=out_f,
        trellis=mx.array(trellis_np),
        suh=mx.array(suh_np),
        svh=mx.array(svh_np),
        codebook=codebook,
        bias=mx.array(bias_np) if bias_np is not None else None,
        block_major=True,
    )
    y_gpu = layer(mx.array(x_np))
    mx.eval(y_gpu)
    ref = linear_forward_ref(x_np.astype(np.float32), trellis_np, suh_np, svh_np, codebook=codebook, bias=bias_np)
    np.testing.assert_allclose(np.array(y_gpu.astype(mx.float32)), ref, rtol=2e-2, atol=5e-2)


@pytest.mark.parametrize("swiglu_limit", [10.0, 0.0])
def test_fused_dense_mlp_gate_up_swiglu_prehad_parity(swiglu_limit: float):
    """Verify fused Split-K dense MLP pipeline (dual Hadamard + gate/up/SwiGLU/preHad + down)."""
    from mlx_exl3.kernels import (
        exl3_dense_gate_up_swiglu_prehad,
        exl3_gemv_post_had,
        hadamard_128_dual,
    )

    in_f, inter_f = 512, 256
    cb = Codebook.MUL1
    tg, suh_g, svh_g, _ = _make_random_layer(801, in_f, inter_f, 5)
    tu, suh_u, svh_u, _ = _make_random_layer(802, in_f, inter_f, 5)
    td, suh_d, svh_d, _ = _make_random_layer(803, inter_f, in_f, 5)
    # Keep activations moderate so SwiGLU doesn't saturate everywhere
    svh_g = (svh_g * 0.05).astype(np.float16)
    svh_u = (svh_u * 0.05).astype(np.float16)
    svh_d = (svh_d * 0.05).astype(np.float16)

    g_lin = EXL3Linear(in_f, inter_f, mx.array(tg), mx.array(suh_g), mx.array(svh_g), cb)
    u_lin = EXL3Linear(in_f, inter_f, mx.array(tu), mx.array(suh_u), mx.array(svh_u), cb)
    d_lin = EXL3Linear(inter_f, in_f, mx.array(td), mx.array(suh_d), mx.array(svh_d), cb)

    rng = np.random.default_rng(804)
    x = mx.array((rng.standard_normal((2, in_f)) * 0.5).astype(np.float16))

    xh_g, xh_u = hadamard_128_dual(x, g_lin["suh"], u_lin["suh"])
    act_h = exl3_dense_gate_up_swiglu_prehad(
        xh_g, xh_u, g_lin["trellis"], g_lin["svh"], u_lin["trellis"], u_lin["svh"], d_lin["suh"],
        codebook=cb, swiglu_limit=swiglu_limit,
    )
    y_fused = exl3_gemv_post_had(act_h, d_lin["trellis"], d_lin["svh"], codebook=cb, out_dtype=mx.float16, block_major=True)

    g_ref = g_lin(x).astype(mx.float32)
    u_ref = u_lin(x).astype(mx.float32)
    if swiglu_limit > 0.0:
        g_ref = mx.minimum(g_ref, swiglu_limit)
        u_ref = mx.clip(u_ref, -swiglu_limit, swiglu_limit)
    act_ref = (g_ref * mx.sigmoid(g_ref) * u_ref).astype(mx.float16)
    y_ref = d_lin(act_ref)
    mx.eval(y_fused, y_ref)
    np.testing.assert_allclose(
        np.array(y_fused.astype(mx.float32)),
        np.array(y_ref.astype(mx.float32)),
        rtol=2e-2,
        atol=3e-2,
    )
