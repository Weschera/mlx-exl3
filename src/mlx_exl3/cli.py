"""Command-line interface for mlx-exl3: info, generate, serve, bench."""

from __future__ import annotations

import argparse
import sys
import time

import mlx.core as mx
from mlx_lm import stream_generate
from mlx_lm.sample_utils import make_sampler
import uvicorn

from .loader import configure_metal_memory, inspect_checkpoint, load_exl3_model, warmup_model
from .nn import EXL3Linear, EXL3SwitchLinear
from .server import create_app
from .spec import Codebook, parse_bitrate
from .speculative import resolve_speculative_mode, stream_generate_speculative


def _load_optional_draft_model(args: argparse.Namespace):
    if not getattr(args, "draft_model", None):
        return None
    draft_model, _draft_tok, draft_info = load_exl3_model(
        args.draft_model,
        memory_limit_gb=args.mem_limit_gb,
    )
    print(
        f"Loaded draft model {draft_info.model_type} ({draft_info.total_gb:.2f} GB)",
        file=sys.stderr,
    )
    return draft_model


def _cmd_info(args: argparse.Namespace) -> int:
    info = inspect_checkpoint(args.model, revision=args.revision)
    mem = configure_metal_memory()
    rec_gb = mem["max_recommended_working_set_size"] / (1024**3)
    print(f"Model path:         {info.model_path}")
    print(f"Architecture:       {info.model_type} (mlx-lm supported: {info.mlx_lm_supported})")
    print(f"EXL3 layers:        {info.num_exl3_layers}")
    print(f"Non-EXL3 tensors:   {info.num_non_exl3_tensors}")
    print(f"Bitrate breakdown:  {info.bitrate_counts}")
    print(f"Codebook breakdown: {info.codebook_counts}")
    print(f"Weights footprint:  {info.total_gb:.2f} GB (EXL3: {info.exl3_bytes / 1024**3:.2f} GB)")
    if info.dense_q6_path:
        print("V2 bundle:          direct MLX Q6/g64 (base shard figures above exclude overlay and mmap)")
    print(f"Native MTP head:    {info.has_mtp}")
    print(f"Metal working set:  {rec_gb:.2f} GB")
    return 0


def _cmd_generate(args: argparse.Namespace) -> int:
    model, tokenizer, info = load_exl3_model(
        args.model,
        revision=args.revision,
        memory_limit_gb=args.mem_limit_gb,
        mtp_path=args.mtp_path,
        dense_q6=getattr(args, "dense_q6", None),
        dense_groups=getattr(args, "dense_groups", "ABC"),
    )
    print(
        f"Loaded {info.model_type} ({info.num_exl3_layers} EXL3 layers, {info.total_gb:.2f} GB"
        f"{', native MTP' if getattr(model, 'has_mtp', False) else ''})",
        file=sys.stderr,
    )
    draft_model = _load_optional_draft_model(args)
    spec_req = args.speculative
    if draft_model is not None and spec_req == "none":
        spec_req = "draft"
    spec_mode = resolve_speculative_mode(model, mode=spec_req, draft_model=draft_model)
    draft_tokens = args.draft_tokens if args.draft_tokens is not None else (1 if spec_mode == "mtp" else 3)
    if args.warmup:
        t_w = time.perf_counter()
        warmup_model(model)
        print(f"Warmed up Metal kernels in {time.perf_counter() - t_w:.1f}s", file=sys.stderr)
    prompt = args.prompt
    if hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None) and not args.raw:
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )

    last_resp = None
    if spec_mode != "none":
        print(
            f"Speculative decoding: {spec_mode} (draft_tokens={draft_tokens})",
            file=sys.stderr,
        )
        stream = stream_generate_speculative(
            model,
            tokenizer,
            prompt=prompt,
            max_tokens=args.max_tokens,
            temp=args.temp,
            top_p=args.top_p,
            mode=spec_mode,
            num_draft_tokens=draft_tokens,
            prefill_step_size=getattr(args, "prefill_step_size", 1024),
            draft_model=draft_model,
        )
    else:
        sampler = make_sampler(temp=args.temp, top_p=args.top_p)
        stream = stream_generate(
            model,
            tokenizer,
            prompt=prompt,
            max_tokens=args.max_tokens,
            sampler=sampler,
        )
    for resp in stream:
        print(resp.text, end="", flush=True)
        last_resp = resp
    print()
    if last_resp is not None:
        spec_str = ""
        if getattr(last_resp, "total_draft_tokens", 0) > 0:
            acc = last_resp.accepted_draft_tokens
            tot = last_resp.total_draft_tokens
            spec_str = f" | Spec: {acc}/{tot} ({100.0 * acc / tot:.1f}%)"
        print(
            f"\n[Prompt: {last_resp.prompt_tokens} tok @ {last_resp.prompt_tps:.1f} tok/s | "
            f"Gen: {last_resp.generation_tokens} tok @ {last_resp.generation_tps:.1f} tok/s | "
            f"Peak mem: {last_resp.peak_memory:.2f} GB{spec_str}]",
            file=sys.stderr,
        )
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    model, tokenizer, info = load_exl3_model(
        args.model,
        revision=args.revision,
        memory_limit_gb=args.mem_limit_gb,
        mtp_path=args.mtp_path,
        dense_q6=getattr(args, "dense_q6", None),
        dense_groups=getattr(args, "dense_groups", "ABC"),
    )
    model_id = args.model_id or ("qwen4-exl3-v2" if info.dense_q6_path else info.model_path.name)
    draft_model = _load_optional_draft_model(args)
    spec_req = args.speculative
    if draft_model is not None and spec_req == "none":
        spec_req = "draft"
    spec_mode = resolve_speculative_mode(model, mode=spec_req, draft_model=draft_model)
    draft_tokens = args.draft_tokens if args.draft_tokens is not None else (1 if spec_mode == "mtp" else 3)
    if not args.no_warmup:
        t_w = time.perf_counter()
        warmup_model(model)
        print(f"Warmed up Metal kernels in {time.perf_counter() - t_w:.1f}s", file=sys.stderr)
    print(
        f"Serving {model_id} ({info.model_type}, {info.num_exl3_layers} EXL3 layers, "
        f"{info.total_gb:.2f} GB, speculative={spec_mode}, draft_tokens={draft_tokens}) on http://{args.host}:{args.port}/v1",
        file=sys.stderr,
    )
    app = create_app(
        model,
        tokenizer,
        model_id=model_id,
        speculative_mode=spec_mode,
        num_draft_tokens=draft_tokens,
        prefill_step_size=getattr(args, "prefill_step_size", 1024),
        draft_model=draft_model,
    )
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    return 0


def _cmd_bench(args: argparse.Namespace) -> int:
    dev = mx.device_info()
    print(
        f"Device: {dev.get('device_name')} | "
        f"RAM: {dev.get('memory_size', 0) / 1024**3:.0f} GB | "
        f"Metal working set: {dev.get('max_recommended_working_set_size', 0) / 1024**3:.1f} GB"
    )
    spec = parse_bitrate(args.bpw)
    in_f, out_f = args.in_features, args.out_features
    n_layers = args.layers

    # Cold-cache dense benchmark
    layers = []
    for _ in range(n_layers):
        t = mx.random.randint(-32768, 32767, (in_f // 16, out_f // 16, spec.packed_u16), dtype=mx.int16)
        suh = mx.ones((in_f,), dtype=mx.float16)
        svh = mx.ones((out_f,), dtype=mx.float16)
        layers.append(EXL3Linear(in_f, out_f, t, suh, svh, Codebook.MUL1))
    x = mx.random.normal((args.batch, in_f)).astype(mx.float16)
    mx.eval(x, *[l["trellis"] for l in layers], *[l["suh"] for l in layers], *[l["svh"] for l in layers])
    mx.eval(*[l(x) for l in layers])

    t0 = time.perf_counter()
    for _ in range(args.iters):
        mx.eval(*[l(x) for l in layers])
    dt = (time.perf_counter() - t0) / args.iters
    total_bytes = sum(l["trellis"].nbytes for l in layers)
    print(
        f"Dense {n_layers}x({in_f}x{out_f}) {spec.label}bpw M={args.batch} "
        f"({total_bytes / 1e6:.1f} MB): {dt * 1000:.2f} ms | "
        f"{total_bytes / dt / 1e9:.1f} GB/s effective DRAM"
    )

    # Cold-cache MoE top-8 benchmark
    e_total, m_out, topk = 32, 2048, 8
    moes = []
    for _ in range(max(4, n_layers // 2)):
        t = mx.random.randint(-32768, 32767, (e_total, in_f // 16, m_out // 16, spec.packed_u16), dtype=mx.int16)
        suh = mx.ones((e_total, in_f), dtype=mx.float16)
        svh = mx.ones((e_total, m_out), dtype=mx.float16)
        moes.append(EXL3SwitchLinear(in_f, m_out, e_total, t, suh, svh, Codebook.MUL1))
    xm = mx.random.normal((args.batch, 1, 1, in_f)).astype(mx.float16)
    idx = mx.broadcast_to(mx.array([[0, 3, 7, 11, 15, 19, 23, 27]], dtype=mx.int32), (args.batch, topk))
    mx.eval(xm, idx, *[m["trellis"] for m in moes], *[m["suh"] for m in moes], *[m["svh"] for m in moes])
    mx.eval(*[m(xm, idx) for m in moes])

    t0 = time.perf_counter()
    for _ in range(args.iters):
        mx.eval(*[m(xm, idx) for m in moes])
    dt = (time.perf_counter() - t0) / args.iters
    active_bytes = len(moes) * topk * (in_f // 16) * (m_out // 16) * spec.packed_u16 * 2
    print(
        f"MoE   {len(moes)}x(top-{topk} {in_f}x{m_out}) {spec.label}bpw M={args.batch} "
        f"({active_bytes / 1e6:.1f} MB active): {dt * 1000:.2f} ms | "
        f"{active_bytes / dt / 1e9:.1f} GB/s effective DRAM"
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="mlx-exl3", description="Apple Silicon EXL3 runtime & OpenAI server")
    sub = parser.add_subparsers(dest="command", required=True)

    p_info = sub.add_parser("info", help="Inspect an EXL3 checkpoint")
    p_info.add_argument("model", help="Local path or Hugging Face repo ID")
    p_info.add_argument("--revision", default=None, help="Hugging Face branch/revision (e.g. 4.0bpw)")
    p_info.set_defaults(func=_cmd_info)

    p_gen = sub.add_parser("generate", help="Run text/chat generation with an EXL3 model")
    p_gen.add_argument("model", help="Local path or Hugging Face repo ID")
    p_gen.add_argument("--revision", default=None, help="Hugging Face branch/revision (e.g. 4.0bpw)")
    p_gen.add_argument("-p", "--prompt", required=True, help="Input prompt")
    p_gen.add_argument("--max-tokens", type=int, default=256)
    p_gen.add_argument("--temp", type=float, default=0.7)
    p_gen.add_argument("--top-p", type=float, default=0.95)
    p_gen.add_argument("--raw", action="store_true", help="Skip chat template")
    p_gen.add_argument("--warmup", action="store_true", help="Warm up Metal kernels before timing prompt")
    p_gen.add_argument(
        "--speculative",
        choices=("none", "auto", "ngram", "mtp", "draft"),
        default="none",
        help="Speculative decoding mode (auto uses native MTP if present, else zero-RAM ngram)",
    )
    p_gen.add_argument("--prefill-step-size", type=int, default=1024, help="Speculative prefill chunk size in tokens")
    p_gen.add_argument("--draft-tokens", type=int, default=None, help="Max speculative draft tokens per step (default: 1 for mtp, 3 for ngram/draft)")
    p_gen.add_argument("--draft-model", default=None, help="Optional external draft model path or HF repo ID")
    p_gen.add_argument("--dense-groups", default="ABC", choices=("A", "B", "C", "AB", "AC", "BC", "ABC"), help="Direct Q6 replacement groups: A QSA, B GDN, C shared experts")
    p_gen.add_argument("--dense-q6", default=None, help="Optional Qwen4 direct Q6 backbone sidecar")
    p_gen.add_argument("--mtp-path", default=None, help="Optional sidecar .safetensors file/dir containing native MTP layer weights")
    p_gen.add_argument("--mem-limit-gb", type=float, default=None)
    p_gen.set_defaults(func=_cmd_generate)

    p_srv = sub.add_parser("serve", help="Run OpenAI-compatible HTTP server (for Hermes / SDKs)")
    p_srv.add_argument("model", help="Local path or Hugging Face repo ID")
    p_srv.add_argument("--revision", default=None, help="Hugging Face branch/revision (e.g. 4.0bpw)")
    p_srv.add_argument("--host", default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=8000)
    p_srv.add_argument("--model-id", default=None, help="Advertised model name in /v1/models")
    p_srv.add_argument("--no-warmup", action="store_true", help="Skip startup Metal kernel warmup")
    p_srv.add_argument(
        "--speculative",
        choices=("none", "auto", "ngram", "mtp", "draft"),
        default="none",
        help="Speculative decoding mode (auto uses native MTP if present, else zero-RAM ngram)",
    )
    p_srv.add_argument("--prefill-step-size", type=int, default=1024, help="Speculative prefill chunk size in tokens")
    p_srv.add_argument("--draft-tokens", type=int, default=None, help="Max speculative draft tokens per step (default: 1 for mtp, 3 for ngram/draft)")
    p_srv.add_argument("--draft-model", default=None, help="Optional external draft model path or HF repo ID")
    p_srv.add_argument("--dense-groups", default="ABC", choices=("A", "B", "C", "AB", "AC", "BC", "ABC"), help="Direct Q6 replacement groups: A QSA, B GDN, C shared experts")
    p_srv.add_argument("--dense-q6", default=None, help="Optional Qwen4 direct Q6 backbone sidecar")
    p_srv.add_argument("--mtp-path", default=None, help="Optional sidecar .safetensors file/dir containing native MTP layer weights")
    p_srv.add_argument("--mem-limit-gb", type=float, default=None)
    p_srv.set_defaults(func=_cmd_serve)

    p_bench = sub.add_parser("bench", help="Benchmark EXL3 Metal kernels on Apple Silicon")
    p_bench.add_argument("--bpw", type=float, default=2.5)
    p_bench.add_argument("--in-features", type=int, default=4096)
    p_bench.add_argument("--out-features", type=int, default=12288)
    p_bench.add_argument("--layers", type=int, default=16)
    p_bench.add_argument("--batch", type=int, default=1)
    p_bench.add_argument("--iters", type=int, default=10)
    p_bench.set_defaults(func=_cmd_bench)

    args = parser.parse_args(argv)
    step = getattr(args, "prefill_step_size", 1024)
    if step < 1:
        parser.error("--prefill-step-size must be positive")
    if step != 1024 and args.speculative == "none" and not args.draft_model:
        parser.error("--prefill-step-size requires speculative decoding")
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
