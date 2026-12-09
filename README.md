# mlx-exl3

Native Apple Silicon (**MLX + custom fused Metal kernels**) inference runtime and OpenAI-compatible server for **ExLlamaV3 (EXL3)** quantized models.

## Highlights

- **Zero-materialization Metal decode:** Custom fused Metal kernels decode EXL3 trellis tiles on the fly using pure 32-bit funnel-shift extraction, factored SWAR `mul1` decoding (`0x3C00` raw `half2` + native `float2` FMA), automatic Split-K for narrow-N / deep-K projections, and fused post-Hadamard (`H_128`) + `svh` + bias epilogues.
- **Zero-page-cache `F_NOCACHE` streaming loader:** On macOS, checkpoints ≥ 16 GB stream directly from `.safetensors` via `F_NOCACHE` `os.pread` into block-major `[N_blocks, K_tiles, 8, packed_u16]` buffers (`~3.8 GB/s`, `1.0×` RAM footprint, zero macOS file-cache duplication).
- **Full EXL3 format parity:** Supports all 3 procedural codebooks (`3inst`, `mcg`, `mul1`), all integer bitrates (`1–8 bpw`), and half-integer bitrates (`1.5`, `2.5`, `3.5 bpw`).
- **Fused MoE & Dense SwiGLU pipelines:**
  - 3-kernel fused MoE (`hadamard_128_dual_broadcast_indexed` + register-halved `exl3_moe_gate_up_swiglu_prehad` + `exl3_moe_gemv_post_had`).
  - Split-K parallel dense MLP (`hadamard_128_dual` + `exl3_dense_gate_up_swiglu_prehad` running `gate` and `up` concurrently across all GPU cores).
- **Built-in `glm5_next` (`GLM-5.3-Flash`) architecture:** Supports `Mia-AiLab/GLM-5.3-Flash-EXL3-2.5bpw` with cross-layer fused `mhc_apply + next mhc_proj` + 16-lane SIMD Sinkhorn-Knopp + RMSNorm, single-pass register-resident Metal KDA linear attention, absorbed KPool-DSA NoPE MLA, and 288-expert MoE + shared expert alongside all `mlx-lm` architectures.
- **OpenAI-compatible server:** Ready for **Hermes Agent**, OpenAI SDKs, and local UIs (`/v1/models`, `/v1/chat/completions` & `/v1/completions` with full SSE streaming, `max_completion_tokens`, `stream_options.include_usage`, and automatic startup Metal warmup).
- **macOS memory guardrails:** Automatically caps MLX memory/cache limits relative to your Mac's `max_recommended_working_set_size` (override via `MLX_EXL3_MEM_LIMIT_GB` or `--mem-limit-gb`).

## Benchmarks (Apple M4 Max, 128 GB, `iogpu.wired_limit_mb=122880`)

- **`Mia-AiLab/GLM-5.3-Flash-EXL3-2.5bpw` (320B MoE / 18B active, `96.73 GB`, `36,547` EXL3 layers):**
  - **`22.2–22.3 tok/s`** decode (up from `11.4 tok/s` baseline -> **1.96× faster**)
  - **`33.9 tok/s`** short prompt (34 tok) / **`67.6 tok/s`** longer prompt (322 tok, **6.76×** vs `10.0 tok/s` baseline)
  - **`103.62 GB`** peak RAM (down from `107.76 GB`)
- **`turboderp/Llama-3.2-1B-Instruct-exl3` (`4.0bpw`, `1.13 GB`):**
  - **`~260–271 tok/s`** decode, **`636 tok/s`** prompt, `1.80 GB` peak RAM
- **Custom Metal microbenchmarks (`M=1`, Apple M4 Max):**
  - Fused MoE `gate+up+SwiGLU+pre-Hadamard` (`2.5 bpw mul1`): **~175–178 GB/s**
  - Split-K `o_proj` (`5 bpw mul1`, `8192/16384→4096`): **~282–290 GB/s** (`+23%` to `+38%`)
  - `lm_head` (`6 bpw mul1`, `4096×154880`): **~363–372 GB/s**
  - 90× fused mHC + RMSNorm (`hc_mult=4`): `31.83 ms` → **`4.40 ms/tok`** (**7.2× faster**, `360 → 180` dispatches)
  - 34× KDA linear attention (`128×128` state): `5.16 ms` → **`1.74 ms/tok`** (**3.0× faster**)

## Installation

```bash
uv sync --extra dev
```

## Quick Start

### 1. Run a real EXL3 model from Hugging Face
```bash
uv run mlx-exl3 generate turboderp/Llama-3.2-1B-Instruct-exl3 --revision 4.0bpw \
  -p "Explain trellis quantization in 2 sentences."
```

### 2. Inspect or serve `Mia-AiLab/GLM-5.3-Flash-EXL3-2.5bpw` (~95.2 GB text weights)
On a 128 GB Mac Studio, make sure your Metal wired memory limit is raised (e.g., `sudo sysctl iogpu.wired_limit_mb=122880` for 120 GB), then:
```bash
uv run mlx-exl3 serve Mia-AiLab/GLM-5.3-Flash-EXL3-2.5bpw --host 127.0.0.1 --port 8000
```

Point Hermes Agent or any OpenAI SDK at `http://127.0.0.1:8000/v1`.

### 3. Benchmark Metal kernels
```bash
uv run mlx-exl3 bench --bpw 2.5
```

### 4. Run Tests
```bash
uv run pytest -v
```
