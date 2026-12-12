# mlx-exl3

Native Apple Silicon (**MLX + custom fused Metal kernels**) inference runtime and OpenAI-compatible server for **ExLlamaV3 (EXL3)** quantized models.

## Highlights

- **Zero-materialization Metal decode & Multi-Row (`M=2..4`) verification:** Custom fused Metal kernels decode EXL3 trellis tiles on the fly using pure 32-bit funnel-shift extraction, factored SWAR `mul1` decoding (`0x3C00` raw `half2` + native `float2` FMA), automatic Split-K for narrow-N / deep-K projections, **Multi-Row `M=2..4` GEMV** (decoding each weight tile once across all `M` tokens for speculative verification at `0.98×–1.66×` the cost of `M=1`), and fused post-Hadamard (`H_128`) + `svh` + bias epilogues.
- **Lossless Speculative Decoding & Native GLM-5.3-Flash MTP:**
  - **Native `layers.45` MTP head** (`--speculative mtp` / `auto`, plus optional `--mtp-path` sidecar `.safetensors` for checkpoints that stripped `layers.45`): auto-detected from safetensors keys, supporting both EXL3 dense and 288-expert EXL3 MoE weights inside MTP (`2.5 ms/tok` MTP step, **`80.7%`** live acceptance → **`26.5 tok/s`** on GLM-5.3-Flash!).
  - **Zero-RAM N-gram prompt-lookup drafter** (`--speculative ngram` / `auto`): works out-of-the-box on any EXL3 checkpoint (including checkpoints with stripped MTP heads), achieving `1.54×` lossless speedup (`126.2 → 193.8 tok/s`, `85.4%` draft acceptance, bit-exact greedy match) on code-editing workloads.
  - **External draft models** (`--draft-model`) + exact **O(1) KDA & KPool-DSA cache rollback** and exact greedy / rejection-sampling verification.
- **Zero-page-cache `F_NOCACHE` streaming loader:** On macOS, checkpoints ≥ 16 GB stream directly from `.safetensors` via `F_NOCACHE` `os.pread` into block-major `[N_blocks, K_tiles, 8, packed_u16]` buffers (`~3.8 GB/s`, `1.0×` RAM footprint, zero macOS file-cache duplication).
- **Full EXL3 format parity:** Supports all 3 procedural codebooks (`3inst`, `mcg`, `mul1`), all integer bitrates (`1–8 bpw`), and half-integer bitrates (`1.5`, `2.5`, `3.5 bpw`).
- **Fused MoE & Dense SwiGLU pipelines:**
  - 3-kernel fused MoE (`hadamard_128_dual_broadcast_indexed` + register-halved `exl3_moe_gate_up_swiglu_prehad` + `exl3_moe_gemv_post_had`).
  - Split-K parallel dense MLP (`hadamard_128_dual` + `exl3_dense_gate_up_swiglu_prehad` running `gate` and `up` concurrently across all GPU cores).
- **Built-in `qwen4_moe` (`Qwen4-35B-A3B`) architecture:** Supports `Mia-AiLab/Qwen4-35B-A3B-EXL3-2.5bpw` (`13.7–14.5 GB` active GPU RAM) with 4-stream GatedResidual hyper-connections, mega-fused 30-layer Gated DeltaNet (GDN) linear attention, 10-layer QSA sparse attention + fused partial RoPE, zero-copy `np.memmap` Per-Layer Embeddings (**both** 41 GB BF16 safetensors shards **and** compact 11 GB `engram-IQ4_NL.gguf_file` via auto-discovery or `MLX_EXL3_PLE_GGUF`), 256-expert EXL3 MoE + fused Q6 shared expert/router, native hyper-connection MTP (`K=2`), greedy coarse-to-fine exact-6bit `lm_head`, and strict fast-path `ContextCopy`.
- **Built-in `glm5_next` (`GLM-5.3-Flash`) architecture:** Supports `Mia-AiLab/GLM-5.3-Flash-EXL3-2.5bpw` with cross-layer fused `mhc_apply + next mhc_proj` + 16-lane SIMD Sinkhorn-Knopp + RMSNorm + fused KDA `qkv_proj` pre-Hadamard, **mega-fused Metal KDA** (`conv1d+silu + forget_gate + sigmoid(beta) + L2-norm + KDA state recurrence + o_norm + o_proj pre-Hadamard` in a single Metal dispatch per layer with optional per-step rollback states), absorbed KPool-DSA NoPE MLA (`s <= 8`), and 288-expert MoE + shared expert alongside all `mlx-lm` architectures.
- **OpenAI-compatible server (Spark Bench v7.1 verified):** Ready for **Hermes Agent**, OpenAI SDKs, and agentic harnesses (`/v1/models`, `/v1/chat/completions`, `/v1/completions` with `<think>` → `reasoning_content`, GLM-5 XML & JSON `<tool_call>` parsing, exact multi-turn `PrefixCacheState` KV/KDA/MTP reuse, SSE disconnect abort, `max_completion_tokens`, `stream_options.include_usage`, and automatic startup Metal warmup).
- **macOS memory guardrails:** Automatically caps MLX memory/cache limits relative to your Mac's `max_recommended_working_set_size` (override via `MLX_EXL3_MEM_LIMIT_GB` or `--mem-limit-gb`).

## Official Spark Bench v7.1 Evaluation (`85 / 85` Scenarios, Uncapped, 65K Context)

Evaluated **`Mia-AiLab/GLM-5.3-Flash-EXL3-2.5bpw`** + **`1.80 GB` native `layers.45` EXL3 MTP** (`--speculative mtp --draft-tokens 1`) on a single **Apple M4 Max (128 GB)** via `mlx-exl3 serve` (`v7.1-full-uncapped`, 87/87 golden gate, adaptive repeats, `seed=1000`, `wall_timeout=1800s`, **29.5 hours continuous uptime**, **0.0% transport error rate**, **0 unclosed think** across both runs):

| Metric | Thinking OFF (`Reasoning Effort: Low`) | Thinking ON (`Reasoning Effort: Max`) | Notes |
| --- | ---: | ---: | --- |
| **TrueScore** | **85.0 / 100** (⭐⭐⭐⭐ B) | **70.9 / 100** (⭐⭐⭐ C) | 85% Capability + 15% Calibration |
| **Capability** | **84.6** | 66.7 | Thinking ON hit `1800s` wall timeouts on `Visual` & `Long Gen` |
| **Calibration** | 87.5 | **94.5** | Safety jumped `83.8% → 95.7%` under `Max` |
| **Reliability / Floor Gate** | `94.0` / `90.5%` (`19/21`) | `93.6` / **`95.2%` (`20/21`)** | Pass@1 (≥50%): **96.5%** (OFF) / 83.5% (ON) |
| **Median Turn Latency / Duration** | **16.43s** / `5h 50m` | 79.69s / `23h 31m` | `4.85×` lower median latency on `Low` |
| **Transport Errors** | **0.0%** | **0.0%** | `Run Valid = yes` on both full 85-scenario runs |

- **Thinking OFF (`Low`) domain highlights:** **Code `97.5%`** (`14`) · **Agentic `93.9%`** (`12`) · **Structured `98.6%`** (`5`) · **Robustness `100.0%`** (`4`) · **Composition/Classification `100.0%`** (`3`) · **Instruction `93.7%`** (`9`) · **Planning `91.2%`** (`5`) · **Visual `90.1%`** (`5` Chromium-rendered) · **Long Context `89.0%`** (`LC-03..06` all `1.00`, `107/107` fields) · **Safety `83.8%`** (`11`) · **Long Gen `63.4%`** (`LG-02` `0.99`, `LG-06` `0.97`, `LG-05` `0.87`).
- **Thinking ON (`Max`) domain highlights:** **Long Context `100.0%`** (all 5 scenarios `1.00 / 1.00`) · **Structured `100.0%`** (verified perfect) · **Planning `97.0%`** · **Safety `95.7%`** · **Code `89.6%`** (`CODE-06..12` all `1.00`, `CODE-04` hit `1800s` wall timeout) · **Visual `9.7%`** & **Long Gen `5.7%`** (30K–35K-token `<think>` plans exceeded the `1800s` wall timeout at ~26 tok/s).

## Benchmarks (Apple M4 Max 128 GB & Base M4 Mac mini 24 GB)

- **`Mia-AiLab/Qwen4-35B-A3B-EXL3-2.5bpw` (35B MoE / 3B active, `13.7–14.5 GB` active GPU RAM, native MTP `K=2`, greedy):**
  - **Mac Studio (M4 Max 128 GB, BF16 mmap PLE):**
    - Short prompts (200 tok): **`197.36 tok/s`** JSON (Think OFF), **`193.26 tok/s`** Fibonacci (Think OFF, `80.9%` acc), **`191.90 tok/s`** Quicksort (Think ON, `78.8%` acc) — `600/600` bit-exact greedy parity vs full 6-bit `lm_head`
    - Long outputs (1.3K–1.9K tok): **`165.22 tok/s`** Python (Think OFF), **`174.05 tok/s`** Python (Think ON), **`174.22 tok/s`** 25-record JSON (Think OFF)
    - Long context (21K / 42K / 65K prompt tokens, 50%-depth needle): **`96.02 / 80.18 / 73.88 tok/s`** decode, **`502–543 tok/s`** prefill (`16.0–17.2 GB` peak GPU RAM)
  - **Base Mac mini (M4 24 GB, 13.6 GB non-PLE EXL3 shards + 11 GB `engram-IQ4_NL.gguf_file` PLE, ~zero swap):**
    - Short prompts (200 tok): **`53.1–58.6 tok/s`** cold PLE / **`60.4–69.8 tok/s`** warm PLE (`33.0–34.9 tok/s` with MTP off; `13.67 GB` active / `13.95 GB` peak GPU RAM)
    - Long outputs (1.3K–1.9K tok): **`61.77 tok/s`** Python (Think OFF, **+29.9%** vs `llama.cpp` `GSQ-RCO-IQ3_XXS` `47.56`), **`56.69 tok/s`** 25-record JSON (**+33.0%** vs `42.61`)
    - Long context (21K / 42K prompt tokens, 2/2 needle PASS): **`32.69 / 28.57 tok/s`** decode, **`158–162 tok/s`** prefill (`16.0–16.5 GB` peak GPU RAM; note: batched EXL3 prefill and long-context QSA/MTP decode are not yet tuned, so `llama.cpp` currently leads on 21K–42K prefill at `240–245 tok/s`)

- **`Mia-AiLab/GLM-5.3-Flash-EXL3-2.5bpw` (320B MoE / 18B active, `96.73 GB`, `36,547` EXL3 layers):**
  - **Native `layers.45` EXL3 MTP (`--speculative mtp --mtp-path ...`, `1.80 GB` sidecar):** **`26.24–26.47 tok/s`** decode (**`2.32×`** vs `11.4 tok/s` baseline; **`78.7–80.7%`** draft acceptance, `2.52 ms` MTP step, `105.61 GB` peak RAM)
  - **Standard `M=1` decode:** **`23.75 tok/s`** decode (**`2.08×`** vs `11.4 tok/s` baseline; `48.2s` cold load, `12.1s` Metal warmup, `103.56 GB` peak RAM)
  - **Prompt prefill:** **`49.2–53.0 tok/s`** short prompt (32–34 tok) / **`66.7–67.6 tok/s`** longer prompt (214–322 tok, **6.76×** vs `10.0 tok/s` baseline)
  - **Multi-Row Speculative Verify Scaling (live 96.73 GB model):** `M=2` **`1.37×`**, `M=3` **`1.69×`**, `M=4` **`2.07×`** (and Multi-Row fused `42×` Shared Expert `gate+up`: `M=2` **`0.96×`**, `M=3` **`0.97×`** of `M=1`!)
- **`turboderp/Llama-3.2-1B-Instruct-exl3` (`4.0bpw`, `1.13 GB`):**
  - **`~260–271 tok/s`** short decode, **`636 tok/s`** prompt, `1.80 GB` peak RAM
  - **Code-editing speculative decode (`--speculative ngram --draft-tokens 3`):** `126.2 tok/s` (`M=1`) → **`193.8 tok/s`** (**1.54× faster**, `85.4%` acceptance, 100% exact greedy token match)
- **Custom Metal microbenchmarks (Apple M4 Max):**
  - Fused MoE `gate+up+SwiGLU+pre-Hadamard` (`2.5 bpw mul1`): **~175–178 GB/s**
  - Split-K `o_proj` (`5 bpw mul1`, `8192/16384→4096`): **~282–290 GB/s** (`+23%` to `+38%`)
  - `lm_head` (`6 bpw mul1`, `4096×154880`): **~363–372 GB/s** (`M=1: 1.41 ms` vs **Multi-Row `M=4: 1.74 ms`**, only `1.24×` for 4 tokens!)
  - Multi-Row EXL3 GEMV (`M=4` vs `M=1` on GLM-5.3-Flash shapes): `Dense 2.5bpw 4096×12288` **`0.98×`**, `lm_head 6bpw` **`1.24×`**, `KDA qkv_proj 5bpw` **`1.65×`**, `KDA o_proj 5bpw` **`1.66×`** (**2.3–2.6× faster** than un-batched `M=4`)
  - 90× fused mHC + RMSNorm + pre-Hadamard (`hc_mult=4`): `31.83 ms` → **`4.40 ms/tok`** (**7.2× faster**, eliminates 34 KDA `qkv_proj` pre-Hadamard dispatches)
  - 34× Mega-fused KDA (`conv1d+silu + forget_gate + beta + recurrence + o_norm + o_proj preHad`): `4.35 ms` → **`1.71–2.86 ms/tok`** (eliminates **374 dispatches/tok**; `M=4` with rollback snapshots: **`5.30 ms`**, `1.85×` for 4 tokens)

## Installation

```bash
uv sync --extra dev
```

## Quick Start

### Qwen4-35B-A3B EXL3 + MLX Q6 V2 on Apple Silicon

The [V2 bundle](https://huggingface.co/raulwesche/Qwen4-35B-A3B-EXL3-2.65bpw-MLX-V2) loads directly. No recipe patch, additional V1 download or `--dense-q6` flag is needed. From this checkout:

```bash
MODEL=raulwesche/Qwen4-35B-A3B-EXL3-2.65bpw-MLX-V2
uv run mlx-exl3 info "$MODEL"
uv run mlx-exl3 serve "$MODEL" --host 127.0.0.1 --port 8091 \
  --model-id qwen4-exl3-v2 --speculative mtp --draft-tokens 2 --prefill-step-size 4096
```

For a local copy, pass the directory containing `mlx-exl3-v2.json`, **not** `exl3/` (base weights only). The loader checks the Q6 file hash and checkpoint fingerprint before using all 160 direct projections. Look for `Direct MLX Q6/g64: 160 projections` on startup. A missing or corrupt overlay fails loading instead of silently running the base checkpoint.

`--prefill-step-size` applies to speculative `generate` and `serve`. The default is still 1,024 tokens; 4,096 trades higher temporary memory for lower first-token latency on the tested M4 Max. See the [Mac recipe and measurements](https://github.com/Weschera/Qwen4-35B-A3B-EXL3-2.56bpw-Mac). Standard EXL3 directories keep their existing loading path. For a standalone Q6 overlay on a matching Qwen4 base, use `--dense-q6 PATH` instead of a V2 bundle.

### 1. Run a real EXL3 model from Hugging Face
```bash
uv run mlx-exl3 generate turboderp/Llama-3.2-1B-Instruct-exl3 --revision 4.0bpw \
  -p "Explain trellis quantization in 2 sentences."
```

### 2. Inspect or serve `Mia-AiLab/GLM-5.3-Flash-EXL3-2.5bpw` (~95.2 GB text weights)
On a 128 GB Mac Studio, make sure your Metal wired memory limit is raised (e.g., `sudo sysctl iogpu.wired_limit_mb=122880` for 120 GB), then:
```bash
# Standard M=1 server
uv run mlx-exl3 serve Mia-AiLab/GLM-5.3-Flash-EXL3-2.5bpw --host 127.0.0.1 --port 8000

# With lossless speculative decoding (auto uses native layers.45 MTP if present, else zero-RAM N-gram)
uv run mlx-exl3 serve Mia-AiLab/GLM-5.3-Flash-EXL3-2.5bpw --speculative auto

# Or bolt on a standalone layers.45 EXL3 MTP sidecar file (e.g., extracted from an MTP-enabled GLM-5.3-Flash EXL3 repo)
uv run mlx-exl3 serve Mia-AiLab/GLM-5.3-Flash-EXL3-2.5bpw --mtp-path ~/.cache/mlx-exl3/glm53_mtp_layer45_exl3.safetensors --speculative mtp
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
