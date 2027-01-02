# pcore-infer — Fast Local GGUF LLM Chat (Hybrid GPU/CPU, Speculative Drafting, Jinja2) & Standalone Engine

[![Latest Release](https://img.shields.io/github/v/release/Burimuri/pcore-infer?label=release)](https://github.com/Burimuri/pcore-infer/releases/latest)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
![C++20](https://img.shields.io/badge/C%2B%2B-20-blue.svg)
![Backends](https://img.shields.io/badge/backends-Vulkan%20%7C%20CUDA%20%7C%20Metal%20%7C%20AVX2%20%7C%20AVX--512%20%7C%20NEON-informational)

Local LLM chat for GGUF models in C++20. **`pcore-infer`** provides a browser chat UI, a CLI, and an OpenAI-style streaming API built on top of `llama.cpp` + `llama-common`. **`pcore-core`** is a separate, zero-dependency CPU inference engine with its own GGUF loader, tokenizer, and transformer implementation. The browser chat does **not** use `pcore-core`.

## Highlights (`v4.1.0`)

- **Phase-Aware Dual P+E Threadpools (`ggml_threadpool`):** Uses all physical **P+E cores** for prompt prefill (`>= 16` new tokens) and Vision evaluation, then pauses the batch pool and switches strictly to pinned **P-Cores** for low-latency Decode & Speculative Verify. Lazy-resumed draft pool sleeps when idle or auto-paused.
- **CPU_REPACK Fix + RAM Guard:** Sets `no_host = true` + `use_extra_bufts` (when CPU-resident weights fit within 80% of free RAM) so `llama.cpp` keeps CPU-resident dense layers and MoE experts in AVX2/AVX-512/NEON `CPU_REPACK` buffers instead of downgrading under `mmap`.
- **Compact SWA KV & Auto KV Q4_0:** Disables `swa_full` (`cparams.swa_full = false`) so Sliding-Window Attention models (Gemma 4, Gemma 3n, gpt-oss) allocate compact KV caches matching the VRAM planner, and adds **Auto (Smart)** KV quantization (`Q4_0` chosen automatically only when it fits more GPU layers/experts).
- **Real Linux P/E-Core Topology & Multi-GPU Reserve Scaling:** Parses Linux sysfs (`core_cpus_list` / `thread_siblings_list` + `cpu_core/cpus`) for exact physical P/E-core detection, dynamically refreshes `MemAvailable`, scales VRAM reserve for multi-GPU setups, and reports active CPU SIMD ISA (`AVX2`, `AVX-512`, `NEON`).
- **Adaptive Batch/uBatch & Instant Abort:** Tunes `n_batch`/`n_ubatch` per compute residency (`2048/1024` full-GPU fast, `1024/512` hybrid, `512/512` CPU-only), enables `n_seq_max=1`, `no_perf=true`, `op_offload=true`, and wires `abort_callback` for immediate mid-decode cancellation.
- **Turbo `pcore-core v2.0` (Standalone, Zero Dependencies):** Upgraded to **FP16 KV-cache** (50% less KV RAM & bandwidth with AVX2/F16C & NEON `dot_f32_f16`/`axpy_f32_f16`), fused **`project_qkv`** (1 barrier instead of 3), fused **`project_gate_up_silu`** (eliminates `hb2_` buffer + serial `exp`), SIMD `rmsnorm`, and 2-block software prefetching in `Q4_0`/`Q8_0` dot products.
- **Hardware & Efficiency Telemetry UI:** Adds a compact live strip inside Settings (`CPU P+E + ISA`, free/total RAM, GPU VRAM, `KV` mode, `CPU_REPACK`, `SWA Compact`, `Batch/uBatch`) and enriches the header GPU pill tooltip.
- **Prebuilt Windows CUDA (with `ccache` CI) + Vulkan + CPU Releases:** Ships `pcore-infer-windows-x64-cuda.zip` (CUDA 12.4 runtime DLLs bundled), Vulkan GPU/iGPU, and Windows/Linux CPU-only builds, with `mtmd` Vision support, partial MoE GPU offloading, lossless speculative rejection sampling, and universal Jinja2 chat templates.

## Download Prebuilt Binaries

Go to [GitHub Releases](https://github.com/Burimuri/pcore-infer/releases) and download the **archive for your operating system** (not "Source code"). Each archive includes `pcore-infer`, `pcore-core`, this README, and third-party license notices — no model weights are included. SHA-256 checksums are attached to each release (`SHA256SUMS.txt`).

- **Windows x64 (NVIDIA CUDA — recommended for RTX GPUs):** `pcore-infer-windows-x64-cuda.zip` — CUDA 12.4 (`sm_75`/`sm_80`/`sm_86`/`sm_89`) with `cudart64_12.dll`, `cublas64_12.dll`, and `cublasLt64_12.dll` bundled. Requires an NVIDIA driver compatible with CUDA 12.4.
- **Windows x64 (Vulkan GPU/iGPU — AMD / Intel / NVIDIA):** `pcore-infer-windows-x64-vulkan.zip` — supports live `Hybrid`, `GPU Only`, and `CPU Only` modes without installing CUDA.
- **Windows x64 (CPU-only):** `pcore-infer-windows-x64.zip` (`AVX2/FMA/F16C`).
- **Linux x64 (CPU-only):** `pcore-infer-linux-x64.tar.gz` (`AVX2/FMA/F16C`).

Extract the archive and run `.\pcore-infer.exe` (Windows) or `./pcore-infer` (Linux).

## Quick Start: Windows (CPU & Vulkan GPU)

Prerequisites: x64 PC, C++20 compiler (e.g. Visual Studio 2022 with "Desktop development with C++"), CMake, Git, and a compatible GGUF model. For Vulkan GPU acceleration, install the LunarG Vulkan SDK (`VULKAN_SDK`). An internet connection is required on the first CMake configure unless the [dependencies](third_party/README.md) are already staged locally.

In PowerShell inside the cloned repository directory:

```powershell
# CPU build (AVX2/FMA/F16C)
cmake -S . -B build -DPCORE_ENABLE_VULKAN=OFF -DPCORE_ENABLE_CUDA=OFF
cmake --build build --config Release --target pcore-infer

# Optional: Vulkan GPU hybrid build (requires LunarG Vulkan SDK)
cmake -S . -B build-vulkan -DPCORE_ENABLE_VULKAN=ON -DPCORE_ENABLE_CUDA=OFF
cmake --build build-vulkan --config Release --target pcore-infer

# Download a sample model and start the web UI
New-Item -ItemType Directory -Force models | Out-Null
curl.exe -fL 'https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/main/qwen2.5-1.5b-instruct-q4_0.gguf' -o models/qwen2.5-1.5b-instruct-q4_0.gguf
.\build\Release\pcore-infer.exe --mode cpu -m models/qwen2.5-1.5b-instruct-q4_0.gguf
```

The server listens on `127.0.0.1:8080`. Open `http://localhost:8080` in your browser. The paths above apply to multi-config generators such as Visual Studio; with single-config generators like Ninja (`-DCMAKE_BUILD_TYPE=Release`), binaries are placed directly in `build/`. Models and local builds are **not** included in this repository. The example model download is approximately 1 GB; model licenses are listed on the respective [model page](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF).

### CMake Build Options

| Option | Default | Description |
| --- | --- | --- |
| `PCORE_ENABLE_VULKAN` | `ON` *(Linux/Windows)*, `OFF` *(macOS)* | Enable Vulkan dGPU/iGPU backend |
| `PCORE_ENABLE_METAL` | `ON` *(macOS)*, `OFF` *(other)* | Enable Apple Metal GPU backend with embedded shaders |
| `PCORE_ENABLE_CUDA` | `OFF` | Enable NVIDIA CUDA backend |
| `PCORE_ENABLE_MTMD` | `ON` | Enable multimodal Vision support via `llama.cpp` `mtmd` (images only, no ffmpeg video dependency) |
| `PCORE_ENABLE_AVX512` | `OFF` | Enable `GGML_AVX512` and AVX-512 kernels in `pcore-core` (x86_64) |
| `GGML_NATIVE` | `ON` | Tune `llama.cpp` for the build machine CPU |

## Quick Start: macOS (Apple Silicon M1–M5, Metal)

CMake enables **Apple Metal** with embedded shaders (`GGML_METAL_EMBED_LIBRARY=ON`) automatically on macOS — no Vulkan SDK required. `pcore-infer` offloads the full model and draft onto Unified Memory (`ngl=999`, zero-copy `mmap` without `mlock`) and detects exact P-cores (`hw.perflevel0.physicalcpu` + `QOS_CLASS_USER_INTERACTIVE`), while `pcore-core` accelerates `Q4_0` and `Q8_0` with **ARM NEON** and hardware FP16:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target pcore-infer pcore-core -j
./build/pcore-infer
```

### CLI and Streaming API

```powershell
.\build\Release\pcore-infer.exe --cpu-only -m models/qwen2.5-1.5b-instruct-q4_0.gguf -p "Name three planets." -n 32
```

| Option | Description |
| --- | --- |
| `-m`, `-md`, `--mmproj` | Main model, optional neural draft model (matching tokenizer), and optional Vision projector (`mmproj-F16.gguf`) |
| `-p`, `-n` | CLI prompt and maximum number of new tokens to generate |
| `-c`, `--host`, `--port` | Context size, bind address (default `127.0.0.1`), and local HTTP server port |
| `--mode` | Compute mode: `hybrid` (default, dynamic VRAM split + P-Cores), `gpu`, or `cpu` |
| `--cpu-only` | Backward-compatible alias for `--mode cpu` |
| `--quality` | Speed/quality preset: `fast`, `balanced` (default), or `max` |
| `--kv-q4` | Use `Q4_0` KV-cache instead of `Q8_0` (halves KV RAM/VRAM for long contexts) |
| `--no-draft` | Disable all draft proposals (equivalent to `--draft-mode off`) |
| `--draft-mode` | Drafting mode: `auto` (default, pauses neural draft if slower), `ngram`, `neural`, or `off` |
| `--temp`, `--top-p` | Sampling temperature (default `0.0` = greedy drafting; `> 0` uses lossless rejection sampling) and nucleus Top-P (default `0.90`) |
| `--conf` | Minimum confidence threshold for neural draft proposals (default: `0.60`) |

#### Compute Modes

- **`hybrid` (default):** Dynamically queries free VRAM via ggml's backend device API (`VK_EXT_memory_budget` on Vulkan, `cudaMemGetInfo` on CUDA) and reserves **1,200 MB** for the OS/driver to avoid spilling into slow shared GPU memory.
  - **Small/medium models (`<= ~4B` Q4 that fit in free VRAM):** Full GPU offload (`ngl = 999`) with lightweight N-gram drafting (skips loading an extra draft model unless `--draft-mode neural` is set explicitly).
  - **MoE models larger than free VRAM (any GPU size):** Keeps Attention, Router, Shared Experts, KV-cache, and `output.weight` on the GPU, packs as many MoE expert layers (`blk.0..N.ffn_*_exps.weight`) onto the GPU as remaining VRAM allows, and offloads only the remaining experts to pinned P-Cores.
  - **Large dense models:** Places maximum layers + KV-cache on the GPU (without tearing `shared_kv_layers` groups such as Gemma 4) with the remainder on pinned P-Cores + 2-stage speculative drafting.
- **`gpu`:** Full offload of main and draft models (`ngl = 999`) with CPU MoE overrides disabled, keeping Flash Attention, `Q8_0`/`Q4_0` KV-cache, and 2-stage speculative drafting active. Prints a clear warning instead of silently failing if free VRAM is smaller than the estimated requirement.
- **`cpu`:** `ngl_main = 0`, `ngl_draft = 0` on pinned P-Cores with 2-stage drafting.
- **macOS (Apple Silicon):** Keeps Unified Memory Metal full offload (`ngl = 999`, no `mlock`, `hw.perflevel0.physicalcpu`).
- **Linux Multi-Socket:** Uses `GGML_NUMA_STRATEGY_DISTRIBUTE` and displays detected NUMA node counts in the startup log and header badge.

#### Speed / Quality Presets

Switchable mid-chat next to the input box (without reloading the model) and persisted in `localStorage`:

- **`fast`:** Disables reasoning natively via the model's Jinja2 template (`enable_thinking = false` for Gemma 4, Qwen3/3.5, SmolLM3, GLM-4.7, DeepSeek-R1, etc.), uses aggressive drafting (`conf = 0.45`), and caps `max_tokens` at `512`.
- **`balanced` (default):** Normal reasoning and adaptive auto-drafting.
- **`max` (`Max Quality`):** Full reasoning enabled with conservative drafting (`conf = 0.75`) and a generous `max_tokens` floor (`>= 2048`).

The browser UI includes a collapsible **Saved Chats** sidebar (search, rename, `.md` export, persisted in `chats.json` and `localStorage`, per-chat `lastModel` tracking), a header **Live GPU/VRAM pill** and **Change Model** quick switcher, a **Vision** badge / 1-click **`+ Vision`** activator, a **Compute Mode** switch (`Hybrid (GPU + CPU)` | `GPU Only` | `CPU Only`), the **Fast | Balanced | Max Quality** switch next to the input box, image & text/code attachments (button, `Ctrl+V`, drag-and-drop), message **Edit & Resend** / **Copy** / **Regenerate**, a **Custom Hugging Face GGUF URL** bar with cancellable resumable downloads, a **Settings** drawer (System Prompt, Drafting Mode, Context Size + live reload, KV-Cache Quant, Max Tokens, Temperature, Top-P, Auto-switch), offline **Markdown + GFM tables + Unicode math**, collapsible model-agnostic reasoning blocks, **Stop** cancellation, live `tok/s` + `TTFT` stats, automatic `models/*.gguf` detection, and 1-click deletion.

`GET /v1/models` exposes the local model as `local`. `POST /v1/chat/completions` supports OpenAI multimodal `content` arrays (`text` + base64 `image_url`), SSE streaming (`stream: true`, default, with `pcore_stats` including `ttft_ms`) and non-streaming JSON responses (`stream: false`), plus optional `max_tokens`, `temperature`, `top_p`, `draft_mode`, `quality` (`fast|balanced|max`), `compute_mode` (`hybrid|gpu|cpu`), and CORS preflight (`OPTIONS`). Example while the server is running (Bash):

```bash
curl -N http://localhost:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"local","messages":[{"role":"user","content":"Name three planets."}],"quality":"fast","compute_mode":"hybrid","stream":true}'
```

Full OpenAI API compatibility is not claimed. The web presets download models from the internet; with a local GGUF file, inference requires no external model service.

## Architecture

| Component | Responsibility |
| --- | --- |
| [`src/engine_core.hpp`](src/engine_core.hpp) | llama.cpp + `llama-common` Jinja2 chat templates, optional `mtmd` Vision evaluation, partial MoE expert overrides, smart `mlock`, lossless speculative rejection sampling (`temp > 0`), TTFT telemetry, KV prefix cache, and cancellation |
| [`src/offload_plan.hpp`](src/offload_plan.hpp) | Pure VRAM budget planner (1,200 MB reserve, small full-GPU N-gram fast path, shared-KV/recurrent/MLA sizing, partial MoE GPU expert layer packing, draft-vs-main priority) |
| [`src/zero_draft.hpp`](src/zero_draft.hpp) | Direct prompt-suffix lookup (4-/3-gram verbatim spans) with hash-map N-gram fallback |
| [`src/hardware_auto.hpp`](src/hardware_auto.hpp) | Runtime ggml GPU/VRAM probing, GGUF layout + `shared_kv_layers` inspection, Linux NUMA node count, `ComputeMode` detection, and hardware summary |
| [`src/web_server.hpp`](src/web_server.hpp) | Embedded asset serving, `nlohmann::json` OpenAI/multimodal API, safe argv-based cancellable downloader, custom HF URL endpoint, Vision `+ Vision` reload endpoint, and 47 model presets |
| [`web/`](web/) + [`cmake/embed_web.cmake`](cmake/embed_web.cmake) | Modular offline frontend (`index.html`, `styles.css`, `app.js`) compiled into `web_assets.hpp` byte arrays (eliminates MSVC `C2026` literal limits) |
| [`src/core/`](src/core/) | Standalone zero-dependency CPU engine: GGUF loader, byte-BPE tokenizer, thread pool, AVX2/AVX-512/NEON kernels, transformer, and tiled prompt prefill |

CMake supports Vulkan (`PCORE_ENABLE_VULKAN`, enabled by default on Windows/Linux), CUDA (`PCORE_ENABLE_CUDA`, disabled by default), Metal (enabled by default on macOS), Vision (`PCORE_ENABLE_MTMD`, enabled by default), and AVX-512 (`PCORE_ENABLE_AVX512`, disabled by default for full AVX2 compatibility). The measurements below cover Windows x64, with a Vulkan Hybrid comparison and separate CPU-only drafting benchmarks.

## Benchmarks and Reproduction

### Vulkan Hybrid vs CPU: Qwen3-30B-A3B on an RTX 4070 Ti

**Hybrid delivered the first visible output sooner in all 8 paired comparisons:** median **322 ms** versus **688 ms** on CPU. The advantage did not always last through the full 64-token response.

| Fixed prompt | Hybrid: time to 64 tokens | CPU: time to 64 tokens | Hybrid finished first |
| --- | ---: | ---: | ---: |
| Merge two sorted lists in Python | 7.1 s | 22.4 s | 4/4 pairs |
| Explain CPU cache and memory bandwidth | 11.1 s | 11.1 s | 2/4 pairs |

**Setup:** [v3.7.0 Windows Vulkan binary](https://github.com/Burimuri/pcore-infer/releases/tag/v3.7.0), i9-14900KF, RTX 4070 Ti (12 GB, driver 621.01), Qwen3-30B-A3B + Qwen3-0.6B draft (both `Q4_K_M`), 2,048-token context. Both modes used the same binary and default drafting policy. Hybrid kept the MoE expert tensors on the CPU and placed the draft on the GPU; CPU-only used 8 pinned P-cores.

**Method:** Four pairs per prompt, with each mode going first twice per prompt. Before each timed request, the mode was warmed up with a separate 12-token request and the chat cache was reset. Times are medians measured at the local streaming client, from request start to first or last visible content; model loading is excluded. All 16 runs generated 64 tokens. This supports Hybrid for lower first-output latency on this setup, not a general speedup across prompts or GPUs. [Exact prompts, run order, offload plans and per-run timings (JSON)](benchmarks/v3.7.0-rtx4070ti-moe.json).

### CPU-only benchmark setup

Intel Core i9-14900KF (8 P-cores pinned, `draft_threads=4`), 63.8 GB DDR5 RAM, Windows 11 Pro (`10.0.26300`), CPU-only Release build with Clang 20.1.7 (`-DGGML_NATIVE=ON`, `-DGGML_OPENMP=OFF`).

- **Settings:** `--tokens 96 --reps 3 --ctx 2048 --conf 0.60` (median of 3 warm runs; model load time excluded). Throughput measures generation **after** the first token.
- **Scenarios:** `text` (normal prose prompt), `code` (C++20 refactoring prompt), and `follow` (multi-turn cached follow-up reusing 160–161 prompt tokens).
- **Commits:** `Qwen2.5-14B-Instruct`, `Llama-3.1-8B-Instruct`, and `pcore-core` were measured on commit `db340bc` (`llama.cpp v1.2.0`). `Qwen3-30B-A3B` was measured on the same machine on commit `765e916` (`llama.cpp b6500`). Greedy prefix match reflects minor FP batch-size tie-flips in `llama.cpp`'s matmul kernels (`--strict-exact` is available in `pcore-chat-bench`).

### Qwen2.5-14B-Instruct (`Q4_K_M`) + Qwen2.5-0.5B-Instruct (`Q4_K_M`) Draft (Dense, ~28:1)

| Scenario | Prompt / Cached / New | Mode | TTFT (ms) | Decode (tok/s) | Speedup vs Off | Draft Hits / Proposed | Acceptance (%) | Greedy Match |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| text | 42 / 0 / 96 | off | 690.3 | 6.3 | 1.00x | 0 / 0 | - | 96/96 |
| text | 42 / 0 / 96 | ngram | 718.2 | 7.1 | 1.12x | 10 / 38 | 26.3% | 13/96 |
| text | 42 / 0 / 96 | ngram+neural | 670.7 | **8.2** | **1.30x** | 38 / 74 | 51.4% | 17/96 |
| code | 458 / 0 / 96 | off | 6799.0 | 5.6 | 1.00x | 0 / 0 | - | 96/96 |
| code | 458 / 0 / 96 | ngram | 6897.1 | 8.0 | 1.43x | 41 / 104 | 39.4% | 96/96 |
| code | 458 / 0 / 96 | ngram+neural | 6776.9 | **10.4** | **1.84x** | 67 / 128 | 52.3% | **96/96** |
| follow | 183 / 161 / 64 | off | 474.0 | 6.3 | 1.00x | 0 / 0 | - | 64/64 |
| follow | 183 / 161 / 64 | ngram | 433.1 | 7.6 | 1.20x | 22 / 83 | 26.5% | 64/64 |
| follow | 183 / 161 / 64 | ngram+neural | 479.9 | **8.5** | **1.34x** | 34 / 114 | 29.8% | 53/64 |

### Llama-3.1-8B-Instruct (`Q4_K_M`) + Llama-3.2-1B-Instruct (`Q4_K_M`) Draft (Dense, 8:1)

| Scenario | Prompt / Cached / New | Mode | TTFT (ms) | Decode (tok/s) | Speedup vs Off | Draft Hits / Proposed | Acceptance (%) | Greedy Match |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| text | 44 / 0 / 96 | off | 337.9 | 12.6 | 1.00x | 0 / 0 | - | 96/96 |
| text | 44 / 0 / 96 | ngram | 356.8 | 13.0 | 1.04x | 11 / 40 | 27.5% | 96/96 |
| text | 44 / 0 / 96 | ngram+neural | 348.2 | **15.2** | **1.21x** | 59 / 100 | 59.0% | 82/96 |
| code | 459 / 0 / 96 | off | 3601.8 | 11.8 | 1.00x | 0 / 0 | - | 96/96 |
| code | 459 / 0 / 96 | ngram | 3621.0 | **19.0** | **1.61x** | 56 / 141 | 39.7% | 79/96 |
| code | 459 / 0 / 96 | ngram+neural | 3550.4 | 15.9 | 1.34x | 75 / 148 | 50.7% | 79/96 |
| follow | 182 / 160 / 64 | off | 230.7 | **12.2** | 1.00x | 0 / 0 | - | 64/64 |
| follow | 182 / 160 / 64 | ngram | 227.3 | 11.7 | 0.95x | 4 / 35 | 11.4% | 27/64 |
| follow | 182 / 160 / 64 | ngram+neural | 225.1 | 11.5 | 0.94x | 30 / 75 | 40.0% | 27/64 |

### Qwen3-30B-A3B (`Q4_K_M`) + Qwen3-0.6B (`Q4_K_M`) Draft (MoE, ~3B active / ~5:1 active ratio)

| Scenario | Prompt / Cached / New | Mode | TTFT (ms) | Decode (tok/s) | Speedup vs Off | Draft Hits / Proposed | Acceptance (%) | Greedy Match |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| text | 42 / 0 / 96 | off | 389.7 | 23.3 | 1.00x | 0 / 0 | - | 96/96 |
| text | 42 / 0 / 96 | ngram | 382.5 | **24.3** | **1.04x** | 18 / 51 | 35.3% | 71/96 |
| text | 42 / 0 / 96 | ngram+neural | 432.8 | 18.9 | 0.81x | 60 / 136 | 44.1% | 71/96 |
| code | 458 / 0 / 96 | off | 4053.3 | **21.8** | 1.00x | 0 / 0 | - | 96/96 |
| code | 458 / 0 / 96 | ngram | 4093.8 | 21.1 | 0.97x | 19 / 55 | 34.5% | 96/96 |
| code | 458 / 0 / 96 | ngram+neural | 3971.1 | 16.3 | 0.75x | 68 / 130 | 52.3% | 36/96 |
| follow | 183 / 161 / 64 | off | 258.2 | **24.0** | 1.00x | 0 / 0 | - | 64/64 |
| follow | 183 / 161 / 64 | ngram | 251.7 | **24.0** | 1.00x | 10 / 25 | 40.0% | 15/64 |
| follow | 183 / 161 / 64 | ngram+neural | 249.0 | 17.2 | 0.72x | 41 / 94 | 43.6% | 15/64 |

**Key Takeaways:**
- High-ratio dense models (`Qwen2.5-14B` + `0.5B`, ~28:1) gain across every scenario with 2-stage drafting: **1.30x** on prose, **1.34x** on cached multi-turn, and **1.84x (10.4 tok/s, 96/96 exact greedy match)** on C++ code refactoring.
- Cross-family Llama (`Llama-3.1-8B` + `1B`, 8:1) reaches **1.21x (15.2 tok/s, 59.0% acceptance)** on prose with neural drafting and **1.61x (19.0 tok/s)** on code refactoring with zero-overhead N-gram drafting alone.
- Sparse MoE models (`Qwen3-30B-A3B`, ~3B active parameters) already run at **21.8–24.3 tok/s** on DDR5; because the active-parameter ratio to `Qwen3-0.6B` is only ~5:1, zero-overhead N-gram slightly helps prose (**24.3 tok/s**, 1.04x) while a 0.6B neural draft adds net latency (0.72x–0.81x).

### Standalone Engine `pcore-core` (`Qwen2.5-0.5B-Instruct`, `Q4_0` & `Q8_0`)

65 prompt tokens / 8 decode steps (median of 3 runs, identical greedy IDs verified) plus end-to-end `pcore-core` run (9 prompt tokens, 32 generated tokens, 8 P-cores pinned):

| Quant | Serial Prefill (ms) | Tiled Prefill (ms) | Prefill Speedup | 8-Step Decode: Serial / Batch (ms) | End-to-End Prefill (tok/s) | End-to-End Decode (tok/s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Q4_0` | 866.3 | **217.3** | **3.99x** | 107.5 / 109.6 | 105.0 | 65.6 |
| `Q8_0` | 751.1 | **293.2** | **2.56x** | 77.2 / 104.4 | 81.3 | **71.3** |

### Reproduction

Run [`scripts/run_benchmarks.ps1`](scripts/run_benchmarks.ps1) on Windows to reproduce the suite (results, Markdown tables, and raw CSV are written to git-ignored `benchmark-results.md`):

```powershell
# Default pairs: Qwen3-30B-A3B + Qwen3-0.6B, Qwen2.5-14B + Qwen2.5-0.5B,
# Llama-3.1-8B + Llama-3.2-1B (all Q4_K_M), plus pcore-core (Q4_0 & Q8_0)
.\scripts\run_benchmarks.ps1

# Include Llama-3.3-70B-Instruct (Q4_K_M, ~42.5 GB download)
.\scripts\run_benchmarks.ps1 -Include70B

# Run specific pairs only
.\scripts\run_benchmarks.ps1 -Pairs qwen2.5-14b,llama3.1-8b -SkipCore

# Compare cpu vs. hybrid vs. gpu using a Vulkan build (requires Vulkan SDK)
.\scripts\run_benchmarks.ps1 -Vulkan -Pairs qwen2.5-14b,llama3.1-8b -SkipCore
```

You can also invoke `pcore-chat-bench` directly with `--tokens N --reps R --ctx C --conf F --mode cpu|hybrid|gpu --label NAME --strict-exact`. `pcore-core-test` verifies the tokenizer and compares serial versus tiled prompt prefill. Building `pcore-core` standalone requires neither llama.cpp nor any downloads: run `cl /O2 /arch:AVX2 /std:c++20 /EHsc /I src src/core/main_core.cpp /Fe:pcore-core.exe` in an x64 Developer PowerShell.

## Docker (Linux x64 CPU)

Build and run the lean multi-stage CPU container image with a `/models` volume for local GGUF files (port `8080`):

```bash
docker build -t pcore-infer .
docker run --rm -p 8080:8080 -v "${PWD}/models:/models" pcore-infer
```

The container runs `pcore-infer --host 0.0.0.0 --port 8080 --mode cpu` and symlinks `/app/models` to `/models`.

## License and Third-Party Notices

First-party project code is licensed under the [MIT License](LICENSE). The chat binary uses [llama.cpp](https://github.com/ggml-org/llama.cpp) and [cpp-httplib](https://github.com/yhirose/cpp-httplib); pinned versions and offline build instructions are documented in [third_party/README.md](third_party/README.md). Dependencies and model weights are governed by their respective licenses.
