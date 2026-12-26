# pcore-infer v3.4.0 — Compute Modes, Speed/Quality Presets, Vulkan Benchmarks & Docker

`pcore-infer v3.4.0` introduces selectable **Hybrid / GPU-Only / CPU-Only compute modes** with dynamic VRAM budgeting, mid-chat **Fast / Balanced / Max Quality** presets, **Vulkan compute-mode benchmarking**, and a lean multi-stage **Docker** image.

## What's Changed

### Dynamic Compute Modes (`src/offload_plan.hpp`, `src/hardware_auto.hpp`, `src/engine_core.hpp`, `src/main.cpp`)
- **Added `ComputeMode` enum (`HYBRID_AUTO`, `GPU_ONLY`, `CPU_ONLY`):** Configurable via `--mode hybrid|gpu|cpu` (default: `hybrid`). `--cpu-only` remains a backward-compatible alias for `--mode cpu`.
- **Runtime ggml GPU & VRAM detection (bug fix):** Replaced the dead `#if defined(GGML_USE_CUDA)` compile-time branch (which was private to ggml targets and never defined in `pcore-infer`) with runtime detection via `ggml_backend_dev_memory()` (`VK_EXT_memory_budget` on Vulkan, `cudaMemGetInfo` on CUDA). Headless `--cpu-only` invocations skip GPU probing so CI smoke tests never initialize GPU drivers.
- **`HYBRID_AUTO` dynamic VRAM planner (`src/offload_plan.hpp`):**
  - Reserves **1,200 MB** of free VRAM for the OS/driver to avoid spilling into slow shared GPU memory on Windows.
  - Places the draft model and KV-cache on the GPU first, then computes `n_gpu_layers` for the main model from the remaining VRAM using GGUF header tensor layout inspection.
  - On 4–12 GB GPUs, offloads MoE expert tensors (`blk\..*\.ffn_.*_exps\.weight`) to pinned P-Cores automatically.
- **`GPU_ONLY`:** Offloads main and draft models (`ngl = 999`) with CPU MoE overrides disabled, keeping Flash Attention, `Q8_0`/`Q4_0` KV-cache, and 2-stage speculative drafting active. Emits a clear warning instead of failing silently when free VRAM is smaller than the estimated model requirement.
- **`CPU_ONLY`:** `ngl_main = 0`, `ngl_draft = 0` on pinned P-Cores with 2-stage drafting.
- **macOS Apple Silicon preserved:** Unified Memory Metal full offload (`ngl = 999`, no `mlock`, `hw.perflevel0.physicalcpu`) remains unchanged.
- **Added `--host` flag:** Defaults to `127.0.0.1` for local desktop use; supports `--host 0.0.0.0` for Docker/LAN hosting.
- **Added `--quality fast|balanced|max` flag** for CLI mode and `InferenceEngine::reload()` for live mode switching.

### Web UI & OpenAI-Compatible API (`src/web_server.hpp`)
- **Compute Mode segmented control (`Hybrid (GPU + CPU)` | `GPU Only` | `CPU Only`):** Placed in the header; disables GPU/Hybrid with an informative tooltip on CPU-only builds or systems without a detected GPU. Dynamically updates the header hardware badge (e.g., `Hybrid: Vulkan GPU + 8 P-Cores` or `CPU-Only: 8 P-Cores`) with offload details and VRAM warning indicator.
- **Speed / Quality segmented control (`Fast` | `Balanced` | `Max Quality`):** Placed right next to the chat input and switchable mid-chat without reloading the model:
  - `Fast`: Disables `<think>` reasoning (appends `/no_think` for Qwen3 and closes `<think>` tags on think-capable chat templates), uses aggressive drafting (`conf = 0.45`), and compact defaults (`max_tokens <= 512`).
  - `Balanced` (default): Normal reasoning and adaptive auto-drafting.
  - `Max Quality`: Full reasoning enabled, conservative drafting (`conf = 0.75`), and larger `max_tokens` floor (`>= 2048`).
- **Persistence & API fields:** Both controls persist in `localStorage`. Added `POST /api/set_mode?mode=...`, extended `/api/info` with compute-mode & VRAM metadata, and exposed optional `quality` and `compute_mode` fields on `POST /v1/chat/completions` (also echoed in `pcore_stats`).
- **MSVC string-literal safety:** Split the new UI JavaScript into `kChatHtmlScript3` so every raw HTML literal remains well below MSVC's 16 KB limit (`C2026`).

### Vulkan Compute-Mode Benchmarks (`src/bench_chat.cpp`, `scripts/run_benchmarks.ps1`)
- Added `--mode cpu|hybrid|gpu` to `pcore-chat-bench`, measuring VRAM usage (free VRAM delta across loads) and emitting machine-readable `VRAM,` and `SUMMARY,` rows.
- Added `-Vulkan` (plus `-VulkanBuildDir` and `-Modes`) to `scripts/run_benchmarks.ps1` to configure/build the Vulkan binary and generate a Markdown comparison table for `cpu` vs. `hybrid` vs. `gpu` (TTFT, decode tok/s, speedup vs. CPU, GPU layers, and VRAM used).

### Docker Support (`Dockerfile`, `.dockerignore`)
- Added a lean multi-stage `Dockerfile` (Ubuntu 24.04 builder → slim runtime) compiling the Linux x64 Release CPU build of `pcore-infer` with port `8080` exposed and a `/models` volume (symlinked to `/app/models`).
- Added `.dockerignore` excluding build directories, local models, archives, and IDE metadata.

### Release Packages
- **`pcore-infer-windows-x64-vulkan.zip`**: Prebuilt Windows x64 **Vulkan GPU/iGPU** build (supports dynamic Hybrid, GPU-Only, and CPU-Only modes).
- **`pcore-infer-windows-x64.zip`**: Prebuilt Windows x64 CPU-only build (`AVX2/FMA/F16C`).
- **`pcore-infer-linux-x64.tar.gz`**: Prebuilt Linux x64 CPU-only build (`AVX2/FMA/F16C`).
- **`SHA256SUMS.txt`**: SHA-256 checksums for all archives.
