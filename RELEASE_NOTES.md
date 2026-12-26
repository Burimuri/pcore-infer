# pcore-infer v3.3.0 — Apple Silicon Metal/NEON, Engine Turbo & Windows Vulkan GPU

`pcore-infer v3.3.0` brings full **Apple Silicon (M1–M5)** Unified Memory & ARM NEON optimization, cross-platform engine speedups, a **turbocharged `pcore-core` standalone engine**, and a new **Windows x64 Vulkan GPU** release package.

## What's Changed

### Apple Silicon (M1–M5) & macOS
- **Full Metal Unified Memory offload (`src/hardware_auto.hpp`):** macOS now uses `ngl = 999` for both main and draft models (instead of falling into the Vulkan 16-layer split) and estimates available working memory as `2/3` of Unified Memory.
- **No `mlock` on macOS (`src/engine_core.hpp`):** Always uses zero-copy `LLAMA_LOAD_MODE_MMAP` on Apple Silicon to prevent memory pressure and swap thrashing.
- **Exact P-core detection & QoS scheduling (`src/cpu_topology.hpp`):** Reads `hw.perflevel0.physicalcpu` (no erroneous SMT `/2` division on M-series chips) and enables `QOS_CLASS_USER_INTERACTIVE` via `pthread_set_qos_class_self_np()`.
- **Metal default & embedded shaders (`CMakeLists.txt`):** On macOS, `PCORE_ENABLE_VULKAN` defaults to `OFF` and `PCORE_ENABLE_METAL` + `GGML_METAL_EMBED_LIBRARY` default to `ON` — `cmake -S . -B build` works out of the box with no Vulkan SDK and embeds shaders directly inside the binary.

### Cross-Platform Engine Speedups (`pcore-infer`)
- **16-token Prompt-Lookup N-Gram:** Stage-1 direct suffix lookup can now propose up to 16 verbatim tokens per RAM pass (up from `adaptive_k`), maximizing speedups on code refactoring, JSON, and summarization.
- **Fast Top-2 shortcut in `sample_conf()`:** Skips all `std::exp()` calls whenever the top logit leads by `>= 12.0` and narrows the tail cutoff to `-10.0`, removing redundant CPU work during neural drafting.
- **Dynamic confidence tuning (`--draft-mode auto`):** Automatically relaxes or tightens `conf_threshold` (`0.45`–`0.78`) based on live neural draft acceptance rates.
- **Persistent `ZeroModelDrafter`:** Reuses the observed N-gram table across chat turns instead of rehashing the entire conversation on every message.
- **Endless KV-cache context shifting:** Shifts out older mid-conversation KV entries while preserving the initial prompt prefix when hitting `n_ctx` (plus graceful prompt truncation on oversized prompts).
- **Bigger prefill batch & Linux NUMA:** Raises `n_batch` to `1024` (`n_ubatch = 512`) and enables `llama_numa_init(GGML_NUMA_STRATEGY_DISTRIBUTE)` on Linux multi-CCD/multi-socket CPUs.
- **Selectable `Q4_0` KV-cache (`--kv-q4` + UI Settings):** Halves KV-cache RAM for long contexts with a browser Settings dropdown persisted in `localStorage`.

### Standalone Engine Turbo (`pcore-core`)
- **ARM NEON SIMD (`src/core/kernels.hpp`):** Full `vfmaq_f32` NEON kernels for both `Q4_0` and `Q8_0` (`N=1` decode and `N=4` tiled prefill) on Apple Silicon / ARM64.
- **AVX2 + 4-token tiling for `Q8_0`:** `dot_q8_0_rows<N>` is no longer scalar — `Q8_0` now uses the same AVX2/NEON + 4-token weight reuse as `Q4_0`.
- **Hardware FP16 conversion (`F16C` / ARM `__fp16`):** Replaces software bit-shifting for every quant block scale with a single hardware instruction (`-mf16c` enabled on x86_64 GCC/Clang).
- **Precomputed RoPE table (`RopeCache`):** Computes `cos`/`sin` tables once on model load instead of calling `std::pow`/`std::sin`/`std::cos` for every layer, head, and token.
- **Spin-wait `ThreadPool`:** Uses a short pause/yield spin-wait before sleeping on the condition variable and only signals sleeping workers, cutting per-layer sync overhead.

### New Release Packages
- **`pcore-infer-windows-x64-vulkan.zip`** *(NEW)*: Prebuilt Windows x64 **Vulkan GPU/iGPU** hybrid build (works on NVIDIA, AMD, and Intel GPUs without installing CUDA).
- **`pcore-infer-windows-x64.zip`**: Prebuilt Windows x64 CPU-only build (`AVX2/FMA/F16C`).
- **`pcore-infer-linux-x64.tar.gz`**: Prebuilt Linux x64 CPU-only build (`AVX2/FMA/F16C`).
- **`SHA256SUMS.txt`**: SHA-256 checksums for all archives.
- *Note:* Prebuilt macOS Apple Silicon (`arm64`) binaries remain opt-in in GitHub Actions due to hosted macOS runner capacity constraints; macOS users can build cleanly in 3 commands (see `README.md`).
