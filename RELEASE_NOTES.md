# pcore-infer v3.7.0 — Smarter Hybrid Offloading, Shared-KV Protection, AVX-512 & NUMA Info

`pcore-infer v3.7.0` builds on `v3.6.0` (preserving `Saved Chats`, live compute-mode switching, and universal Jinja2 chat templates) with smarter hybrid offloading for both small and large models, shared-KV protection, optional AVX-512 compilation, and Linux NUMA node reporting.

## What's Changed

### Smarter Hybrid Offloading (`src/offload_plan.hpp`, `src/hardware_auto.hpp`, `src/engine_core.hpp`)
- **Size-agnostic MoE expert offloading:** Replaced the fixed `4–12 GB` GPU-size restriction with `main.is_moe && (main_file_mb > budget)`. Large MoE models (e.g., `Qwen3-30B-A3B`) now keep Attention, Router, Shared Experts, KV-cache, and `output.weight` on the GPU and offload only `blk\..*\.ffn_.*_exps\.weight` to pinned P-Cores on **any** GPU where the full model does not fit (including 16 GB+ GPUs).
- **Shared-KV protection (`shared_kv_layers`):** Reads `<arch>.attention.shared_kv_layers` from GGUF metadata and aligns hybrid splits to `n_layer - shared_kv_layers` so models with shared KV caches (e.g., Gemma 4) are not torn across CPU and GPU.
- **Small full-GPU N-gram fast path (`<= 4200 MB`):** When a small/medium model (`<= ~4B` Q4) fits completely in free VRAM (minus the `1,200 MB` OS reserve), `HYBRID_AUTO` runs it with `ngl = 999` and skips loading an extra neural draft model to keep GPU latency low with N-gram drafting. Passing `--draft-mode neural` explicitly (or running `pcore-chat-bench`) disables auto-skip.

### Build Options & Multi-Socket Linux Info (`CMakeLists.txt`, `src/hardware_auto.hpp`, `src/main.cpp`, `src/web_server.hpp`)
- **Optional `-DPCORE_ENABLE_AVX512=ON` (default `OFF`):** Enables `GGML_AVX512` and compiles `pcore-core` / `pcore-core-test` with `/arch:AVX512` (MSVC) or `-mavx512f -mavx512bw -mavx512dq -mavx512vl -mfma -mf16c` (GCC/Clang), while keeping AVX2 as the portable default.
- **Linux NUMA node reporting:** Counts `/sys/devices/system/node/node[0-9]*` alongside the existing `GGML_NUMA_STRATEGY_DISTRIBUTE` setup, logs it at startup, appends `| N NUMA` to the hardware summary badge when `> 1`, and exposes `numa_nodes` and `skip_neural_draft` in `/api/info`.
- *Note:* `SetThreadGroupAffinity` for Windows `>64`-thread Dual-Socket servers was intentionally omitted because it applies per thread (not per process) and does not pin `llama.cpp`'s internal worker pool without deeper threading changes.

### Release Packages
- **`pcore-infer-windows-x64-vulkan.zip`**: Prebuilt Windows x64 **Vulkan GPU/iGPU** build (supports dynamic Hybrid, GPU-Only, and CPU-Only modes).
- **`pcore-infer-windows-x64.zip`**: Prebuilt Windows x64 CPU-only build (`AVX2/FMA/F16C`).
- **`pcore-infer-linux-x64.tar.gz`**: Prebuilt Linux x64 CPU-only build (`AVX2/FMA/F16C`).
- **`SHA256SUMS.txt`**: SHA-256 checksums for all archives.
