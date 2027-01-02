# pcore-infer v4.1.0 — Hardware Synergy Engine

`pcore-infer v4.1.0` deepens CPU, RAM, GPU, and Hybrid synergy across both the main `llama.cpp`-based runtime and the standalone zero-dependency `pcore-core v2.0` engine.

## What's Changed

### Dual Phase-Aware Threadpools (`src/cpu_topology.hpp`, `src/engine_core.hpp`, `src/main.cpp`)
- **Real Linux P/E-Core Topology Detection:** Parses `/sys/devices/system/cpu/cpu*/topology/core_cpus_list` (fallback `thread_siblings_list`) and `/sys/devices/cpu_core/cpus` to detect exact physical cores and Intel Hybrid P/E-cores (sorted P-Cores first).
- **Phase-Aware `ggml_threadpool` Switching:**
  - `tp_batch_` uses **all physical P+E cores** during prompt prefill (`>= 16` new tokens) and Vision evaluation.
  - `tp_decode_` pins **Decode & Speculative Verify** strictly to **P-Cores** (with `GGML_SCHED_PRIO_HIGH` on Windows and `poll=50` when CPU executes weights).
  - `tp_draft_` is lazily resumed only when neural drafting runs and paused immediately on auto-pause or request exit.
  - Process-wide affinity pinning is now macOS-only (QoS) so Windows/Linux `tp_batch_` can utilize E-Cores freely.
- **Windows >64-Core Safety Guard:** Clears `cpumask` and disables `strict_cpu` when fewer than `n_threads` logical IDs fit inside the 64-bit mask so threads are never oversubscribed.

### `CPU_REPACK` Fix, Compact SWA KV & Smart Offload (`src/offload_plan.hpp`, `src/hardware_auto.hpp`, `src/engine_core.hpp`)
- **CPU_REPACK + RAM Guard:** Fixed an upstream `llama.cpp` interaction where `use_mmap` downgraded `GPU_Host`/`CPU_REPACK` buffers back to plain CPU when `no_host == false`. When CPU-resident weights fit within 80% of free RAM, `pcore-infer` now sets `no_host = true` and `use_extra_bufts = true` to keep dense CPU layers and MoE experts in repacked SIMD buffers; when RAM is tight, it falls back safely to zero-copy `mmap`.
- **Compact Sliding-Window KV (`cparams.swa_full = false`):** Stops `llama.cpp` from allocating full `n_ctx` KV buffers on SWA layers (Gemma 4, Gemma 3n, gpt-oss), aligning real VRAM usage with `estimate_kv_mb()`.
- **Auto KV Q4_0 (`plan_hybrid_smart`):** Adds **`Auto (Smart)`** KV quantization (`kv_mode=auto`, default in the UI & CLI when `--kv-q4` is not passed). Upgrades KV to `Q4_0` automatically only when it allows full GPU offload or fits noticeably more GPU layers/MoE experts.
- **Multi-GPU Reserve & Live RAM/SIMD Detection:** Refreshes `MemAvailable` dynamically, scales the VRAM safety reserve for multi-GPU setups (`+400 MB` per extra GPU), detects active CPU SIMD ISA (`ggml_cpu_has_*`), and reports `cpu_resident_mb`.
- **Adaptive Batch/uBatch & Instant Abort:** Selects `2048/1024` for fast full-GPU loads (CUDA, Metal, or `>= 6 GB` free VRAM), `1024/512` for Hybrid, and `512/512` for CPU-only. Enables `n_seq_max = 1`, `no_perf = true`, `op_offload = true`, `offload_kqv`, and wires `abort_callback` for immediate cancellation mid-decode.

### Turbo `pcore-core v2.0` (`src/core/kernels.hpp`, `src/core/transformer.hpp`, `src/core/main_core.cpp`)
- **FP16 KV-Cache:** Halves KV memory footprint and memory bandwidth using hardware-accelerated `fp32_to_fp16` / `vec_fp32_to_fp16` / `dot_f32_f16` / `axpy_f32_f16` (AVX2+FMA+F16C, ARM NEON, and exact IEEE 754 scalar fallback).
- **Fused Operators:** Added `project_qkv()` (single thread barrier instead of 3) and `project_gate_up_silu()` (single barrier, register-fused SiLU, removes `hb2_` buffer and serial `std::exp` loop).
- **SIMD `rmsnorm` & Prefetching:** Vectorized `rmsnorm` (AVX2/NEON) and added 2-block-ahead software prefetching in `dot_q4_0_rows` and `dot_q8_0_rows` (AVX2 & NEON). Remains 100% standalone with zero external dependencies.

### Web UI Telemetry & CI Acceleration (`src/web_server.hpp`, `web/*`, `.github/workflows/release.yml`)
- **3-Way KV-Cache Quant Selector:** `Auto (Smart)` (default) | `Q8_0 (Max Quality)` | `Q4_0 (Save VRAM)` with backward-compatible `localStorage` migration and `kv_mode` API support (`kv_q4=1/0` remains supported).
- **Hardware & Efficiency Telemetry:** Added a live telemetry strip inside Settings (`CPU P+E + ISA`, free/total RAM, GPU count/VRAM, effective `KV` mode, `CPU_REPACK`, `SWA Compact`, `Batch/uBatch`) and enriched the header GPU pill tooltip.
- **CUDA CI Caching:** Added `ggml-org/ccache-action@v1.2.28` + CMake compiler launchers to `package-windows-cuda` to accelerate future CUDA releases.

### Release Packages
- **`pcore-infer-windows-x64-cuda.zip`**: Prebuilt Windows x64 **NVIDIA CUDA 12.4** build with runtime DLLs bundled (`cudart64_12.dll`, `cublas64_12.dll`, `cublasLt64_12.dll`).
- **`pcore-infer-windows-x64-vulkan.zip`**: Prebuilt Windows x64 **Vulkan GPU/iGPU** build (NVIDIA, AMD, Intel).
- **`pcore-infer-windows-x64.zip`**: Prebuilt Windows x64 CPU-only build (`AVX2/FMA/F16C`).
- **`pcore-infer-linux-x64.tar.gz`**: Prebuilt Linux x64 CPU-only build (`AVX2/FMA/F16C`).
- **`SHA256SUMS.txt`**: SHA-256 checksums for all archives.
