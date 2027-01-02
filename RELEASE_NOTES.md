# pcore-infer v4.0.0 — CUDA Release, Vision (`mtmd`), Partial MoE GPU Offload & Upgraded UI

`pcore-infer v4.0.0` is a major release adding a prebuilt Windows CUDA package, multimodal Vision & file attachments, partial MoE GPU expert offloading, lossless speculative rejection sampling for `temperature > 0`, safe cancellable downloads, and a modular, upgraded web UI.

## What's Changed

### Windows CUDA Release (`package-windows-cuda`)
- Added an official **`pcore-infer-windows-x64-cuda.zip`** build (CUDA 12.4, `sm_75`/`sm_80`/`sm_86`/`sm_89`, `GGML_CUDA_NO_VMM=ON`) with `cudart64_12.dll`, `cublas64_12.dll`, and `cublasLt64_12.dll` bundled alongside `pcore-infer.exe` and `pcore-core.exe`.

### Vision & File Attachments (`mtmd`)
- Integrated `llama.cpp`'s `mtmd` library (`PCORE_ENABLE_MTMD=ON`, `MTMD_VIDEO=OFF`, linked only to `pcore-infer`; standalone `pcore-core` and `pcore-core-test` remain zero-dependency).
- Added verified 1-click Unsloth `mmproj-F16.gguf` Vision projector presets for **Gemma 4** (`E2B`, `E4B`, `26B-A4B`, `31B`) and **Qwen3.5** (`4B`, `9B`, `27B`), plus `--mmproj <path>` on the CLI and a header **`Vision ON` / `+ Vision`** control.
- Attach images (`jpg`, `png`, `gif`, `bmp`, `webp` auto-converted via `<canvas>`) and text/code files (`<= 64 KB`) via the **`+`** button, **`Ctrl+V`** paste, or **Drag & Drop**.
- Added OpenAI-style multimodal `content` array parsing (`text` + base64 `image_url`) to `POST /v1/chat/completions` (max 4 images/msg, 16 MB/image) powered by `nlohmann::json`.

### Performance & Engine Upgrades
- **Partial MoE GPU Expert Offloading (`src/offload_plan.hpp`, `src/engine_core.hpp`):** After active attention, router, shared-expert, `output.weight`, and KV-cache tensors are placed on the GPU, remaining VRAM budget is filled with contiguous MoE expert layers (`blk.0..N.ffn_*_exps.weight`) before spilling remaining layers to pinned P-Cores.
- **Lossless Speculative Rejection Sampling (`temperature > 0`):** Drafted tokens are now accepted with probability `p(g)` and resampled from the normalized residual distribution on rejection, preserving the exact target top-p distribution while keeping drafting active during non-greedy generation.
- **Smart `mlock` (non-Apple):** Restricts `LLAMA_LOAD_MODE_MMAP_MLOCK` to partial/CPU loads with generous free RAM (`<= half available RAM` and `<= 12 GB`) to prevent memory pressure.
- **TTFT Telemetry:** Added `ttft_ms` to `GenerationStats`, `pcore_stats` (streaming and non-streaming), and message stats in the UI.

### Upgraded Modular Web UI & Safe Downloader
- Extracted the frontend into [`web/index.html`](web/index.html), [`web/styles.css`](web/styles.css), and [`web/app.js`](web/app.js), embedded as byte-array literals via [`cmake/embed_web.cmake`](cmake/embed_web.cmake) (permanently eliminates MSVC `C2026` literal size limits).
- Added a **live GPU/VRAM header pill** (layer count, MoE GPU expert count, estimated VRAM usage).
- Added **Edit & Resend**, **Copy**, and **Regenerate** actions per message, plus sidebar **Search**, **Rename**, and **Export `.md`**.
- Upgraded offline **Markdown** rendering (`h1`–`h6`, ordered/unordered lists, `hr`, blockquotes, GFM tables, safe links, code copy) and **offline Unicode math** (`$$`, `\[`, `$`, `\(`, skipping currency like `$100` and `$100–$200`).
- Added a **Context Size** selector (`Auto`/`2048`–`32768`) with live **Apply & Reload Model**.
- Replaced shell-based `curl` calls with direct argv-based process spawning (`CreateProcessA` on Windows, `fork`/`execvp` on POSIX), adding **Cancel Download** (retains `.part` for Resume) and **Custom Hugging Face GGUF URL** / `owner/repo/file.gguf` downloads.

### Release Packages
- **`pcore-infer-windows-x64-cuda.zip`**: Prebuilt Windows x64 **NVIDIA CUDA 12.4** build with runtime DLLs bundled (recommended for RTX GPUs).
- **`pcore-infer-windows-x64-vulkan.zip`**: Prebuilt Windows x64 **Vulkan GPU/iGPU** build (NVIDIA, AMD, Intel).
- **`pcore-infer-windows-x64.zip`**: Prebuilt Windows x64 CPU-only build (`AVX2/FMA/F16C`).
- **`pcore-infer-linux-x64.tar.gz`**: Prebuilt Linux x64 CPU-only build (`AVX2/FMA/F16C`).
- **`SHA256SUMS.txt`**: SHA-256 checksums for all archives.
