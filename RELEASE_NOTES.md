# pcore-infer v3.8.1 — Fix Gemma 4 31B / SWA Hybrid VRAM Offload & Model-Load Guard

`pcore-infer v3.8.1` fixes a critical KV-cache estimation bug that prevented models with array-valued `attention.head_count_kv` and sliding-window attention (notably **Gemma 4 31B IT**) from offloading layers to GPU VRAM in `Hybrid` mode, and blocks chat sends while a model switch is still loading.

## What's Changed

### Per-Layer & Sliding-Window KV-Cache Estimation (`src/offload_plan.hpp`, `src/hardware_auto.hpp`)
- **Array-valued `attention.head_count_kv` support:** Added `read_gguf_u32_arr()` so GGUF models storing per-layer KV head counts as arrays (e.g., Gemma 4 31B IT) are read accurately instead of falling back to `attention.head_count`.
- **Sliding-window & SWA head-dim support:** Added `read_gguf_bool_arr()` for `attention.sliding_window_pattern` (plus integer pattern fallback), `attention.sliding_window`, `attention.key_length_swa`, and `attention.value_length_swa`. SWA layers are sized using `min(n_ctx, sliding_window + 512)` instead of full `n_ctx`.
- **`shared_kv_layers` exclusion:** `estimate_kv_mb()` now counts only KV-owning layers (`n_layer - shared_kv_layers`).
- **Impact:** Previously, `Gemma 4 31B IT` overestimated Q8_0 KV cache as ~16 GB, wiping out the 12 GB GPU budget and leaving ~7–8 GB of VRAM unused (~0.2–1.0 tok/s on CPU). Now `plan_hybrid()` fills the available GPU VRAM properly while keeping the 1,200 MB OS reserve.

### Model-Switch Send Guard (`src/web_server.hpp`)
- **`POST /v1/chat/completions` returns `409 Conflict` while `dl.busy`:** Prevents prompts sent during a live model switch from queueing behind `engine.load()` or logging as `Local model`.
- **UI input lock while loading/switching:** Disables the chat input and `Send` button (with `"Loading model, please wait..."` placeholder) while a model load or download is active, and guards against sending when no model is loaded.

### Release Packages
- **`pcore-infer-windows-x64-vulkan.zip`**: Prebuilt Windows x64 **Vulkan GPU/iGPU** build (supports dynamic Hybrid, GPU-Only, and CPU-Only modes).
- **`pcore-infer-windows-x64.zip`**: Prebuilt Windows x64 CPU-only build (`AVX2/FMA/F16C`).
- **`pcore-infer-linux-x64.tar.gz`**: Prebuilt Linux x64 CPU-only build (`AVX2/FMA/F16C`).
- **`SHA256SUMS.txt`**: SHA-256 checksums for all archives.



