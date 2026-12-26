# pcore-infer v3.5.0 — Persistent Chat History, Mode-Switch Fix & Gemma 4 Chat Template

`pcore-infer v3.5.0` fixes two important bugs reported on Windows and adds **persistent saved chat history with per-model tracking** so you can revisit and continue any chat with the same or a different AI model.

## What's Changed

### Bug Fixes
- **Native Gemma 4 chat template support (`src/engine_core.hpp`):** `llama_chat_apply_template()` in `llama.cpp v1.2.0` only recognizes legacy `<start_of_turn>` (Gemma 1–3) and failed silently on Gemma 4's `<|turn>` template, causing raw prompt fallback and garbled output. Added native `<|turn>system|user|model` formatting (matching `google-gemma-4-31B-it.jinja`), `<|channel>thought...<channel|>` reasoning-block collapsing in the UI, thinking-block stripping when mixing models in multi-turn history, and a stderr warning if any future template fails to apply.
- **Compute mode switching lockout fixed (`src/web_server.hpp`):** Switching to `CPU Only` (or starting with `--cpu-only`) previously skipped `probe_gpu()`, clearing `gpu_available` and permanently disabling `Hybrid (GPU + CPU)` and `GPU Only` until restart. Added `make_mode_hw()` to preserve GPU capability metadata across mode switches so users can freely toggle `Hybrid ↔ GPU Only ↔ CPU Only` at any time on GPU-capable builds.
- **Preserve Markdown on interrupted streams (`src/web_server.hpp`):** Stream errors no longer overwrite already-rendered Markdown HTML with plain raw text.

### New: Persistent Chat History & Model Tracking (`src/web_server.hpp`)
- **Collapsible `Saved Chats` sidebar:** Added a left sidebar (`☰ Chats` toggle in the header, responsive drawer on narrow screens) listing all saved chats newest-first with auto-generated title, message count, timestamp, and delete button.
- **Per-chat & per-message AI badges:** Each saved chat displays the model it was **started with** (green badge) and any **additional models** used later in the same thread (blue badges). Every assistant message displays which AI produced it.
- **Continue with any AI:** Clicking a saved chat restores the full conversation, resets the engine KV cache cleanly, and lets you continue immediately with the currently active model (or switch models anytime via `Models`). A subtle info banner appears whenever the active model differs from the model that started the chat.
- **Disk + browser persistence:** Chats are mirrored to `localStorage` and saved atomically to `chats.json` via new `GET /api/chats` and `POST /api/chats` endpoints (ignored in `.gitignore` and `.dockerignore`).
- **MSVC string-literal safety:** Added `kChatHtmlScript4` so every raw HTML literal remains well below MSVC's 16 KB limit (`C2026`).

### Release Packages
- **`pcore-infer-windows-x64-vulkan.zip`**: Prebuilt Windows x64 **Vulkan GPU/iGPU** build (supports dynamic Hybrid, GPU-Only, and CPU-Only modes).
- **`pcore-infer-windows-x64.zip`**: Prebuilt Windows x64 CPU-only build (`AVX2/FMA/F16C`).
- **`pcore-infer-linux-x64.tar.gz`**: Prebuilt Linux x64 CPU-only build (`AVX2/FMA/F16C`).
- **`SHA256SUMS.txt`**: SHA-256 checksums for all archives.
