# pcore-infer v3.8.0 — Live Change-Model Switcher & Per-Chat Model Memory

`pcore-infer v3.8.0` makes switching and downloading models seamless without restarting the app, and remembers the **last-used model** for every saved chat.

## What's Changed

### Live `Change Model` Quick Switcher (`src/web_server.hpp`)
- **Clickable header model switcher:** Replaced the static `Active:` badge with a `Change Model` dropdown (`<Model> · Change ▾`). Switch to any downloaded preset or local GGUF file in one click without restarting, or open **`Browse / Download Models...`** to download new models.
- **Active model highlighting in Models panel:** The currently loaded preset or local GGUF is highlighted with an `Active` badge and disabled `Active` button instead of `Load`.
- **Live switching status:** Displays live loading/downloading progress directly on the header button and chat model bar, guards against switching while generating, and clamps GPU mode requests safely on CPU-only builds.

### Per-Chat Last-Used Model Memory (`src/web_server.hpp`)
- **Remembers `lastModel` & `lastModelRef`:** Tracks `active_preset_id` and `active_model_file` in `/api/info`, and persists both `lastModel` and a reliable preset/local reference on every saved chat (backwards compatible with existing `chats.json` files).
- **1-click switch / download banner:** Opening a saved chat never overwrites its saved model. If a different model is currently loaded, the chat bar displays `Last used: <model> · Active: <current>` with **`Switch to <model>`** (or **`Download <model>`** if missing) and **`Change Model`**.
- **Optional auto-switch setting:** Added an opt-in checkbox in Settings (`Auto-switch to each chat's last-used model when opening a saved chat`, off by default so browsing history stays instant).
- **Sidebar badges updated:** Shows each chat's **last-used model** first with a green badge, followed by any earlier/started models used in that chat.
- **Assign on manual switch:** Manually switching models while a chat is open updates that chat's remembered model once loaded.

### Release Packages
- **`pcore-infer-windows-x64-vulkan.zip`**: Prebuilt Windows x64 **Vulkan GPU/iGPU** build (supports dynamic Hybrid, GPU-Only, and CPU-Only modes).
- **`pcore-infer-windows-x64.zip`**: Prebuilt Windows x64 CPU-only build (`AVX2/FMA/F16C`).
- **`pcore-infer-linux-x64.tar.gz`**: Prebuilt Linux x64 CPU-only build (`AVX2/FMA/F16C`).
- **`SHA256SUMS.txt`**: SHA-256 checksums for all archives.


