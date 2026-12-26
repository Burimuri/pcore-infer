# pcore-infer v3.6.0 — Universal Jinja2 Chat Templates for Every GGUF Model

`pcore-infer v3.6.0` replaces legacy/model-specific chat template formatting with **`llama.cpp`'s official Jinja2 template engine (`llama-common`)**, so **every GGUF model** uses its exact embedded chat template, reasoning tags, thinking toggle, and stop markers automatically — with no per-model hacks.

## What's Changed

### Universal Jinja2 Chat Template Engine (`CMakeLists.txt`, `src/engine_core.hpp`)
- **Linked `llama-common` (`LLAMA_BUILD_COMMON=ON`):** All `pcore-infer` and `pcore-chat-bench` builds now use `common_chat_templates_init()` and `common_chat_templates_apply()` with `use_jinja = true` (`pcore-core` remains 100% standalone with zero dependencies).
- **Works for every model family out of the box:** Gemma 4, Gemma 3/3n, Qwen3 / 3.5 / 3.6 / 3.8 / Coder, GLM-4.7-Flash, gpt-oss-20b, LFM2.5, SmolLM3, DeepSeek-R1, Mistral Small 3.2, Devstral, Magistral, Inkling, Llama 3.x, Phi-4, and custom local GGUF files.
- **Native `enable_thinking` toggle (no hardcoded hacks):** Removed the model-specific Gemma 4 formatter and Qwen3 `/no_think` workaround; `Fast` vs `Balanced`/`Max Quality` now passes `enable_thinking = !disable_thinking` directly into each model's Jinja2 template.
- **Duplicate-BOS/EOS safety:** Passes `llama_vocab_get_add_bos` / `add_eos` so Jinja templates emitting `<bos>` never produce doubled BOS tokens.
- **Dynamic `additional_stops` support:** Stops streaming cleanly on non-EOG string stop markers reported by a model's template parser.
- **Cross-model history hygiene:** Strips prior assistant reasoning blocks (`<think>...</think>`, `<|channel>thought...<channel|>`, plus the active model's own thinking tags) before formatting follow-up turns so switching AIs inside a saved chat stays clean.
- **Legacy fallback with warning:** Keeps `llama_chat_apply_template()` only as a logged fallback if a custom GGUF has an invalid Jinja template.

### Dynamic Reasoning Tag Folding (`src/web_server.hpp`)
- **`/api/info` exposes `think_start` & `think_end`:** Reports the exact thinking tags detected from the loaded model's Jinja2 template.
- **Model-agnostic collapsible reasoning blocks:** `renderMarkdown()` folds any model's `think_start`/`think_end` tags (and stores them per assistant message in `chats.json` so old chats still collapse properly after switching models).

### Release Packages
- **`pcore-infer-windows-x64-vulkan.zip`**: Prebuilt Windows x64 **Vulkan GPU/iGPU** build (supports dynamic Hybrid, GPU-Only, and CPU-Only modes).
- **`pcore-infer-windows-x64.zip`**: Prebuilt Windows x64 CPU-only build (`AVX2/FMA/F16C`).
- **`pcore-infer-linux-x64.tar.gz`**: Prebuilt Linux x64 CPU-only build (`AVX2/FMA/F16C`).
- **`SHA256SUMS.txt`**: SHA-256 checksums for all archives.
